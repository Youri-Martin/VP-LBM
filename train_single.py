"""Fit the MRT relaxation rates at a single wavenumber.

Takes the PIC run whose k*lambda_D is closest to --k-tilde, sets up the same
Landau damping problem in the LBM-VP solver with the wave at --angle degrees
to the x-axis, and fits one relaxation rate per moment degree by
backpropagating through the full simulation.

The loss covers the first --n-fit steps; the result is then run out to
--n-eval steps to see how well the fit extrapolates. The defaults (weighted
basis, 300 epochs at a constant lr 2e-2, loss over 400 steps) are those used for
the weighted-basis results. A 1D stencil D1Q{n}_from_{parent} is run with --angle 0.

    python train_single.py --stencil D2Q9 --k-tilde 0.5 --angle 45
    python train_single.py --stencil D1Q11_from_D2Q49 --k-tilde 0.5 --angle 0
"""

import argparse
import copy
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.init import debye_length, load_reference
from src.lbm import BASES, Lattice, device_name
from src.main import LandauDamping, relative_rmse
from src.network import ConstantRates


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stencil", default="D2Q9")
    p.add_argument("--k-tilde", type=float, default=0.5, help="target k*lambda_D; the nearest PIC run is used")
    p.add_argument("--angle", type=float, default=45.0, help="direction of the wave in degrees, 0 to 90")
    p.add_argument("--n-fit", type=int, default=400, help="time steps in the loss (400 = omega_p T ~ 12.6, the training horizon of the paper)")
    p.add_argument("--n-eval", type=int, default=1000, help="time steps for evaluation")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=2e-2)
    p.add_argument("--lr-min", type=float, default=None, help="final lr of a cosine decay (default: none, constant --lr)")
    p.add_argument("--s0", type=float, default=0.01, help="initial value of every rate")
    p.add_argument("--amplitude", type=float, default=0.01, help="amplitude of the velocity perturbation")
    p.add_argument("--checkpoint-every", type=int, default=10, help="gradient checkpointing segment length in steps, 0 = off")
    p.add_argument("--basis", choices=BASES, default="weighted", help="MRT moment basis: weighted (default, w-orthonormal, linearly stable for rates in [0, 2]) or unweighted")
    p.add_argument("--device", default="cuda", help="cuda (default) or cpu; there is no automatic fallback to the CPU")
    p.add_argument("--out", type=Path, default=None, help="output directory (default results/single/...)")
    args = p.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is not available (no GPU, or a driver too old for this torch build). "
                "Pass --device cpu to run on the CPU, which is practical only for the smallest cases.")
    return args


def plot(path, run, history, E_lbm, s, lattice, n_fit):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))

    ax[0].semilogy(np.arange(1, len(history) + 1), history)
    ax[0].set(xlabel="epoch", ylabel="relative RMSE", title="loss")

    t = np.arange(len(E_lbm))
    ax[1].semilogy(t, run.E_pic[:len(t)].cpu(), "k", label="PIC")
    ax[1].semilogy(t, E_lbm, "C3--", label="LBM")
    ax[1].axvline(n_fit, color="gray", ls=":", label="end of fit window")
    ax[1].set(xlabel="time step", ylabel=r"$E_\mathrm{pot}$ (normalised)", ylim=(1e-6, 2), title=rf"$k\lambda_D$ = {run.k_tilde:.4f}, grid {run.nx} x {run.ny}")
    ax[1].legend()

    ax[2].plot(lattice.degrees, s, "o-")
    ax[2].set(xlabel="moment degree", ylabel="s", title="relaxation rates", xticks=lattice.degrees)

    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    lattice = Lattice(args.stencil, args.device, args.basis)
    L_all, E_all, eps = load_reference(args.stencil)

    kt_all = 2 * np.pi * debye_length(lattice.cs2, eps) / L_all
    i = np.argmin(np.abs(kt_all - args.k_tilde))
    n_eval = min(args.n_eval, E_all.shape[1])
    run = LandauDamping(lattice, L_all[i], E_all[i], eps, args.angle, args.n_fit, args.amplitude, args.checkpoint_every)

    print(f"device: {device_name(lattice.device)}, {lattice.basis} moment basis")
    print(f"{args.stencil}: Q = {lattice.Q}, cs2 = {lattice.cs2:.6f}, {len(lattice.degrees)} rates (degrees {lattice.degrees})")
    print(f"PIC run L = {run.L}, angle {args.angle:g} deg -> grid {run.nx} x {run.ny}, k*lambda_D = {run.k_tilde:.4f}")

    model = ConstantRates(len(lattice.degrees), args.s0).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, args.lr if args.lr_min is None else args.lr_min)

    history, best_loss, best = [], np.inf, None
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        loss = run.loss(lattice.rates(model()))
        if not torch.isfinite(loss):
            print(f"epoch {epoch}: simulation diverged, stopping")
            break
        history.append(loss.item())
        if loss.item() < best_loss:
            best_loss, best = loss.item(), copy.deepcopy(model.state_dict())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:4d}  loss {loss.item():.4e}")

    if best is None:
        raise SystemExit("no epoch finished; try a smaller --lr or --s0")
    model.load_state_dict(best)
    with torch.no_grad():
        s_deg = model()
        s = lattice.rates(s_deg)
        E_lbm = run.field_energy(s, n_eval)
        loss_eval = relative_rmse(E_lbm, run.E_pic[:n_eval]).item()
    s_deg, s, E_lbm = s_deg.cpu().numpy(), s.cpu().numpy(), E_lbm.cpu().numpy()

    print(f"best loss {best_loss:.4e} over {args.n_fit} steps, {loss_eval:.4e} over {n_eval} steps")
    for d, sd in zip(lattice.degrees, s_deg):
        print(f"  degree {d:2d}: s = {sd:.6f}")

    out = args.out or Path(__file__).parent / "results" / "single" / f"{args.stencil}_angle{args.angle:g}_kt{run.k_tilde:.4f}_{args.basis}"
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "rates.dat", s, fmt="%.18e")
    np.savetxt(out / "loss.dat", history, fmt="%.8e")
    info = {"stencil": args.stencil, "basis": args.basis, "angle": args.angle, "L": run.L, "nx": run.nx, "ny": run.ny, "k_tilde": run.k_tilde, "eps": eps, "n_fit": args.n_fit, "n_eval": n_eval, "loss_fit": best_loss, "loss_eval": loss_eval, "rates": dict(zip(map(str, lattice.degrees), s_deg.tolist()))}
    (out / "run.json").write_text(json.dumps(info, indent=2))
    plot(out / "comparison.png", run, history, E_lbm, s_deg, lattice, args.n_fit)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
