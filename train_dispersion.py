"""Learn how the MRT relaxation rates depend on the wavenumber.

A small MLP maps k*lambda_D to one relaxation rate per moment degree. Every
PIC run with k*lambda_D above --k-min is simulated with the LBM-VP solver
(wave at --angle degrees to the x-axis); the runs are split into a training
and a test set, and the network is trained by backpropagating through the
simulations of a random batch of training runs per epoch.

    python train_dispersion.py --stencil D2Q9 --angle 45
"""

import argparse
import copy
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.init import debye_length, grid, load_reference
from src.lbm import BASES, Lattice, device_name
from src.main import LandauDamping
from src.network import RateMLP


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stencil", default="D2Q9")
    p.add_argument("--angle", type=float, default=45.0, help="direction of the wave in degrees, 0 to 90")
    p.add_argument("--k-min", type=float, default=0.5, help="only use PIC runs with k*lambda_D above this value")
    p.add_argument("--n-fit", type=int, default=400, help="time steps in the loss")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=20, help="training runs per epoch")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--hidden", type=int, default=64, help="width of the hidden layers")
    p.add_argument("--s0", type=float, default=0.01, help="initial value of every rate")
    p.add_argument("--amplitude", type=float, default=0.01, help="amplitude of the velocity perturbation")
    p.add_argument("--checkpoint-every", type=int, default=10, help="gradient checkpointing segment length in steps, 0 = off")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--basis", choices=BASES, default="weighted", help="MRT moment basis: weighted (default, w-orthonormal, linearly stable for rates in [0, 2]) or unweighted")
    p.add_argument("--device", default="cuda", help="cuda (default) or cpu; there is no automatic fallback to the CPU")
    p.add_argument("--out", type=Path, default=None, help="output directory (default results/dispersion/...)")
    args = p.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is not available (no GPU, or a driver too old for this torch build). "
                "Pass --device cpu to run on the CPU, which is practical only for the smallest cases.")
    return args


def mean_loss(model, lattice, runs):
    """Average loss over runs; simulations that blow up are skipped."""
    losses = [run.loss(lattice.rates(model(run.k_tilde))).item() for run in runs]
    losses = [x for x in losses if np.isfinite(x)]
    return np.mean(losses) if losses else np.nan


def plot(path, history, model, lattice, train, test):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))

    ax[0].semilogy(history[:, 0], history[:, 1], label="train")
    ax[0].semilogy(history[:, 0], history[:, 2], label="test")
    ax[0].set(xlabel="epoch", ylabel="relative RMSE", title="loss")
    ax[0].legend()

    k_train = np.array([r.k_tilde for r in train])
    k_test = np.array([r.k_tilde for r in test])
    k = np.linspace(min(k_train.min(), k_test.min()), max(k_train.max(), k_test.max()), 200)
    with torch.no_grad():
        s = model(torch.tensor(k)).cpu().numpy()
    for j, d in enumerate(lattice.degrees):
        ax[1].plot(k, s[:, j], label=f"degree {d}")
    for kt in k_test:
        ax[1].axvline(kt, color="gray", lw=0.5, ls=":")
    ax[1].set(xlabel=r"$k\lambda_D$", ylabel="s", title="relaxation rates (dotted: test runs)")
    ax[1].legend(fontsize=8, ncol=2)

    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    lattice = Lattice(args.stencil, args.device, args.basis)
    L_all, E_all, eps = load_reference(args.stencil)
    lambda_D = debye_length(lattice.cs2, eps)
    runs = [LandauDamping(lattice, L, E, eps, args.angle, args.n_fit, args.amplitude, args.checkpoint_every) for L, E in zip(L_all, E_all) if np.linalg.norm(grid(L, args.angle)[2]) * lambda_D > args.k_min]
    if len(runs) < 2:
        raise SystemExit(f"fewer than two PIC runs with k*lambda_D > {args.k_min}")

    order = rng.permutation(len(runs))
    n_test = max(1, round(args.test_fraction * len(runs)))
    test = [runs[i] for i in order[:n_test]]
    train = [runs[i] for i in order[n_test:]]
    batch = min(args.batch, len(train))

    k_train = np.array([r.k_tilde for r in train])
    model = RateMLP(len(lattice.degrees), k_train.mean(), k_train.std(), args.hidden, args.s0).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, args.lr_min)

    print(f"device: {device_name(lattice.device)}, {lattice.basis} moment basis")
    print(f"{args.stencil}: Q = {lattice.Q}, cs2 = {lattice.cs2:.6f}, {len(lattice.degrees)} rates (degrees {lattice.degrees})")
    print(f"{len(train)} training and {len(test)} test runs, k*lambda_D in [{min(r.k_tilde for r in runs):.3f}, {max(r.k_tilde for r in runs):.3f}], angle {args.angle:g} deg, largest grid {max(r.nx for r in runs)} x {max(r.ny for r in runs)}")

    out = args.out or Path(__file__).parent / "results" / "dispersion" / f"{args.stencil}_angle{args.angle:g}_{args.basis}"
    out.mkdir(parents=True, exist_ok=True)

    history, best, best_state = [], np.inf, None
    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        losses = []
        for i in rng.choice(len(train), batch, replace=False):
            run = train[i]
            loss = run.loss(lattice.rates(model(run.k_tilde)))
            if torch.isfinite(loss):
                (loss / batch).backward()
                losses.append(loss.item())
        if losses:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        with torch.no_grad():
            test_loss = mean_loss(model, lattice, test)
        train_loss = np.mean(losses) if losses else np.nan
        history.append((epoch, train_loss, test_loss))
        if test_loss < best:
            best, best_state = test_loss, copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "stencil": args.stencil, "basis": args.basis, "angle": args.angle, "hidden": args.hidden, "epoch": epoch, "test_loss": float(test_loss)}, out / "model.pt")
        print(f"epoch {epoch:4d}  train {train_loss:.4e}  test {test_loss:.4e}  ({len(losses)}/{batch} runs)")

    history = np.array(history)
    np.savetxt(out / "loss.dat", history, fmt=["%d", "%.8e", "%.8e"], header="epoch train test")

    if best_state is None:
        raise SystemExit("every test simulation diverged; try a smaller --lr")

    # Rates of the best model at the wavenumber of every PIC run used, one
    # file per run in the plain format the LBM-VP solver reads.
    model.load_state_dict(best_state)
    (out / "rates").mkdir(exist_ok=True)
    with torch.no_grad():
        for run in runs:
            s = lattice.rates(model(run.k_tilde)).cpu().numpy()
            np.savetxt(out / "rates" / f"L{run.L:04d}.dat", s, fmt="%.18e")

    plot(out / "summary.png", history, model, lattice, train, test)
    print(f"best test loss {best:.4e}, saved to {out}")


if __name__ == "__main__":
    main()
