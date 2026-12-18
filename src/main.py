"""The differentiable LBM-Vlasov-Poisson solver and the Landau damping loss.

One time step:
    rho, u  <- moments of f
    E       <- Poisson solve for rho
    f       <- f + MRT collision + force (exact difference method)
    f       <- streaming

Every operation is a torch op, so the field energy history can be
differentiated with respect to the relaxation rates.
"""

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from .init import debye_length, grid, initial_state
from .lbm import DTYPE
from .poisson import Poisson


class LBMVP:
    """Electrostatic LBM on a periodic nx-by-ny grid.

    With gradients enabled the time loop is cut into segments of
    `checkpoint_every` steps. Only the state at segment boundaries is stored
    and each segment is recomputed during the backward pass, so memory scales
    as n_steps/checkpoint_every + checkpoint_every instead of n_steps.
    Set checkpoint_every to 0 to keep the whole graph.
    """

    def __init__(self, lattice, nx, ny, eps, checkpoint_every=10):
        self.lattice = lattice
        self.poisson = Poisson(nx, ny, eps, lattice.device)
        self.eps = eps
        self.checkpoint_every = checkpoint_every

    def step(self, f, s):
        """Advance f by one step. Also returns the field energy before the step."""
        lat = self.lattice
        rho, u = lat.moments(f)
        E = self.poisson.field(rho)
        feq = lat.equilibrium(rho, u)
        f = lat.collide(f, feq, s) + lat.force(rho, u, E, feq)
        return lat.stream(f), 0.5 * self.eps * (E ** 2).sum()

    def _advance(self, f, s, n_steps):
        energy = []
        for _ in range(n_steps):
            f, e = self.step(f, s)
            energy.append(e)
        return f, torch.stack(energy)

    def field_energy(self, f, s, n_steps):
        """E_pot(t) for t = 0, ..., n_steps - 1, starting from f."""
        n = self.checkpoint_every
        if not n or not torch.is_grad_enabled():
            return self._advance(f, s, n_steps)[1]
        energy = []
        for start in range(0, n_steps, n):
            f, e = checkpoint(self._advance, f, s, min(n, n_steps - start), use_reentrant=False)
            energy.append(e)
        return torch.cat(energy)


def relative_rmse(E, E_ref):
    return torch.sqrt((((E - E_ref) / E_ref) ** 2).mean())


class LandauDamping:
    """A PIC reference run together with the LBM simulation that mimics it.

    Both energy curves are divided by their maximum over the first n_fit
    steps; for the LBM this is the collisionless run (s = 0), so the scale
    does not depend on the rates being fitted.
    """

    def __init__(self, lattice, L, E_pic, eps, angle, n_fit, amplitude=0.01, checkpoint_every=10):
        if n_fit > len(E_pic):
            raise ValueError(f"n_fit = {n_fit} exceeds the {len(E_pic)} PIC time steps")
        self.lattice = lattice
        self.L = int(L)
        self.nx, self.ny, self.k = grid(L, angle)
        self.k_tilde = np.linalg.norm(self.k) * debye_length(lattice.cs2, eps)
        self.amplitude = amplitude
        self.n_fit = n_fit
        self.solver = LBMVP(lattice, self.nx, self.ny, eps, checkpoint_every)
        self.E_pic = torch.tensor(E_pic / E_pic[:n_fit].max(), dtype=DTYPE, device=lattice.device)
        with torch.no_grad():
            s0 = torch.zeros(lattice.Q, dtype=DTYPE, device=lattice.device)
            self.scale = self.solver.field_energy(self.initial_state(), s0, n_fit).max()

    def initial_state(self):
        return initial_state(self.lattice, self.nx, self.ny, self.k, self.amplitude)

    def field_energy(self, s, n_steps):
        return self.solver.field_energy(self.initial_state(), s, n_steps) / self.scale

    def loss(self, s, n_steps=None):
        """Relative RMS error against PIC over the first n_steps (default n_fit)."""
        n = n_steps or self.n_fit
        return relative_rmse(self.field_energy(s, n), self.E_pic[:n])
