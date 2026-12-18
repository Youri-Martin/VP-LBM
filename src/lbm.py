"""Lattice Boltzmann building blocks: velocity set, MRT moment basis,
equilibrium, collision, forcing and streaming.

Distributions are stored as f[x, y, i] on a periodic nx-by-ny grid.
"""

from pathlib import Path
import numpy as np
import torch

UTILS = Path(__file__).resolve().parents[1] / "utils"
DTYPE = torch.float64

def device_name(device):
    """Readable description of a torch device, with the GPU model for CUDA."""
    device = torch.device(device)
    if device.type == "cuda":
        return f"{device} ({torch.cuda.get_device_name(device)})"
    return str(device)

def read_stencil(name):
    """Return (cs2, c, w) from utils/stencils/{name}.csv, with c of shape (Q, 2)."""
    path = UTILS / "stencils" / f"{name}.csv"
    with open(path) as f:
        f.readline()
        cs2 = float(f.readline().split("=")[1])
    data = np.loadtxt(path, delimiter=",", skiprows=3)
    return cs2, data[:, :2].astype(int), data[:, 2]

BASES = ("unweighted", "weighted")

class Lattice:
    """A D2Q{Q} stencil, or a 1D stencil D1Q{n}_from_{parent} (all cy = 0), with its MRT moment matrix.

    Row j of the moment matrix M is a polynomial in (cx, cy) of degree
    `degree[j]`. Degrees 0 and 1 (mass and momentum) are conserved; every
    higher degree gets one relaxation rate shared by all its moments.

    basis="unweighted" uses M_{name}.csv, whose rows are orthogonal under the
    plain sum over the velocities. basis="weighted"
    uses M_{name}_w.csv: the same rows orthonormalised under the lattice
    weights (utils/MRT_matrices.py --basis weighted), for which the collision cannot amplify
    perturbations when every rate lies in [0, 2].
    The same rates give a different collision in the two bases.
    """

    def __init__(self, name, device="cpu", basis="weighted"):
        if basis not in BASES:
            raise ValueError(f"basis must be one of {BASES}, not {basis!r}")
        cs2, c, w = read_stencil(name)
        velocities = name.split("_from_")[0]          # D1Q{n}_from_{parent}: M (unweighted) and meta depend on the velocities only
        M = np.loadtxt(UTILS / "transformation_matrices" / (f"M_{name}_w.csv" if basis == "weighted" else f"M_{velocities}.csv"), delimiter=",")
        meta = np.loadtxt(UTILS / "transformation_matrices" / f"M_{velocities}_meta.csv", delimiter=",", dtype=int)
        # w-orthonormal rows: M^-1 = diag(w) M^T exactly
        Minv = w[:, None] * M.T if basis == "weighted" else np.linalg.inv(M)

        self.name = name
        self.basis = basis
        self.device = torch.device(device)
        self.cs2 = cs2
        self.Q = len(w)
        self.shifts = [tuple(v) for v in c.tolist()]
        self.c = torch.tensor(c, dtype=DTYPE, device=device)
        self.w = torch.tensor(w, dtype=DTYPE, device=device)
        self.MT = torch.tensor(M.T, dtype=DTYPE, device=device)
        self.MinvT = torch.tensor(Minv.T, dtype=DTYPE, device=device)

        self.degree = meta[:, 0]
        self.degrees = sorted(set(self.degree[self.degree >= 2].tolist()))
        index = [self.degrees.index(d) + 1 if d >= 2 else 0 for d in self.degree]
        self._rate_index = torch.tensor(index, device=device)

    def rates(self, s):
        """Expand one rate per free degree, s[len(degrees)], to all Q moments."""
        return torch.cat([s.new_zeros(1), s])[self._rate_index]

    def moments(self, f):
        rho = f.sum(-1)
        u = f @ self.c / rho[..., None]
        return rho, u

    def equilibrium(self, rho, u):
        """Second-order Hermite equilibrium; u has shape (nx, ny, 2)."""
        cu = u @ self.c.T / self.cs2
        uu = (u * u).sum(-1, keepdim=True) / self.cs2
        return self.w * rho[..., None] * (1 + cu + 0.5 * (cu ** 2 - uu))

    def collide(self, f, feq, s):
        """MRT collision, relaxing moment j towards equilibrium at rate s[j]."""
        return f + ((feq - f) @ self.MT * s) @ self.MinvT

    def force(self, rho, u, a, feq):
        """Exact difference method for an acceleration a over one time step."""
        return self.equilibrium(rho, u + a) - feq

    def stream(self, f):
        return torch.stack([torch.roll(f[..., i], shift, dims=(0, 1)) for i, shift in enumerate(self.shifts)], dim=-1)
