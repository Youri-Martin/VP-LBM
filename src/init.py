"""Problem setup: PIC reference data, grid geometry and initial state.

All quantities are in lattice units (dx = dt = 1, rho_0 = 1, q/m = 1), so
the plasma frequency is omega_p = 1/sqrt(eps) and the Debye length is
lambda_D = c_s/omega_p = sqrt(cs2 * eps).
"""

from pathlib import Path
import h5py
import numpy as np
import torch
from .lbm import DTYPE

DATA = Path(__file__).resolve().parents[1] / "data" / "landau_damping_pic.h5"


def debye_length(cs2, eps):
    return np.sqrt(cs2 * eps)


def load_reference(stencil, path=DATA):
    """Box lengths L, field energies E_pot[run, t] and eps of the PIC runs (of the parent for a 1D stencil)."""
    with h5py.File(path, "r") as h5:
        g = h5[stencil.split("_from_")[-1]]
        return g["L"][:], g["E_pot"][:], float(g.attrs["eps"])


def grid(L, angle):
    """Grid for a wave of wavelength L travelling at `angle` degrees to x.

    The wave is the (1, 1) Fourier mode of an nx-by-ny periodic box with
    nx = L/cos(angle) and ny = L/sin(angle), rounded to integers. For a wave
    along an axis the other direction has no structure and is one cell wide.

    Returns nx, ny and the wave vector k that the grid actually carries; after
    rounding, |k| and the direction differ slightly from 2*pi/L and `angle`.
    """
    if not 0 <= angle <= 90:
        raise ValueError("angle must lie in [0, 90] degrees")
    a = np.radians(angle)
    nx, ny = (1 if abs(t) < 1e-9 else round(L / t) for t in (np.cos(a), np.sin(a)))
    k = np.array([2 * np.pi / n if n > 1 else 0.0 for n in (nx, ny)])
    return nx, ny, k


def initial_state(lattice, nx, ny, k, amplitude):
    """Equilibrium at uniform density with a longitudinal velocity
    perturbation u = amplitude * k/|k| * sin(k.x)."""
    x = torch.arange(nx, dtype=DTYPE, device=lattice.device)[:, None]
    y = torch.arange(ny, dtype=DTYPE, device=lattice.device)[None, :]
    direction = torch.tensor(k / np.linalg.norm(k), dtype=DTYPE, device=lattice.device)
    u = amplitude * torch.sin(k[0] * x + k[1] * y)[..., None] * direction
    rho = torch.ones(nx, ny, dtype=DTYPE, device=lattice.device)
    return lattice.equilibrium(rho, u)
