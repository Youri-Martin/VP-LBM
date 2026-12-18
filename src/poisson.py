"""Poisson solver for the electric field on a periodic grid."""

import numpy as np
import torch
from .lbm import DTYPE


class Poisson:
    """Solves eps * lap(phi) = -rho with a uniform neutralising background.

    The potential is found spectrally; the field E = -grad(phi) uses second
    order central differences.
    """

    def __init__(self, nx, ny, eps, device="cpu"):
        kx = 2 * np.pi * torch.fft.fftfreq(nx, dtype=DTYPE, device=device)
        ky = 2 * np.pi * torch.fft.rfftfreq(ny, dtype=DTYPE, device=device)
        k2 = kx[:, None] ** 2 + ky[None, :] ** 2
        k2[0, 0] = 1.0
        self.green = 1.0 / (eps * k2)
        self.green[0, 0] = 0.0
        self.shape = (nx, ny)

    def potential(self, rho):
        return torch.fft.irfft2(torch.fft.rfft2(rho) * self.green, s=self.shape)

    def field(self, rho):
        """Electric field of shape (nx, ny, 2)."""
        phi = self.potential(rho)
        Ex = torch.roll(phi, 1, dims=0) - torch.roll(phi, -1, dims=0)
        Ey = torch.roll(phi, 1, dims=1) - torch.roll(phi, -1, dims=1)
        return 0.5 * torch.stack([Ex, Ey], dim=-1)
