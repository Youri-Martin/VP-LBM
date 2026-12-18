"""Models for the relaxation rates.

Both models return one rate per free moment degree, s = 2*sigmoid(.), which
keeps every rate in the stable range (0, 2). Use Lattice.rates to expand them
to all Q moments.
"""

import math
import torch
import torch.nn as nn
from .lbm import DTYPE


def _logit(s):
    """Inverse of s = 2*sigmoid(x)."""
    return math.log(s / (2 - s))


class ConstantRates(nn.Module):
    """Rates that do not depend on k, for a fit at a single wavenumber."""

    def __init__(self, n_rates, s0=0.01):
        super().__init__()
        self.theta = nn.Parameter(torch.full((n_rates,), _logit(s0), dtype=DTYPE))

    def forward(self, k_tilde=None):
        return 2 * torch.sigmoid(self.theta)


class RateMLP(nn.Module):
    """s(k lambda_D): a two-layer tanh network of the scaled wavenumber.

    The input is standardised with the mean and spread of the training
    wavenumbers, which are stored with the weights. The output layer starts at
    zero weight, so before training every rate equals s0 for all k.
    """

    def __init__(self, n_rates, k_mean, k_std, hidden=64, s0=0.01):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden, dtype=DTYPE), nn.Tanh(), nn.Linear(hidden, hidden, dtype=DTYPE), nn.Tanh(), nn.Linear(hidden, n_rates, dtype=DTYPE))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, _logit(s0))
        self.register_buffer("k_mean", torch.tensor(k_mean, dtype=DTYPE))
        self.register_buffer("k_std", torch.tensor(k_std, dtype=DTYPE))

    def forward(self, k_tilde):
        k = torch.as_tensor(k_tilde, dtype=DTYPE, device=self.k_mean.device)
        x = (k - self.k_mean) / self.k_std
        return 2 * torch.sigmoid(self.net(x[..., None]))
