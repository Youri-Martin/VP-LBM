# A Fully Differentiable Lattice Boltzmann Method for Data-Driven Kinetic Modelling of Collisionless Plasmas

This repository contains the code and data accompanying the paper

> **A Fully Differentiable Lattice Boltzmann Method for Data-Driven Kinetic Modelling of Collisionless Plasmas**<br>
> Johannes Martin, Alessandro Gabbana, Gianluca Di Staso, Alessandro Corbetta, Federico Toschi, Herman J.H. Clercx<br>
> arXiv:2612.30471, 2026. [[arXiv](https://arxiv.org/abs/2612.30471)]

Code and data for learning the relaxation rates of a multiple-relaxation-time
lattice Boltzmann model for the Vlasov-Poisson system from particle-in-cell
(PIC) simulations of Landau damping, by backpropagating through the
differentiable PyTorch solver.

## Installation

```
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended (`--device cpu` works for small cases).

## Usage

```
python train_single.py --stencil D2Q9 --k-tilde 0.5 --angle 45            # rates at one k λ_D
python train_dispersion.py --stencil D2Q37 --angle 45                     # network s(k λ_D)
python train_single.py --stencil D1Q11_from_D2Q49 --k-tilde 0.5 --angle 0 # 1D stencil
```

Run any script with `--help` for all options. `--basis` selects the moment
basis: `weighted` (default, linearly stable by construction) or `unweighted`.
Output is written to `results/`.

## Reproducing the figures

No training is needed; a LaTeX installation is required.

```
cd publication
python plot_figures.py                          # every figure, into figures/
python plot_figures.py landau_recurrence        # one figure
```

## Repository structure

```
train_single.py, train_dispersion.py
src/                     LBM-VP solver, Poisson solver, rate models
data/                    PIC reference runs (landau_damping_pic.h5)
utils/                   stencils and MRT moment matrices, with the scripts that build them
publication/             figure_data.h5 (the data of every figure of the paper) and plot_figures.py
```

## Citation

If you use this code, please cite

```bibtex
@misc{martin2026,
  title         = {A Fully Differentiable Lattice Boltzmann Method for Data-Driven Kinetic Modelling of Collisionless Plasmas},
  author        = {Martin, Johannes and Gabbana, Alessandro and Di Staso, Gianluca and Corbetta, Alessandro and Toschi, Federico and Clercx, Herman J. H.},
  year          = {2026},
  eprint        = {2612.30471},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  doi           = {10.48550/arXiv.2612.30471}
}
```

