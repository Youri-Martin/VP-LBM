"""Draw the figures of the paper from figure_data.h5.

    python plot_figures.py                          # every figure, into figures/
    python plot_figures.py landau_recurrence landau_accuracy_cost --out elsewhere/

Each group of figure_data.h5 holds exactly what the figure of the same name draws; its attributes
describe the data. Needs numpy, h5py, matplotlib, SciencePlots and a LaTeX installation.
"""

import argparse
import os
import string

os.environ.setdefault('MPLBACKEND', 'Agg')

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402
import scienceplots  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'figure_data.h5')

plt.style.use(['science', 'bright'])
mcolors = plt.rcParams['axes.prop_cycle'].by_key()['color']   # blue, red, green, yellow, cyan, purple, grey

width = 7.0  # full page width (figure*)
lw = 0.8

C_LBM = mcolors[1]
C_PIC = mcolors[0]          # PIC is blue in every figure
C_THEORY = '0.45'

WT_LABEL = r'$\omega_p t$'
EPOT_LABEL = r'$\hat{E}_{\mathrm{pot}}$'
Q_LABEL = r'Stencil size $q$'


# --- reading ---------------------------------------------------------------------------------

class Group(dict):
    """An HDF5 group read into memory: its members by name, its attributes in .attrs."""

    def __init__(self, members, attrs):
        super().__init__(members)
        self.attrs = attrs


def _read(group):
    return Group({k: _read(v) if isinstance(v, h5py.Group) else v[()] for k, v in group.items()},
                 {k: v.decode() if isinstance(v, bytes) else v for k, v in group.attrs.items()})


def load(name):
    """The group of one figure."""
    with h5py.File(DATA, 'r') as f:
        return _read(f[name])


def save(fig, path, **kw):
    fig.savefig(path, bbox_inches='tight', **kw)
    plt.close(fig)
    rel = os.path.relpath(path)
    print(f'wrote {path if rel.startswith("..") else rel}')


def delta_label(w_max):
    return rf'$\delta(\omega_p \mathcal{{T}} = {w_max:.1f})$'


def gamma_label(gamma):
    return rf'Kinetic theory, $\gamma/\omega_p = {gamma:.3f}$'


def d1q_label(g):
    """D1Q stencil a D2Q stencil collapses to for a wave along an axis, from a group with q_1d and cs2."""
    name = rf'D1Q{g.attrs["q_1d"]}'
    return rf'{name}, $c_s^2 = {g.attrs["cs2"]:.3f}$'


# --- Fig. 2: langmuir_combined ---------------------------------------------------------------

def langmuir_combined(d, path):
    height = width / 2.9
    spectra = [d['spectra'][f'eps{eps}'] for eps in (250, 1000, 4000)]
    colors = {250.0: mcolors[0], 1000.0: mcolors[1], 4000.0: mcolors[3]}   # caption: blue, red, yellow
    p_min, p_max = d.attrs['power_min'], d.attrs['power_max']

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(width, height))
    fig.subplots_adjust(wspace=0.28)

    # panel a): spectra, E_pot ~ E^2 oscillates at twice the wave frequency
    for r in spectra:
        eps = float(r.attrs['eps'])
        col = colors[eps]
        ax_a.semilogy(r['omega'] * 100, r['power'], color=col, lw=lw, label=rf'$\varepsilon_0 = {eps:g}$')
        ax_a.vlines(2 * r.attrs['omega_BG'] * 100, p_min, r.attrs['power_max'], color=col, ls='--', lw=0.6)
    ax_a.plot([], [], color='0.4', ls='--', lw=0.6, label=r'$2\omega_{\mathrm{BG}}$')

    ax_a.set_xlim(4, 16)
    ax_a.set_ylim(0.02, p_max * 1e6)
    ax_a.set_yticks([1e0, 1e3, 1e6, 1e9, 1e12])
    ax_a.set_xlabel(r'$2\omega_r\ (\times 10^{-2})$')
    ax_a.set_ylabel(r'$|\tilde{E}_{\mathrm{pot}}|^2$')
    ax_a.legend(loc='upper right', fontsize=6, handlelength=1.4)

    axins = ax_a.inset_axes([0.12, 0.65, 0.52, 0.31])
    for r in spectra:
        axins.plot(r['inset']['wt'], r['inset']['E_pot'], color=colors[float(r.attrs['eps'])], lw=0.5)
    axins.set_xlim(0, d.attrs['inset_wt_max'])
    axins.set_xlabel(r'$\omega_p t$', fontsize=6, labelpad=0)
    axins.set_ylabel(r'$E_{\mathrm{pot}}$', fontsize=6, labelpad=2)
    axins.tick_params(labelsize=5, pad=1.5)
    axins.locator_params(axis='x', nbins=4)
    axins.set_yticks([0, 0.1])

    # panel b): dispersion; continuous lines are theory, markers are LBM
    disp = d['dispersion']
    ax_b.plot(disp['bohm_gross']['k_lambda_D'], disp['bohm_gross']['omega'], '-', color='k', lw=lw, label='Bohm-Gross')
    ax_b.plot(disp['kinetic_theory']['k_lambda_D'], disp['kinetic_theory']['omega'], '-', color=mcolors[0], lw=lw,
              label='Kinetic theory (Canosa 1973)')
    ax_b.plot(disp['lbm']['k_lambda_D'], disp['lbm']['omega'], 'o', mfc='none', mec=mcolors[1], ms=3, mew=0.6,
              label='VP-LBM D2Q9')
    ax_b.set_xlabel(r'$k\lambda_D$')
    ax_b.set_ylabel(r'$\omega_r / \omega_p$')
    ax_b.set_xlim(0, disp.attrs['k_lambda_D_max'] * 1.05)
    ax_b.set_ylim(0.9, 2)
    ax_b.legend(loc='upper left', fontsize=6, handlelength=1.4)

    for ax, tag in zip((ax_a, ax_b), ('a)', 'b)')):
        ax.text(-0.20, 1.10, tag, transform=ax.transAxes, fontweight='bold', va='top')
    save(fig, path)


# --- Fig. 3: landau_collisionless ------------------------------------------------------------

def landau_collisionless(d, path):
    """(a) the traces at the optimal angle, beside (b) delta against the wave angle that points at them."""
    roman = ('I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII')
    w_window, w_panel = d.attrs['W_window'], d.attrs['W_panel']
    pic, theory = d['pic'], d['kinetic_theory']
    summary = {int(q): d['scan'][f'D2Q{q}'] for q in d.attrs['stencils']}
    panels = [int(q) for q in d.attrs['trace_stencils']]
    cmap = matplotlib.colormaps['plasma']
    colors = {q: cmap(0.85 * i / (len(summary) - 1)) for i, q in enumerate(summary)}

    fig = plt.figure(figsize=(width, 3.0))
    gs = fig.add_gridspec(len(panels), 2, width_ratios=(1.8, 1), wspace=0.30, hspace=0.0)
    scan_ax = fig.add_subplot(gs[:, 1])
    for q, s in summary.items():
        b = int(s.attrs['best'])
        scan_ax.plot(s['theta'], s['delta'], '-', color=colors[q], lw=lw, label=rf'D2Q{q}')
        scan_ax.plot(s['theta'][b], s['delta'][b], 'o', color=colors[q], ms=4.5, mec='white', mew=0.6, zorder=5)
    scan_ax.set_xlabel(r'$\theta$ (deg)')
    scan_ax.set_ylabel(delta_label(w_window))
    scan_ax.set_yscale('log')
    scan_ax.set_xlim(10, 45)
    scan_ax.set_ylim(5e-2, 1e3)
    scan_ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0, 1, 0.1), mode='expand', ncol=3, fontsize=6,
                   handlelength=1.0, handletextpad=0.4, columnspacing=0.6, labelspacing=0.2, borderaxespad=0.0)

    axes = []
    for i, q in enumerate(panels):
        s, tr = summary[q], d['traces'][f'D2Q{q}']
        b = int(s.attrs['best'])
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        step = max(1, tr['wt'].size // 100)
        ax.plot(theory['wt'], theory['E_pot'], ':', color=C_THEORY, lw=lw, label=gamma_label(d.attrs['gamma_theory']))
        ax.plot(pic['wt'], pic['E_pot'], '-', color=C_PIC, lw=1.1, label='PIC')
        ax.plot(tr['wt'], tr['E_pot'], '-', color=C_LBM, lw=0.6, marker='x', ms=2.5, mew=0.5,
                markevery=step, label='VP-LBM')
        ax.set_yscale('log')
        ax.set_xlim(0, w_panel)
        ax.set_ylim(1e-4, 2e1)
        ax.set_yticks([1e-4, 1e-2, 1e0])
        ax.text(0.015, 0.93, rf'({roman[i]}) D2Q{q}, $\theta_{{\mathrm{{opt}}}} = {s["theta"][b]:.2f}^\circ$',
                transform=ax.transAxes, ha='left', va='top', fontsize=7)
        ax.tick_params(labelbottom=(i == len(panels) - 1))
        axes.append(ax)

        scan_ax.plot(s['theta'][b], s['delta'][b], 'o', ms=8, mfc='none', mec=colors[q], mew=0.8, alpha=0.6, zorder=4)
        above = roman[i] == 'II'               # below it, the tag sits on the D2Q37/49 curves
        scan_ax.annotate(f'({roman[i]})', (s['theta'][b], s['delta'][b]), xytext=(0, 6) if above else (4, -4),
                         textcoords='offset points', ha='center' if above else 'left',
                         va='bottom' if above else 'top', fontsize=6,
                         bbox=dict(boxstyle='round,pad=0.1', fc='white', ec='none', alpha=0.8))
    axes[-1].set_xlabel(WT_LABEL)
    axes[1].set_ylabel(EPOT_LABEL)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles[::-1], labels[::-1], loc='lower center', bbox_to_anchor=(0.5, 1.0),
                   ncol=3, fontsize=6, handlelength=2.0, columnspacing=1.5)

    for ax, tag in zip((axes[0], scan_ax), ('a)', 'b)')):
        ax.text(-0.16 if ax is scan_ax else -0.08, 1.0, tag, transform=ax.transAxes,
                fontweight='bold', va='bottom', ha='right')
    save(fig, path)


# --- Figs. 4 and 9: landau_recurrence, landau_mrt_1d ------------------------------------------

MRT_VARIANTS = [('collisionless', 'Collisionless'), ('BGK', 'BGK'), ('MRT', 'MRT')]
# panel e of Fig. 4 also scores MRT with the rates trained in the weighted moment basis
MRT_MARKERS = {'collisionless': 'o', 'BGK': 's', 'MRT': '^', 'MRT_weighted': 'v'}
MRT_COLORS = {'collisionless': mcolors[5], 'BGK': mcolors[2], 'MRT': mcolors[1], 'MRT_weighted': mcolors[4]}   # blue is PIC
C_UNSTABLE = 'black'


def loss_label(d):
    """y label of the tau scans, which are scored with delta."""
    return delta_label(d.attrs['W_max'])


def read_scans(group):
    return {int(g.attrs['q']): g for g in group.values()}


def plasma_colors(keys):
    """{key: colour}, a plasma ramp in sorted order."""
    cmap = matplotlib.colormaps['plasma']
    keys = sorted(keys)
    return {k: cmap(0.85 * i / max(len(keys) - 1, 1)) for i, k in enumerate(keys)}


def mrt_energy_panel(ax, d, tr, letter, text, color):
    """One collision model: E_pot against time, over PIC and the kinetic envelope."""
    w_max = d.attrs['W_max']
    step = max(1, tr['wt'].size // 100)
    ax.plot(d['kinetic_theory']['wt'], d['kinetic_theory']['E_pot'], ':', color=C_THEORY, lw=lw)
    ax.plot(d['pic']['wt'], d['pic']['E_pot'], '-', color=C_PIC, lw=1.1)
    ax.plot(tr['wt'], tr['E_pot'], '-', color=color, lw=0.6, marker='x', ms=2.5, mew=0.5, markevery=step)
    ax.set_yscale('log')
    ax.set_xlim(0, w_max)
    ax.set_ylim(1e-4, 10)
    ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune='upper'))
    ax.set_xlabel(WT_LABEL)
    ax.text(0.03, 0.95, rf'\textbf{{{letter})}} {text}', transform=ax.transAxes, ha='left', va='top', fontsize=7, zorder=10)


def tau_scan_curves(ax, scans, label, ylabel):
    """Loss against the BGK relaxation time, one curve per stencil, the dot at its optimal tau."""
    qs = sorted(scans)
    colors = plasma_colors(qs)
    for q in qs:
        sc = scans[q]
        tau, loss, b = sc['tau'], sc['loss'], int(sc.attrs['best'])
        ax.plot(tau, loss, '-', color=colors[q], lw=lw, label=label(sc))
        ax.plot(tau[b], loss[b], 'o', color=colors[q], ms=4.5, mec='white', mew=0.6, zorder=5)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(min(scans[q]['tau'][0] for q in qs), max(scans[q]['tau'][-1] for q in qs))
    ax.set_xlabel(r'$\tau$')
    ax.set_ylabel(ylabel)
    return colors


def mrt_legend(fig, d, path):
    """Figure legend above the panel grid, then save."""
    handles = [*[Line2D([0], [0], color=MRT_COLORS[v], lw=0.6, marker='x', ms=3, mew=0.6, label=t) for v, t in MRT_VARIANTS],
               Line2D([0], [0], color=C_PIC, lw=1.1, label='PIC'),
               Line2D([0], [0], color=C_THEORY, lw=lw, ls=':', label=gamma_label(d.attrs['gamma_theory']))]
    top = max(ax.get_position().y1 for ax in fig.axes)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, top), ncol=5, fontsize=7,
               handlelength=2.0, columnspacing=1.5)
    save(fig, path)


def landau_recurrence(d, path):
    """(a) collisionless (b) BGK (c) MRT on top; (d) the loss against tau, (e) delta against stencil size.

    Panel e also scores MRT in the weighted moment basis; the unweighted MRT points whose rates are linearly unstable
    (attribute unstable_stencils) are drawn hollow.
    """
    q = int(d.attrs['panel_stencil'])
    scans = read_scans(d['tau_scan'])
    summary = [(v, d['delta'][v]) for v in MRT_MARKERS if v in d['delta']]
    unstable = {int(u) for u in np.atleast_1d(d.attrs.get('unstable_stencils', []))}

    fig = plt.figure(figsize=(width, 4.6))
    gs = fig.add_gridspec(2, 3, wspace=0.06, hspace=0.32)
    first = None
    for c, (variant, letter) in enumerate(zip(['collisionless', 'BGK', 'MRT'], 'abc')):
        tr = d['traces'].get(variant)
        if tr is None:
            continue
        ax = fig.add_subplot(gs[0, c], sharey=first)
        first = first or ax
        head = rf'D2Q{q}, $\theta = {tr.attrs["theta"]:g}^\circ$'
        mrt_energy_panel(ax, d, tr, letter, rf'{tr.attrs["title"]}' '\n' rf'{head}', MRT_COLORS[variant])
        ax.set_ylim(1e-4, 1e2)
        if c == 0:
            ax.set_ylabel(EPOT_LABEL)
        else:
            ax.tick_params(labelleft=False)

    gs_err = gs[1, :].subgridspec(1, 2 if scans else 1, wspace=0.28, width_ratios=(1, 1.4) if scans else None)
    if scans:
        ax = fig.add_subplot(gs_err[0, 0])
        tau_scan_curves(ax, scans, lambda sc: rf"D2Q{sc.attrs['q']}", loss_label(d))
        ax.set_ylim(min(sc['loss'].min() for sc in scans.values()) / 15.0,
                    max(sc['loss'].max() for sc in scans.values()) * 2.5)
        ax.text(0.03, 0.95, r'\textbf{d)}', transform=ax.transAxes, ha='left', va='top', fontsize=7)
        ax.legend(loc='lower left', ncol=2, fontsize=5.5, handlelength=1.0, columnspacing=0.6,
                  labelspacing=0.2, handletextpad=0.4)

    ax = fig.add_subplot(gs_err[0, -1])
    qs = sorted({int(q) for _, s in summary for q in s['q']})
    for variant, s in summary:
        c = MRT_COLORS[variant]
        bad = [variant == 'MRT' and int(qq) in unstable for qq in s['q']]
        ax.plot(s['q'], s['delta'], '-', color=c, lw=lw, marker=MRT_MARKERS[variant], ms=4.5,
                mec='white', mew=0.5, markevery=[not b for b in bad], label=s.attrs['label'])
        if any(bad):
            hollow = [(qq, e) for qq, e, b in zip(s['q'], s['delta'], bad) if b]
            ax.plot(*zip(*hollow), MRT_MARKERS[variant], mfc='white', mec=c, ms=4.5, mew=0.8, zorder=6)
            ax.plot([], [], MRT_MARKERS[variant], mfc='white', mec=C_UNSTABLE, ms=4.5, mew=0.8,
                    label='linearly unstable')
    ax.set_xscale('log')
    ax.set_xticks(qs)
    ax.set_xticklabels([str(q) for q in qs])
    ax.tick_params(axis='x', which='minor', bottom=False, top=False)
    ax.set_xlabel(Q_LABEL)
    ax.set_yscale('log')
    ax.set_ylabel(delta_label(d.attrs['W_max']))
    err = np.concatenate([s['delta'] for _, s in summary])
    h, l = ax.get_legend_handles_labels()
    crowded = len(h) > 3
    # more than three entries do not fit under the data: two columns in headroom above it, the unstable entry last
    ax.set_ylim(err.min() / 6.0, err.max() * (60.0 if crowded else 5.0))
    ax.text(0.015, 0.95, rf"\textbf{{{'e' if scans else 'd'})}}", transform=ax.transAxes, ha='left', va='top', fontsize=7)
    if crowded:
        order = [i for i, x in enumerate(l) if x != 'linearly unstable'] + [i for i, x in enumerate(l) if x == 'linearly unstable']
        ax.legend([h[i] for i in order], [l[i] for i in order], loc='upper right', ncol=2, fontsize=6,
                  handlelength=1.8, columnspacing=0.8)
    else:
        ax.legend(loc='lower left', fontsize=6, handlelength=1.8)
    mrt_legend(fig, d, path)


def landau_mrt_1d(d, path):
    """Energy traces only: one row per stencil, one column per collision model."""
    stencils = list(d.attrs['stencils'])
    nrows = len(stencils)
    fig, axes = plt.subplots(nrows, len(MRT_VARIANTS), figsize=(width, 1.9 * nrows), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw=dict(wspace=0.06, hspace=0.08))
    for r, q in enumerate(stencils):
        g = d['traces'][f'D2Q{q}']
        for c, (variant, _) in enumerate(MRT_VARIANTS):
            ax = axes[r, c]
            tr = g[variant]
            letter = chr(ord('a') + r * len(MRT_VARIANTS) + c)
            mrt_energy_panel(ax, d, tr, letter, rf'{tr.attrs["title"]}' '\n' rf'{d1q_label(g)}', MRT_COLORS[variant])
            ax.set_ylim(1e-4, 1e2)
            ax.set_yticks([1e-4, 1e-2, 1e0])     # a 10^2 label would hit the row above
            if r < nrows - 1:
                ax.set_xlabel('')
        axes[r, 0].set_ylabel(EPOT_LABEL)
    mrt_legend(fig, d, path)


# --- Figs. 6, 10-12: kinetic_dispersion and its appendix figures -----------------------------

SUMMARY_STYLES = [(mcolors[1], 'o'), (mcolors[2], 's')]   # caption: D2Q9 red circles, D2Q141 green squares
# one colour per region, shared by the shaded bands and the error curves below them
REGION = {'extrap': ('#AA3377', '#f6e8ef', 'extrapolation'), 'interp': ('#4477AA', '#e6eef8', 'interpolation')}


def shade_regions(ax, k_max, k_train_min, label=True):
    """Tint the extrapolated and interpolated halves of the k axis, split at the bottom of the training window."""
    for (lo, hi), key in (((0.0, k_train_min), 'extrap'), ((k_train_min, k_max), 'interp')):
        _, fill, name = REGION[key]
        ax.axvspan(lo, hi, color=fill, lw=0, zorder=0)
        if label:
            ax.text(0.5 * (lo + hi) / k_max, 1.015, name, transform=ax.transAxes,
                    ha='center', va='bottom', fontsize=6.5, color='0.35')
    ax.axvline(k_train_min, color='0.6', lw=0.6, ls=':', zorder=1)


def kinetic_dispersion(d, path):
    """(a) damping and (b) dispersion of PIC and two stencils; (c, d) their error against stencil size."""
    k_max, k_train_min = d.attrs['k_max'], d.attrs['k_train_min']
    subset, all_qs = [int(q) for q in d.attrs['subset']], [int(q) for q in d.attrs['stencils']]
    kin, bohm = d['kinetic_theory'], d['bohm_gross']

    def overlay(ax, group, key, ylabel):
        ax.plot(group['PIC']['k_lambda_D'], group['PIC'][key], 'x', color=mcolors[0], ms=4, mew=0.8, zorder=4, label='PIC')
        for i, q in enumerate(subset):
            color, marker = SUMMARY_STYLES[i % len(SUMMARY_STYLES)]
            p = group[f'D2Q{q}']
            ax.plot(p['k_lambda_D'], p[key], marker, mfc='none', mec=color, ms=4, mew=0.8, zorder=3, label=f'D2Q{q}')
        ax.set_xlim(0, k_max)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel(r'$k\lambda_D$')
        ax.set_ylabel(ylabel)

    fig = plt.figure(figsize=(7.0, 4.4))
    gs = fig.add_gridspec(2, 2, wspace=0.33, hspace=0.45)
    ax_g, ax_w = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_eg = fig.add_subplot(gs[1, 0])
    ax_ew = fig.add_subplot(gs[1, 1], sharey=ax_eg)

    shade_regions(ax_g, k_max, k_train_min)
    ax_g.plot(kin['k_lambda_D'], kin['gamma'], '-k', lw=0.8, label='Kinetic theory')
    overlay(ax_g, d['damping'], 'gamma', r'$\gamma / \omega_p$')

    shade_regions(ax_w, k_max, k_train_min)
    ax_w.plot(kin['k_lambda_D'], kin['omega'], '-k', lw=0.8, label='Kinetic theory')
    ax_w.plot(bohm['k_lambda_D'], bohm['omega'], '--', color='0.45', lw=0.8, label='Bohm-Gross')
    overlay(ax_w, d['dispersion'], 'omega', r'$\omega_r / \omega_p$')
    ax_w.set_ylim(0.9, 2)

    # (a) keys the data, (b) the theory lines, each in its empty upper-left corner
    h, lab = ax_g.get_legend_handles_labels()
    ax_g.legend(h[1:], lab[1:], loc='upper left', fontsize=8, handlelength=1.0)
    h, lab = ax_w.get_legend_handles_labels()
    ax_w.legend(h[:2], lab[:2], loc='upper left', fontsize=8, handlelength=2.2)

    # one error panel per quantity, each region in the colour of its band above
    for ax, key, sym in ((ax_eg, 'gamma', r'\gamma / \omega_p'), (ax_ew, 'omega', r'\omega_r / \omega_p')):
        for region, ls, marker, mfc in (('interp', '-', 'o', None), ('extrap', '--', 's', 'white')):
            color = REGION[region][0]
            ax.plot(all_qs, d['error'][f'{key}_{region}'], ls, marker=marker, color=color, ms=4, mfc=mfc or color,
                    mec=color, mew=0.8, lw=0.8, label=REGION[region][2])
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(Q_LABEL)
        ax.set_xticks(all_qs)
        ax.set_xticklabels([str(q) for q in all_qs])
        ax.tick_params(axis='x', which='minor', bottom=False, top=False)
        ax.set_ylabel(rf'$L_2$ error in ${sym}$')
    ax_ew.tick_params(axis='y', which='both', labelleft=False)
    ax_eg.legend(loc='upper right', fontsize=8, handlelength=2.2)

    for ax, tag in zip((ax_g, ax_w, ax_eg, ax_ew), ('a)', 'b)', 'c)', 'd)')):
        ax.text(-0.19, 1.12, tag, transform=ax.transAxes, fontweight='bold', va='top')
    save(fig, path)


def remaining_stencils(d, path, key, ylabel, ylim):
    """One panel per stencil left out of kinetic_dispersion: this quantity against PIC and kinetic theory."""
    stencils = [int(q) for q in d.attrs['stencils']]
    k_max = d.attrs['k_max']
    kin, bohm = d['kinetic_theory'], d.get('bohm_gross')
    ncols = min(3, len(stencils))
    nrows = int(np.ceil(len(stencils) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 2.0 * nrows), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw=dict(wspace=0.08, hspace=0.10))
    for j, q in enumerate(stencils):
        ax, g = axes.flat[j], d[f'D2Q{q}']
        ax.plot(kin['k_lambda_D'], kin[key], '-k', lw=0.8, zorder=2)
        if bohm is not None:
            ax.plot(bohm['k_lambda_D'], bohm['omega'], '--', color='0.45', lw=0.8, zorder=1)
        ax.plot(g['PIC']['k_lambda_D'], g['PIC'][key], 'x', color=mcolors[0], ms=4, mew=0.8, zorder=4)
        ax.plot(g['LBM']['k_lambda_D'], g['LBM'][key], 'o', mfc='none', mec=mcolors[1], ms=4, mew=0.8, zorder=3)
        ax.text(0.04, 0.94, rf"\textbf{{{string.ascii_lowercase[j]})}} D2Q{q}", transform=ax.transAxes,
                ha='left', va='top', fontsize=7)
        ax.set_xlim(0, k_max)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_ylim(*ylim)

    for j in range(len(stencils), nrows * ncols):
        axes.flat[j].set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel(ylabel)
    for c in range(ncols):
        axes[-1, c].set_xlabel(r'$k\lambda_D$')

    handles = [Line2D([0], [0], ls='none', marker='x', color=mcolors[0], ms=4, mew=0.8, label='PIC'),
               Line2D([0], [0], ls='none', marker='o', mec=mcolors[1], mfc='none', ms=4, mew=0.8, label='VP-LBM'),
               Line2D([0], [0], color='k', lw=0.8, label='Kinetic theory')]
    if bohm is not None:
        handles.append(Line2D([0], [0], color='0.45', lw=0.8, ls='--', label='Bohm-Gross'))
    top = max(ax.get_position().y1 for ax in axes.flat if ax.get_visible())
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), bbox_to_anchor=(0.5, top),
               fontsize=8, columnspacing=1.5)
    save(fig, path)


def remaining_stencils_damping(d, path):
    remaining_stencils(d, path, 'gamma', r'$\gamma / \omega_p$', (-0.03, 0.55))


def remaining_stencils_dispersion(d, path):
    remaining_stencils(d, path, 'omega', r'$\omega_r / \omega_p$', (0.9, 2.0))


def relaxation_rates_appendix(d, path):
    """Every relaxation rate against k, one panel per stencil, coloured by moment degree."""
    stencils = [int(q) for q in d.attrs['stencils']]
    k_max = d.attrs['k_max']
    rates = {q: d[f'D2Q{q}'] for q in stencils}
    all_s = np.concatenate([g['s'][np.isfinite(g['s'])] for g in rates.values()])
    all_s = all_s[all_s > 0.0]
    rate_ylim = (10.0 ** np.floor(np.log10(all_s.min())) / 3.0, 10.0 ** np.ceil(np.log10(all_s.max())) * 3.0)

    # one colour per moment degree n, shared by every panel and keyed by a single colour bar
    n_max = max(g['s'].shape[1] for g in rates.values()) + 1
    rate_cmap = matplotlib.colors.ListedColormap(plt.cm.turbo(np.linspace(0.05, 0.95, n_max - 1)))
    rate_norm = matplotlib.colors.BoundaryNorm(np.arange(1.5, n_max + 1.5), rate_cmap.N)

    n = len(stencils)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.75 * nrows), sharex=True, sharey=True,
                             squeeze=False, gridspec_kw=dict(wspace=0.08, hspace=0.10))
    for j, q in enumerate(stencils):
        ax, g = axes.flat[j], rates[q]
        for i in range(g['s'].shape[1]):
            ax.plot(g['k_lambda_D'], g['s'][:, i], '-', lw=0.8, color=rate_cmap(rate_norm(i + 2)))
        ax.text(0.04, 0.94, rf"\textbf{{{string.ascii_lowercase[j]})}} D2Q{q}", transform=ax.transAxes,
                ha='left', va='top', fontsize=7)
        ax.set_yscale('log')
        ax.set_ylim(rate_ylim)
        ax.set_xlim(0, k_max)
        ax.set_xticks([0, 0.2, 0.4, 0.6])

    for j in range(n, nrows * ncols):
        axes.flat[j].set_visible(False)
    for r in range(nrows):
        axes[r, 0].set_ylabel(r'$s_n$')
    for c in range(ncols):
        axes[-1, c].set_xlabel(r'$k\lambda_D$')

    sm = matplotlib.cm.ScalarMappable(norm=rate_norm, cmap=rate_cmap)
    cb = fig.colorbar(sm, ax=axes, pad=0.015, fraction=0.03, aspect=30)
    cb.set_label(r'Moment degree $n$')
    cb.set_ticks(range(2, n_max + 1, 2))
    cb.ax.minorticks_off()
    save(fig, path)


# --- Fig. 5: landau_mrt_scaling_D2Q49 --------------------------------------------------------

SCALING_VARIANTS = [('collisionless', 'Collisionless'), ('MRT_fixed', r'MRT, trained $s_n$'),
                    ('MRT_scaled', r'MRT, $s_n$ rescaled')]
SCALING_COLORS = {'collisionless': mcolors[5], 'MRT_fixed': mcolors[1], 'MRT_scaled': mcolors[2]}   # blue is PIC
SCALING_MARKERS = {'collisionless': 'o', 'MRT_fixed': '^', 'MRT_scaled': 'v'}


def landau_mrt_scaling(d, path):
    """The rescaled-rate traces on the coarsest and the finest grid, beside delta against L_x."""
    w_max = d.attrs['W_max']
    lxs = [int(lx) for lx in d.attrs['Lx_grid']]
    lx_train = int(d.attrs['Lx_train'])
    color = SCALING_COLORS['MRT_scaled']

    fig = plt.figure(figsize=(width, width / 3.1))
    gs = fig.add_gridspec(1, 4, width_ratios=(1.3, 1.3, 0.18, 1.3), wspace=0.16)   # the empty third column is the gap before (c)
    axes = [fig.add_subplot(gs[0, i]) for i in (0, 1, 3)]
    for c, lx in enumerate((lxs[0], lxs[-1])):
        ax, tr = axes[c], d['traces'][f'Lx_{lx:04d}']
        ax.plot(d['pic']['wt'], d['pic']['E_pot'], color=C_PIC, lw=1.1, zorder=2)
        ax.plot(d['kinetic_theory']['wt'], d['kinetic_theory']['E_pot'], ':', color=C_THEORY, lw=lw, zorder=1)
        if 'wt' not in tr:
            ax.text(0.5, 0.5, 'not run', transform=ax.transAxes, ha='center', va='center', fontsize=6,
                    color=C_THEORY, zorder=10, bbox=dict(facecolor='white', edgecolor='none'))
        else:
            step = max(1, tr['wt'].size // 100)
            ax.plot(tr['wt'], tr['E_pot'], '-', color=color, lw=0.6, marker='x', ms=2.5, mew=0.5, markevery=step, zorder=3)
        ax.set_yscale('log')
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune='upper'))
        ax.set_xlim(0, w_max)
        ax.set_ylim(1e-4, 10)
        ax.set_xlabel(WT_LABEL)
        ax.text(0.03, 0.95, rf'\textbf{{{chr(ord("a") + c)})}} $L_x = {lx}$, $\omega_p\Delta t = {tr.attrs["omega_p_dt"]:.2g}$',
                transform=ax.transAxes, ha='left', va='top', fontsize=6, zorder=10)
        ax.tick_params(labelleft=(c == 0))
    axes[0].set_ylabel(EPOT_LABEL)

    # (c): delta against L_x, a line per collision model, with the trained grid greyed
    ax, ys = axes[2], []
    for variant, _ in SCALING_VARIANTS:
        g = d['delta'][variant]
        ax.plot(g['Lx'], g['delta'], '-', color=SCALING_COLORS[variant], lw=lw, marker=SCALING_MARKERS[variant], ms=4,
                mec='white', mew=0.6, zorder=3)
        ys += list(g['delta'])
    ax.axvline(lx_train, color='0.88', lw=5, zorder=0)
    ax.text(lx_train * 1.06, 0.96, 'trained', transform=ax.get_xaxis_transform(), ha='left', va='top', fontsize=6, color=C_THEORY)
    ax.set_yscale('log')
    ax.set_ylim(np.nanmin(ys) / 8.0, np.nanmax(ys) * 15.0)
    ax.set_xscale('log')
    ax.set_xlim(lxs[0] / 1.3, lxs[-1] * 1.3)
    ax.set_xticks(lxs)
    ax.set_xticklabels([str(lx) for lx in lxs])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r'$L_x$')
    ax.tick_params(axis='x', labelsize=6)
    ax.text(0.03, 0.95, r'\textbf{c)}', transform=ax.transAxes, ha='left', va='top', fontsize=7, zorder=10)
    ax.set_ylabel(delta_label(w_max))
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo / 6.0, hi)

    trace = [Line2D([0], [0], color=color, lw=0.6, marker='x', ms=3, mew=0.6, label=dict(SCALING_VARIANTS)['MRT_scaled']),
             Line2D([0], [0], color=C_PIC, lw=1.1, label='PIC'),
             Line2D([0], [0], color=C_THEORY, lw=lw, ls=':', label='Kinetic theory')]
    axes[0].legend(handles=trace, loc='upper right', bbox_to_anchor=(1.0, 0.88), fontsize=5.5, handlelength=1.6,
                   labelspacing=0.25, borderpad=0.4)
    models = [Line2D([0], [0], color=SCALING_COLORS[v], marker=SCALING_MARKERS[v], lw=lw, ms=3.5, mec='white', mew=0.6, label=t)
              for v, t in SCALING_VARIANTS]
    axes[2].legend(handles=models, loc='lower left', fontsize=5.5, handlelength=1.6, labelspacing=0.25, borderpad=0.4)
    save(fig, path)


# --- Fig. 8: landau_collision_models ---------------------------------------------------------

CM_FIXED = [('collisionless', 'Collisionless'), ('MRT_trained', r'MRT, trained $s_n$')]
CM_COLORS = {'collisionless': mcolors[5], 'MRT_trained': 'black'}   # blue is PIC
CM_STYLES = {'collisionless': '--', 'MRT_trained': '-.'}
HYPER_KEY = r'$\tau_n = \left(\frac{n_{\max}}{n}\right)^p\left(\tau_{n = n_{\max}} - \frac{1}{2}\right) + \frac{1}{2}$'
LEGEND_PAD = 0.012


def place_legend(fig, axes, handles, above, **kw):
    """Figure legend centred just outside the given axes, clear of their titles, ticks and labels."""
    r = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(r).transformed(fig.transFigure.inverted()) for ax in axes]
    y = max(b.y1 for b in boxes) + LEGEND_PAD if above else min(b.y0 for b in boxes) - LEGEND_PAD
    fig.legend(handles=handles, loc='lower center' if above else 'upper center', bbox_to_anchor=(0.5, y), fontsize=7, **kw)


def landau_collision_models(d, path):
    """Top: the best trace of BGK, Lenard-Bernstein, hypercollisions and the trained MRT.
    Bottom: (e) delta against tau_{n_max} for every model, (f) tau_n against moment degree at each optimum."""
    w_max, n_max = d.attrs['W_max'], int(d.attrs['n_max'])
    fam = {float(g.attrs['p']): g for g in d['scan'].values()}
    fixed = d['fixed']
    colors = plasma_colors(fam)

    fig = plt.figure(figsize=(width, 4.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.1], hspace=0.5)
    sub = gs[0].subgridspec(1, 4, wspace=0.08)
    top = []
    for c, (name, letter) in enumerate(zip(('BGK', 'lenard_bernstein', 'hypercollisions', 'MRT_trained'), 'abcd')):
        tr = d['traces'][name]
        ax = fig.add_subplot(sub[0, c], sharey=top[0] if top else None)
        ax.plot(d['pic']['wt'], d['pic']['E_pot'], color=C_PIC, lw=1.1, zorder=2)
        ax.plot(d['kinetic_theory']['wt'], d['kinetic_theory']['E_pot'], ':', color=C_THEORY, lw=lw, zorder=1)
        if 'wt' not in tr:
            ax.text(0.5, 0.5, 'not run', transform=ax.transAxes, ha='center', va='center', fontsize=6,
                    color=C_THEORY, zorder=10, bbox=dict(facecolor='white', edgecolor='none'))
        else:
            step = max(1, tr['wt'].size // 100)
            ax.plot(tr['wt'], tr['E_pot'], '-', color=C_LBM, lw=0.6, marker='x', ms=2.5, mew=0.5, markevery=step, zorder=3)
            if 'tau_nmax' in tr.attrs:
                ax.text(0.96, 0.95, rf"$\tau_{{n = {n_max}}} = {tr.attrs['tau_nmax']:.3g}$", transform=ax.transAxes,
                        ha='right', va='top', fontsize=6, zorder=10)
        ax.set_yscale('log')
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=5, prune='upper'))
        ax.set_xlim(0, w_max)
        ax.set_ylim(1e-4, 10)
        ax.set_xlabel(WT_LABEL)
        ax.set_title(tr.attrs['title'], fontsize=7, pad=6)
        ax.text(0.03, 0.95, rf'\textbf{{{letter})}}', transform=ax.transAxes, ha='left', va='top', fontsize=7, zorder=10)
        if top:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel(EPOT_LABEL)
        top.append(ax)

    sub = gs[1].subgridspec(1, 3, wspace=0.3)
    ax = fig.add_subplot(sub[0, :2])
    for variant, _ in CM_FIXED:
        if variant in fixed:
            ax.axhline(fixed[variant].attrs['delta'], color=CM_COLORS[variant], lw=lw, linestyle=CM_STYLES[variant], zorder=2)
    for p, sc in fam.items():
        b = int(sc.attrs['best'])
        ax.plot(sc['tau'], sc['delta'], '-', color=colors[p], lw=lw, zorder=3)
        ax.plot(sc['tau'][b], sc['delta'][b], 'o', color=colors[p], ms=4.5, mec='white', mew=0.6, zorder=5)
    taus = np.concatenate([sc['tau'] for sc in fam.values()])
    ax.set_xscale('log')
    ax.set_xlim(taus.min(), taus.max())
    ax.set_yscale('log')
    ax.set_xlabel(rf'$\tau_{{n = {n_max}}}$')
    ax.set_ylabel(delta_label(w_max))
    ax.text(0.97, 0.95, r'\textbf{e)}', transform=ax.transAxes, ha='right', va='top', fontsize=7, zorder=10)

    ax_f = fig.add_subplot(sub[0, 2])
    for p in fam:
        g = d['ladder'][f'p_{p:g}']
        ax_f.plot(g['n'], g['tau'], '-', color=colors[p], lw=lw, marker='o', ms=2.5, mec='white', mew=0.4, zorder=3)
    if 'trained' in d['ladder']:
        g = d['ladder']['trained']
        ax_f.plot(g['n'], g['tau'], color=CM_COLORS['MRT_trained'], lw=lw, linestyle=CM_STYLES['MRT_trained'],
                  marker='o', ms=2.5, mec='white', mew=0.4, zorder=4)
    ax_f.set_yscale('log')
    ax_f.set_xticks(np.arange(2, n_max + 1, 2))
    ax_f.set_xlabel(r'moment degree $n$')
    ax_f.set_ylabel(r'$\tau_n$')
    ax_f.text(0.97, 0.95, r'\textbf{f)}', transform=ax_f.transAxes, ha='right', va='top', fontsize=7, zorder=10)

    traces = [Line2D([0], [0], color=C_LBM, lw=0.6, marker='x', ms=3, mew=0.6, label='VP-LBM, D2Q49'),
              Line2D([0], [0], color=C_PIC, lw=1.1, label='PIC'),
              Line2D([0], [0], color=C_THEORY, lw=lw, ls=':', label='Kinetic theory (Canosa 1973)')]
    place_legend(fig, top, traces, above=True, ncol=3, handlelength=2.0, columnspacing=1.5)
    handles = [Line2D([0], [0], color=colors[p], lw=lw, label=sc.attrs['label']) for p, sc in fam.items()]
    handles += [Line2D([0], [0], color=CM_COLORS[v], lw=lw, linestyle=CM_STYLES[v], label=t) for v, t in CM_FIXED if v in fixed]
    place_legend(fig, [ax], handles, above=False, ncol=3, handlelength=2.0, columnspacing=1.5,
                 title=HYPER_KEY + '\n', title_fontsize=7)
    save(fig, path)


# --- Fig. 7: landau_accuracy_cost -----------------------------------------------------------

def n_label(n):
    e = int(np.log10(n))
    return rf'$10^{{{e}}}$' if n == 10 ** e else rf'${n / 10 ** e:.0f}\!\times\!10^{{{e}}}$'


def landau_accuracy_cost(d, path):
    """(a) E_pot of the runs circled in (b), beside (b) the error eps_env against the time to solution."""
    pic, lbm, traces = d['pic'], d['lbm'], d['traces']
    w_max = d.attrs['wt_max']
    fig, (ax_t, ax) = plt.subplots(1, 2, figsize=(width, 2.8), gridspec_kw=dict(wspace=0.3))

    # (b): PIC, a line per omega_p dt through the particle numbers
    pic = {float(g.attrs['omega_p_dt']): g for g in pic.values()}
    wdt_p = sorted(pic)
    wcol = dict(zip(wdt_p, plt.cm.Blues(np.linspace(0.95, 0.45, len(wdt_p)))))
    for w in wdt_p:
        n, t, a = pic[w]['N_p'][()], pic[w]['time'][()], pic[w]['eps_env'][()]
        ax.plot(t, a, '-o', color=wcol[w], ms=3.5, lw=0.8, mec='white', mew=0.5, label=rf'PIC, $\omega_p\Delta t = {w:g}$')
        if w == min(wdt_p):                                # the right-most line: N_p written above its points
            for i, (ni, ti, ai) in enumerate(zip(n, t, a)):
                last = i == len(n) - 1
                text = r'$N_p = ' + n_label(ni)[1:] if i == 0 else n_label(ni)
                ax.annotate(text, (ti, ai), xytext=(3, 7) if last else (0, 4), textcoords='offset points', fontsize=5.5,
                            ha='center')

    # (b): VP-LBM, a line per stencil through the grids, the marker giving omega_p dt
    lbm = {int(g.attrs['q']): g for g in lbm.values()}
    qs = sorted(lbm)
    qcol = dict(zip(qs, plt.cm.plasma(np.linspace(0.05, 0.8, len(qs)))))
    wdt_l = sorted({round(float(w), 4) for g in lbm.values() for w in g['omega_p_dt']}, reverse=True)
    wmk = dict(zip(wdt_l, ('o', 's', '^', 'D')))
    for q in qs:
        w, t, a = lbm[q]['omega_p_dt'][()], lbm[q]['time'][()], lbm[q]['eps_env'][()]
        ax.plot(t, a, '-', color=qcol[q], lw=0.8, zorder=2, label=f'VP-LBM D2Q{q}')
        for wi, ti, ai in zip(w, t, a):
            ax.plot(ti, ai, wmk[round(float(wi), 4)], color=qcol[q], ms=4, mec='white', mew=0.5, zorder=3)
            if q == qs[-1]:                                # omega_p dt written above the largest stencil
                ax.annotate(f'{wi:.2g}', (ti, ai), xytext=(0, 3.5), textcoords='offset points', fontsize=5.5, ha='center')
                if wi == max(w):
                    ax.annotate(r'$\omega_p\Delta t$:', (ti, ai), xytext=(-9, 3.5), textcoords='offset points',
                                fontsize=5.5, ha='right')

    h, _ = ax.get_legend_handles_labels()
    h = h[:len(wdt_p)] + [plt.Line2D([], [], ls='')] * max(0, len(qs) - len(wdt_p)) + h[len(wdt_p):]   # PIC | VP-LBM
    ax.legend(handles=h, fontsize=6, loc='upper right', ncol=2, handlelength=1.2, columnspacing=0.6, borderaxespad=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    xlo, xhi = ax.get_xlim()
    ax.set_xlim(xlo, xhi * 1.7)                            # room for the last N_p label above its point
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo / 1.2, hi * 5)                          # room for the key above the data
    ax.set_xlabel('Time to solution (s)')
    ax.set_ylabel(r'$\epsilon_{\rm env}$')

    # (a): the traces, each run ringed in (b)
    runs = sorted((g for k, g in traces.items() if k.startswith('pic')), key=lambda g: int(g.attrs['N_p']))
    for i, g in enumerate(runs):
        n, w, t, e = int(g.attrs['N_p']), float(g.attrs['omega_p_dt']), g['wt'][()], g['E_pot'][()]
        ax_t.plot(t, e, '-', color=wcol[w], lw=1.1, zorder=4, label=rf'PIC, $\omega_p\Delta t = {w:g}$' if i == 0 else None)
        ax_t.text(w_max - 1, np.median(e[t > w_max - 10]) * 1.8, r'$N_p = ' + n_label(n)[1:], color=wcol[w], fontsize=6,
                  ha='right', va='bottom')
        k = list(pic[w]['N_p'][()]).index(n)
        ax.plot(pic[w]['time'][k], pic[w]['eps_env'][k], 'o', mfc='none', mec='k', ms=7.5, mew=0.6, zorder=5)
    g = traces['lbm_D2Q49']
    t, e = g['wt'][()], g['E_pot'][()]
    ax_t.plot(t, e, '-', color=qcol[49], lw=0.6, marker='x', ms=2.5, mew=0.5, markevery=max(1, len(t) // 100), zorder=6,
              label='VP-LBM D2Q49')
    k = int(np.argmin(np.abs(lbm[49]['omega_p_dt'][()] - g.attrs['omega_p_dt'])))
    ax.plot(lbm[49]['time'][k], lbm[49]['eps_env'][k], 'o', mfc='none', mec='k', ms=7.5, mew=0.6, zorder=5)
    gamma, (t0, e0) = d.attrs['gamma_theory'], d.attrs['decay_anchor']
    tl = np.linspace(0, w_max, 200)
    ax_t.plot(tl, e0 * np.exp(-2 * gamma * (tl - t0)), ':', color=C_THEORY, lw=lw, zorder=8, label=gamma_label(gamma))
    ax_t.set_yscale('log')
    ax_t.set_xlim(0, w_max)
    ax_t.set_ylim(1e-6, 30)
    ax_t.set_xlabel(WT_LABEL)
    ax_t.set_ylabel(EPOT_LABEL)
    ax_t.legend(fontsize=6, loc='upper right', handlelength=1.6)

    for a_, lab in ((ax_t, 'a'), (ax, 'b')):
        a_.text(-0.17, 1.0, rf'\textbf{{{lab})}}', transform=a_.transAxes, ha='left', va='bottom', fontsize=8)
    save(fig, path)


# --- driver ------------------------------------------------------------------------------------

# figure -> the function that draws it from its group in figure_data.h5
FIGURES = {
    'langmuir_combined': langmuir_combined,                                   # Fig. 2
    'landau_collisionless': landau_collisionless,                             # Fig. 3
    'landau_recurrence': landau_recurrence,                                   # Fig. 4
    'landau_mrt_scaling_D2Q49': landau_mrt_scaling,                           # Fig. 5
    'kinetic_dispersion': kinetic_dispersion,                                 # Fig. 6
    'landau_accuracy_cost': landau_accuracy_cost,                             # Fig. 7
    'landau_collision_models': landau_collision_models,                       # Fig. 8
    'landau_mrt_1d': landau_mrt_1d,                                           # Fig. 9
    'relaxation_rates_appendix_diagonal': relaxation_rates_appendix,          # Fig. 10
    'remaining_stencils_diagonal_damping': remaining_stencils_damping,        # Fig. 11
    'remaining_stencils_diagonal_dispersion': remaining_stencils_dispersion,  # Fig. 12
}


def main():
    ap = argparse.ArgumentParser(description='Draw the paper\'s figures from figure_data.h5.')
    ap.add_argument('figures', nargs='*', metavar='figure', help='figures to draw (default: all): ' + ', '.join(FIGURES))
    ap.add_argument('--out', default=os.path.join(HERE, 'figures'), help='output directory (default: figures/)')
    args = ap.parse_args()

    unknown = [f for f in args.figures if f not in FIGURES]
    if unknown:
        ap.error(f"unknown figure(s): {', '.join(unknown)}")
    os.makedirs(args.out, exist_ok=True)
    for name in args.figures or FIGURES:
        FIGURES[name](load(name), os.path.join(args.out, f'{name}.pdf'))


if __name__ == '__main__':
    main()
