# -*- coding: utf-8 -*-
"""Publication figures: primary Kr L2,3-MM Auger spectrum (EE events) with the FAC spectrum,
one figure for the L3 and one for the L2 hole, and both side by side as (a) L3, (b) L2.

    E2 (column 1) gated on the 2p photoelectron: 2p3/2 (L3) 145-165 eV, 2p1/2 (L2) 95-110 eV
    E1 (column 0) projected: the primary Auger electron

Binning: E1 is recorded on a discrete grid (TOF digitisation, steps of ~1.6 eV at 1100 eV
to ~3.3 eV at 1700 eV). Uniform bins hold alternately one or two steps, which gives a comb
pattern, so the bins follow the grid: the steps are found from the recorded values
(main_grid), edges lie halfway between steps, and each bin holds STEPS_PER_BIN steps.
The spectrum is shown as counts per eV.

FAC: primary lines (Kr+ 2p-1 -> Kr2+) of the consistent cascade
($KR_FAC_DIR/cascade_lines.csv, q_emitting = 1; see README), unshifted and
not broadened: the line intensities are summed in the same bins as the data. One overall
factor puts FAC on the plot (strongest bin = FAC_HEIGHT x data maximum), so the relative
FAC intensities are those of the calculation and nothing is fitted to the data.
Data: grey filled histogram (EE events as recorded); FAC: translucent blue hatched bars.

Not in FAC: the L3-MM lines of 2p3/2-1 4p-1 / 4s-1 after L2-L3N Coster-Kronig decay (10.6 % of
the L2 decay, not followed in the FAC cascade; bumps near 1320 and 1460 eV in the L2 gate),
and the Kr 3p photoelectron (1830 - 214 eV, ~1620 eV) in coincidence with its CK electron
(90-102 eV, inside the L2 gate). EE events have exactly two detected electrons, so channels
that start long cascades (3p-2, 3p-1 3d-1) are under-represented relative to FAC.

Data: all monomer runs at 1830 eV, EE: data/processed/monomer_clusters_KE/NNN_EE_kinetic_energy.npy
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

# Paths (safe for script + notebook)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "monomer_clusters_KE")
FAC_DIR = os.environ.get("KR_FAC_DIR", os.path.expanduser("~/Desktop/FAC/Kr 2p/09_consistent_cascade"))
FAC_LINES = os.path.join(FAC_DIR, "cascade_lines.csv")
FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---- data selection ----
RUNS = ["006", "023", "024", "025", "042", "043", "044", "045", "046"]   # monomers, 1830 eV
SUBSET = "EE"
HOLES = [
    dict(hole="L3", gate=(145, 165), label=r"2p$_{3/2}$",
         outfile="EE_LMM_L3_FAC_overlay"),
    dict(hole="L2", gate=(95, 110), label=r"2p$_{1/2}$",
         outfile="EE_LMM_L2_FAC_overlay"),
]
# Peak labels: (energy in eV, text); the energies are the FAC 09 centroids of the Kr2+ final
# states (3p-2, 3p-1 3d-1, 3d-2, 3d-1 4p-1); the label is put above the data maximum near it.
# The 3p photoelectron in the L2 gate (1830 - 214 eV) is coincident with its CK electron.
PEAK_LABELS = {
    "L3": [(1213.8, r"L$_3$M$_{2,3}$M$_{2,3}$"), (1333.3, r"L$_3$M$_{2,3}$M$_{4,5}$"),
           (1465.3, r"L$_3$M$_{4,5}$M$_{4,5}$"), (1560.1, r"L$_3$M$_{4,5}$N$_{2,3}$")],
    "L2": [(1260.1, r"L$_2$M$_{2,3}$M$_{2,3}$"), (1381.7, r"L$_2$M$_{2,3}$M$_{4,5}$"),
           (1517.5, r"L$_2$M$_{4,5}$M$_{4,5}$"), (1621.0, r"3p photoelectron")],
}
PEAK_WINDOW = 20.0             # eV, the label sits above the data maximum within +-PEAK_WINDOW
RANGE = (1100, 1700)           # eV
STEPS_PER_BIN = 2              # E1 grid steps per bin (3.3 eV at 1100 eV to 6.5 eV at 1700 eV)
FAC_HEIGHT = 0.6               # strongest FAC bin as a fraction of the data maximum

# ---- plot style (as in the other *_pub.py scripts) ----
FIGSIZE = (7, 5)
LABEL_FONTSIZE = 19
TICK_FONTSIZE = 17
LEGEND_FONTSIZE = 17
PANEL_FONTSIZE = 19
PEAK_FONTSIZE = 15
COMBINED_FIGSIZE = (13, 5.2)
COMBINED_OUTFILE = "EE_LMM_L3_L2_FAC_overlay"   # (a) L3 and (b) L2 side by side
EXP_FILL = "#D9D9D9"           # data: light grey filled histogram
EXP_EDGE = "0.35"              # with a thin dark outline
EXP_LINEWIDTH = 1.0
FAC_COLOR = "#0072B2"          # FAC: translucent blue bars with slanted hatching
FAC_ALPHA = 0.35
FAC_HATCH = "////"
FAC_LINEWIDTH = 1.2

XLABEL = "Electron kinetic energy (eV)"
YLABEL = "Counts"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 1.4,
    "mathtext.default": "regular",
})


def fac_histogram(hole, edges):
    """FAC primary lines of one hole, unbroadened: line intensities summed in the bins of the
    data histogram (intensity per eV)."""
    f = np.genfromtxt(FAC_LINES, delimiter=",", names=True, dtype=None, encoding=None)
    f = f[(f["hole"] == hole) & (f["q_emitting"] == 1) & (f["particle"] == "electron") & (f["energy_eV"] > 1000)]
    return np.histogram(f["energy_eV"], bins=edges, weights=f["intensity_per_hole"])[0] / np.diff(edges)


def main_grid(e):
    """The steps of the discrete E1 grid. Every step is recorded as a close pair of values:
    a main value holding nearly all events and a weakly populated neighbour (~1 % of the
    gated events). Main values are those above the running median of the counts; a step
    missed by this (gap > 1.5 x local step) is filled with the recorded value nearest its
    middle, and of two values closer than half a step the weaker is dropped."""
    u, cnt = np.unique(e[(e >= RANGE[0] - 20) & (e <= RANGE[1] + 20)], return_counts=True)
    c = dict(zip(u, cnt))
    med = np.array([np.median(cnt[max(0, i - 6):i + 7]) for i in range(len(u))])
    m = list(u[cnt > med])
    for _ in range(3):
        g = np.diff(m)
        loc = np.array([np.median(g[max(0, i - 5):i + 6]) for i in range(len(g))])
        new = [m[0]]
        for i, gi in enumerate(g):
            if gi > 1.5 * loc[i]:
                new.append(u[np.argmin(abs(u - 0.5 * (m[i] + m[i + 1])))])
            new.append(m[i + 1])
        m = sorted(set(new))
        g = np.diff(m)
        loc = np.array([np.median(g[max(0, i - 5):i + 6]) for i in range(len(g))])
        drop = {m[i] if c[m[i]] < c[m[i + 1]] else m[i + 1] for i, gi in enumerate(g) if gi < 0.5 * loc[i]}
        m = [v for v in m if v not in drop]
    return np.array(m)


def grid_edges(e):
    """Bin edges halfway between grid steps, STEPS_PER_BIN steps per bin, so every bin holds
    the same number of steps."""
    m = main_grid(e)
    edges = (0.5 * (m[1:] + m[:-1]))[::STEPS_PER_BIN]
    return edges[(edges >= RANGE[0]) & (edges <= RANGE[1])]


data = np.concatenate([np.asarray(np.load(Path(DATA_PATH) / f"{r}_{SUBSET}_kinetic_energy.npy", mmap_mode="r"))
                       for r in RUNS])
data = data[np.isfinite(data[:, :2]).all(axis=1) & (data[:, 0] > 0)]
data[:, 0] = np.round(data[:, 0], 2)
edges = grid_edges(data[:, 0])
widths = np.diff(edges)
print(f"{len(widths)} bins of {STEPS_PER_BIN} grid steps, {widths.min():.1f}-{widths.max():.1f} eV wide")
xc = 0.5 * (edges[:-1] + edges[1:])

def draw(ax, cfg, panel=None):
    """Data histogram and FAC bars of one hole on ax; panel = "(a)", "(b)" or None."""
    sel = (data[:, 1] >= cfg["gate"][0]) & (data[:, 1] <= cfg["gate"][1])
    y = np.histogram(data[sel, 0], bins=edges)[0] / widths          # counts per eV

    # FAC lines without broadening, one overall factor (strongest bin = FAC_HEIGHT x data maximum)
    fac = fac_histogram(cfg["hole"], edges)
    fac = fac / fac.max() * FAC_HEIGHT * y.max()

    ax.stairs(y, edges, fill=True, color=EXP_FILL, zorder=1)
    ax.stairs(y, edges, color=EXP_EDGE, linewidth=EXP_LINEWIDTH, zorder=2)
    ax.stairs(fac, edges, fill=True, color=mcolors.to_rgba(FAC_COLOR, FAC_ALPHA), linewidth=0, zorder=3)
    ax.stairs(fac, edges, fill=True, facecolor="none", edgecolor=FAC_COLOR, hatch=FAC_HATCH,
              linewidth=0, zorder=4)                              # hatch as its own layer (PDF-safe)
    ax.stairs(fac, edges, color=FAC_COLOR, linewidth=FAC_LINEWIDTH, zorder=5)
    handles = [Patch(facecolor=EXP_FILL, edgecolor=EXP_EDGE, linewidth=EXP_LINEWIDTH),
               Patch(facecolor=mcolors.to_rgba(FAC_COLOR, FAC_ALPHA), edgecolor=FAC_COLOR, hatch=FAC_HATCH,
                     linewidth=FAC_LINEWIDTH)]

    xc = 0.5 * (edges[:-1] + edges[1:])
    for e, text in PEAK_LABELS[cfg["hole"]]:                       # vertical labels above the peaks
        top = y[abs(xc - e) <= PEAK_WINDOW].max() + 0.03 * y.max()
        ax.plot([e, e], [top, top + 0.05 * y.max()], color="0.25", linewidth=1.0, zorder=6)
        ax.text(e, top + 0.065 * y.max(), text, rotation=90, ha="center", va="bottom",
                fontsize=PEAK_FONTSIZE, zorder=6)

    ax.set_xlim(*RANGE)
    ax.set_ylim(0, 1.75 * y.max())                                 # room for the labels
    ax.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    ax.xaxis.set_major_locator(MultipleLocator(100))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE, length=7,
                   width=1.4, direction="in", top=True, right=True)
    ax.tick_params(axis="both", which="minor", length=4, width=1.1,
                   direction="in", top=True, right=True)
    ax.tick_params(axis="x", which="major", pad=8)
    ax.tick_params(axis="y", which="both", labelleft=False)
    ax.legend(handles, [cfg["label"], "FAC"], fontsize=LEGEND_FONTSIZE, frameon=False, loc="upper left")
    if panel:
        ax.text(0.97, 0.95, panel, transform=ax.transAxes, ha="right", va="top", fontsize=PANEL_FONTSIZE)
    return int(sel.sum())


plt.rcParams["hatch.linewidth"] = 0.9
for cfg in HOLES:                                                  # one figure per hole
    fig, ax = plt.subplots(figsize=FIGSIZE)
    n = draw(ax, cfg)
    print(f"{cfg['hole']}: {n:,} events with E2 in {cfg['gate']} eV")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, cfg["outfile"] + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, cfg["outfile"] + ".png"), dpi=300, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=COMBINED_FIGSIZE)           # (a) L3, (b) L2
for ax, cfg, panel in zip(axes, HOLES, ["(a)", "(b)"]):
    draw(ax, cfg, panel)
fig.tight_layout(w_pad=2.0)
fig.savefig(os.path.join(FIG_DIR, COMBINED_OUTFILE + ".pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, COMBINED_OUTFILE + ".png"), dpi=300, bbox_inches="tight")
plt.show()
