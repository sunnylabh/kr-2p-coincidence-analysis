# -*- coding: utf-8 -*-
"""Publication figure: Kr 2p photoelectron spectrum at hv = 1830 eV (EE events), in
coincidence with the primary L2,3-MM Auger electron.

    E1 (column 0) gated on the L2,3-MM Auger electrons: 1150-1600 eV
    E2 (column 1) projected: the 2p photoelectron (2p3/2 ~153 eV, 2p1/2 ~101 eV)

Binning: E2 is recorded on a discrete grid (TOF digitisation, steps of ~0.04 eV at 80 eV to
~0.1 eV at 170 eV). The bins follow this grid: edges lie halfway between recorded values and
each bin holds STEPS_PER_BIN steps (0.3 eV at 85 eV to 0.8 eV at 170 eV). The spectrum is
shown as counts per eV, without background subtraction or smoothing. The 2p3/2 and 2p1/2
gates used for the LMM spectra are marked by dashed lines and a bar over each line.

Data: all monomer runs at 1830 eV, EE: data/processed/monomer_clusters_KE/NNN_EE_kinetic_energy.npy
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator

# Paths (safe for script + notebook)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "monomer_clusters_KE")
FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)
OUTFILE = "EE_2p_photoelectron_1830"

# ---- data selection ----
RUNS = ["006", "023", "024", "025", "042", "043", "044", "045", "046"]   # monomers, 1830 eV
SUBSET = "EE"
E1_GATE = (1150, 1600)         # eV, primary L2,3-MM Auger electrons
RANGE = (85, 170)              # eV
STEPS_PER_BIN = 8              # E2 grid steps per bin

# Photoelectron gates used for the LMM spectra (EE_LMM_FAC_overlay_pub.py): (lo, hi, label).
# Each is shown by dashed lines at its edges and a bar over the gate with the line label.
GATES = [(95, 110, r"2p$_{1/2}$$^{-1}$", "#D55E00"), (145, 165, r"2p$_{3/2}$$^{-1}$", "#0072B2")]

# ---- plot style (as in the other *_pub.py scripts) ----
FIGSIZE = (7, 5)
LABEL_FONTSIZE = 19
TICK_FONTSIZE = 17
LEGEND_FONTSIZE = 17
PEAK_FONTSIZE = 17
EXP_COLOR = "black"            # outline histogram
EXP_LINEWIDTH = 1.5
GATE_COLOR = "#0072B2"
GATE_LINEWIDTH = 1.3

XLABEL = "Electron kinetic energy (eV)"
YLABEL = "Counts"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 1.4,
    "mathtext.default": "regular",
})


def grid_edges(e):
    """Bin edges halfway between the recorded values of the discrete E2 grid, STEPS_PER_BIN
    steps per bin, so every bin holds the same number of steps."""
    u = np.unique(e[(e >= RANGE[0] - 2) & (e <= RANGE[1] + 2)])
    edges = (0.5 * (u[1:] + u[:-1]))[::STEPS_PER_BIN]
    return edges[(edges >= RANGE[0]) & (edges <= RANGE[1])]


data = np.concatenate([np.asarray(np.load(Path(DATA_PATH) / f"{r}_{SUBSET}_kinetic_energy.npy", mmap_mode="r")[:, :2])
                       for r in RUNS])
data = data[np.isfinite(data).all(axis=1)]
e2 = np.round(data[(data[:, 0] >= E1_GATE[0]) & (data[:, 0] <= E1_GATE[1]), 1], 3)
edges = grid_edges(e2)
widths = np.diff(edges)
xc = 0.5 * (edges[:-1] + edges[1:])
y = np.histogram(e2, bins=edges)[0] / widths                        # counts per eV
print(f"{len(e2):,} events with E1 in {E1_GATE} eV; {len(widths)} bins, "
      f"{widths.min():.2f}-{widths.max():.2f} eV wide")

fig, ax = plt.subplots(figsize=FIGSIZE)
ax.stairs(y, edges, color=EXP_COLOR, linewidth=EXP_LINEWIDTH, zorder=2)
for lo, hi, text, col in GATES:
    bar = y[(xc >= lo) & (xc <= hi)].max() + 0.08 * y.max()
    for x in (lo, hi):                                             # gate edges
        ax.plot([x, x], [0, bar], color=col, linestyle="--", linewidth=GATE_LINEWIDTH, zorder=1)
    ax.plot([lo, hi], [bar, bar], color=col, linewidth=GATE_LINEWIDTH + 0.5, zorder=3)

ax.set_xlim(*RANGE)
ax.set_ylim(0, 1.35 * y.max())
ax.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
ax.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
ax.xaxis.set_major_locator(MultipleLocator(20))
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE, length=7,
               width=1.4, direction="in", top=True, right=True)
ax.tick_params(axis="both", which="minor", length=4, width=1.1,
               direction="in", top=True, right=True)
ax.tick_params(axis="x", which="major", pad=8)
ax.tick_params(axis="y", which="both", labelleft=False)
ax.legend([plt.Line2D([], [], color=EXP_COLOR, linewidth=EXP_LINEWIDTH)]
          + [plt.Line2D([], [], color=g[3], linestyle="--", linewidth=GATE_LINEWIDTH) for g in GATES[::-1]],
          ["E2 spectrum"] + [g[2] for g in GATES[::-1]], fontsize=LEGEND_FONTSIZE, frameon=False, loc="upper left",
          title=r"$\mathit{h\nu}$ = 1830 eV", title_fontsize=LEGEND_FONTSIZE)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".png"), dpi=300, bbox_inches="tight")
plt.show()
