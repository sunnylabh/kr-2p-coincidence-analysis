# -*- coding: utf-8 -*-
"""Publication figures: EEE coincidence maps after Kr 3d photoionization at 1830 eV,
E2 (x) against E3 (y), one map for the monomer runs and one for the cluster runs.

    E1  1720-1750 eV   Kr 3d photoelectron (1830 - 94 eV)
    E2  0-60 eV        x axis
    E3  0-20 eV        y axis

Runs at hv = 1830 eV with U_ret = +10 V (parameter table / thesis Tables 3.1 and 3.2):
    monomers  006, 023, 024, 025 (CsTe), 042-046 (open face)
    clusters  009, 011, 019, 020, 021 (CsTe), 052-057 (open face)
Not used: 005, 008, 010 (1830 eV but U_ret = -2 V).

Data: data/processed/monomer_clusters_KE/NNN_EEE_kinetic_energy.npy
Panel layout as in EEEE_Kr4+_coinc_maps_pub.py, without shading or legends; square-root
colour scale. Dashed boxes mark the cluster-specific features (MARK_BOXES).
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import PowerNorm, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, MultipleLocator

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
})

# Paths (safe for script + notebook)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "monomer_clusters_KE")
FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---- data selection ----
GROUPS = {
    "monomers": ["006", "023", "024", "025",               # CsTe, 290-298 K
                 "042", "043", "044", "045", "046"],       # open face, 298 K
    "clusters": ["009", "011", "019", "020", "021",        # CsTe, 130 K
                 "052", "053", "054", "055", "056", "057"],  # open face, 130 K
}
# More statistics: runs at hv = 1660 eV (below the 2p threshold, U_ret = +10 V), where the same
# 3d Auger and ICD features appear; E1 is gated on the 3d photoelectron at that energy.
ADD_1660 = True
GROUPS_1660 = {"monomers": ["026", "049"],                 # CsTe / open face, 298 K
               "clusters": ["014", "058"]}                 # CsTe / open face, 130 K
E1_GATE_1660 = (1550, 1580)    # Kr 3d photoelectron at 1660 eV (1660 - 94 eV)
SUBSET = "EEE"
E1_GATE = (1720, 1750)         # Kr 3d photoelectron at 1830 eV

X_COL, Y_COL = 1, 2            # E2 on x, E3 on y
X_RANGE = (0, 60)
Y_RANGE = (0, 20)
BIN_X = 0.75                   # eV (0.5 eV is too noisy for these counts, 1 eV too coarse)
BIN_Y = 0.75                   # eV

# ---- figure geometry (as in EEEE_Kr4+_coinc_maps_pub.py) ----
FIGSIZE = (5.6, 4.6)
MAP_WIDTH, MAP_HEIGHT = 3.0, 3.2
PANEL_TOP_HEIGHT, PANEL_SIDE_WIDTH = 1.6, 1.3
WSPACE = HSPACE = 0.05

CMAP = "Blues"
MAP_FACECOLOR = "#ffffff"
NORM = "sqrt"                  # "sqrt" (square-root colour scale, shows the weak features), "linear" or "log"
VMIN = 0
VMAX_PERCENTILE = 97           # colour scale ends at this percentile of the non-empty bins (None = maximum);
                               # below the maximum so the strong low-energy Auger region does not hide the weak ICD features
RASTERIZED = True
CBAR_WIDTH = 0.15

PROJ_COLOR = "k"
PROJ_LINEWIDTH = 1.2
PROJ_FILL_COLOR = "#999999"    # fill under the projections (None = outline only)
PROJ_FILL_ALPHA = 0.35
PROJ_NTICKS = 4

XLABEL = "Early electron KE (eV)"
YLABEL = "Late electron KE (eV)"
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 14

# Cluster-specific features: slow late electrons (E3 <= 5 eV) in coincidence with early
# electrons at 33-37 eV and 40.5-46 eV, absent in the monomer map. Marked by dashed boxes
# (E2 range, E3 range) on both maps.
MARK_BOXES = [((33.0, 37.0), (0.0, 5.0)),
              ((40.5, 46.0), (0.0, 5.0))]
MARK_COLOR = "#D55E00"

SAVE_FIGURES = True
FIG_DPI = 600
OUTFILE = "EEE_E1-1720-1750_3d_E2vsE3_{group}_1830eV"


def load_dataset(file_id):
    return np.load(Path(DATA_PATH) / f"{str(file_id).zfill(3)}_{SUBSET}_kinetic_energy.npy")


def make_map(group, files):
    parts = []
    runs = [(f, E1_GATE) for f in files]
    if ADD_1660:
        runs += [(f, E1_GATE_1660) for f in GROUPS_1660[group]]
    for f, gate in runs:
        d = load_dataset(f)
        ok = np.isfinite(d).all(axis=1) & (d > 0).all(axis=1)       # E3 <= 0 are false hits
        d = d[ok]
        parts.append(d[(d[:, 0] >= gate[0]) & (d[:, 0] <= gate[1])])
    files = [f for f, _ in runs]
    data = np.concatenate(parts)
    x, y = data[:, X_COL], data[:, Y_COL]
    inside = (x >= X_RANGE[0]) & (x <= X_RANGE[1]) & (y >= Y_RANGE[0]) & (y <= Y_RANGE[1])
    x, y = x[inside], y[inside]

    ex = np.arange(X_RANGE[0], X_RANGE[1] + BIN_X / 2, BIN_X)
    ey = np.arange(Y_RANGE[0], Y_RANGE[1] + BIN_Y / 2, BIN_Y)
    cmap2d, _, _ = np.histogram2d(x, y, bins=(ex, ey))
    hist_x, hist_y = np.histogram(x, ex)[0], np.histogram(y, ey)[0]
    print(f"{group} ({'+'.join(files)}): {len(data):,} events with E1 on the 3d photoelectron, "
          f"{len(x):,} in the map")

    fig = plt.figure(figsize=FIGSIZE, clear=True)
    gs = gridspec.GridSpec(2, 2, width_ratios=[MAP_WIDTH, PANEL_SIDE_WIDTH],
                           height_ratios=[PANEL_TOP_HEIGHT, MAP_HEIGHT], wspace=WSPACE, hspace=HSPACE)
    ax_map = plt.subplot(gs[2])
    ax_map.set_facecolor(MAP_FACECOLOR)
    ax_x = plt.subplot(gs[0], sharex=ax_map)
    ax_y = plt.subplot(gs[3], sharey=ax_map)
    ax_cb = plt.subplot(gs[1])

    ax_x.set_xlim(*X_RANGE)
    ax_y.set_ylim(*Y_RANGE)
    if PROJ_FILL_COLOR:
        ax_x.stairs(hist_x, ex, fill=True, color=PROJ_FILL_COLOR, alpha=PROJ_FILL_ALPHA, linewidth=0)
        ax_y.stairs(hist_y, ey, fill=True, color=PROJ_FILL_COLOR, alpha=PROJ_FILL_ALPHA, linewidth=0,
                    orientation="horizontal")
    ax_x.stairs(hist_x, ex, color=PROJ_COLOR, linewidth=PROJ_LINEWIDTH)
    ax_y.stairs(hist_y, ey, color=PROJ_COLOR, linewidth=PROJ_LINEWIDTH, orientation="horizontal")
    ax_x.set_ylim(bottom=0)
    ax_y.set_xlim(left=0)

    X, Y = np.meshgrid(ex, ey)
    vmax = (np.percentile(cmap2d[cmap2d > 0], VMAX_PERCENTILE) if VMAX_PERCENTILE else None)
    if NORM == "sqrt":
        norm = PowerNorm(0.5, vmin=VMIN, vmax=vmax)
    elif NORM == "log":
        norm = LogNorm(vmin=1, vmax=vmax)
    else:
        norm = plt.Normalize(vmin=VMIN, vmax=vmax)
    pcm = ax_map.pcolormesh(X, Y, cmap2d.T, cmap=CMAP, norm=norm, rasterized=RASTERIZED)
    for (x0, x1), (y0, y1) in MARK_BOXES:
        ax_map.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=MARK_COLOR,
                                   linestyle="--", linewidth=1.3, zorder=5))

    ax_cb.axis("off")
    cb = plt.colorbar(pcm, cax=ax_cb.inset_axes([0.0, 0.0, CBAR_WIDTH, 1.0]))
    cb.ax.tick_params(labelsize=TICK_FONTSIZE)

    ax_map.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
    ax_map.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    ax_map.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)
    ax_map.xaxis.set_major_locator(MultipleLocator(10))
    ax_map.yaxis.set_major_locator(MultipleLocator(5))      # whole numbers on the E3 axis

    # projections: no numbers on the count axes
    ax_x.tick_params(axis="x", labelbottom=False)
    ax_x.tick_params(axis="y", labelleft=False)
    ax_y.tick_params(axis="y", labelleft=False)
    ax_y.tick_params(axis="x", labelbottom=False)
    ax_x.yaxis.set_major_locator(MaxNLocator(nbins=PROJ_NTICKS, prune="lower"))
    ax_y.xaxis.set_major_locator(MaxNLocator(nbins=PROJ_NTICKS, prune="lower"))

    if SAVE_FIGURES:
        out = OUTFILE.format(group=group)
        fig.savefig(os.path.join(FIG_DIR, out + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, out + ".png"), dpi=FIG_DPI, bbox_inches="tight")
        print(f"  saved {out}.pdf / .png")
    return fig


def main():
    for group, files in GROUPS.items():
        make_map(group, files)
    plt.show()


if __name__ == "__main__":
    main()
