# -*- coding: utf-8 -*-
"""Publication figures: the four EEEE coincidence maps of the Kr3+ -> Kr4+ decays
(Sec. 4.2.4, Figs. 4.11-4.14), E3 (Kr3+ electron, x) against E4 (Kr4+ electron, y).

    map  Kr2+ (E1)       Kr3+ state, E3 gate (FAC)        Fig.
    A    3d-2            3d-1 4p-2        49.9-68.1 eV     4.11
    B    3d-2            3d-1 4s-1 4p-1   33.4-49.2 eV     4.12
    C    3p-1 3d-1       3d-2 4p-1        72.4-104.5 eV    4.13
    D    3p-1 3d-1       3d-2 4s-1        57.1-86.8 eV     4.14

E1 and E2 (2p3/2 photoelectron, 145-165 eV) are gated for all events. The E3 gate is
NOT applied to the map: the x axis extends X_MARGIN beyond the gate on both sides and
the gate itself is shaded in the top projection. The side projection (E4) holds only
the events inside the E3 gate, and its shaded regions are the Kr4+ final states of
that Kr3+ state from the FAC consistent cascade (09_consistent_cascade, L3 hole, lines
>= 3 % of the strongest line of the channel; channels with >= 8 % of the decay).

Electrons are ordered by time of flight (E3 faster than E4), so a Kr4+ electron that
is faster than the Kr3+ electron of its own event appears as E3, not as E4. This is
the case for 3d-1 4s-1 4p-1 -> 4p-4 (48.9-57.2 eV, 5 % in FAC, map B), which is
therefore not shaded in the side projection.

Data: all monomer runs at 1830 eV (CsTe and open-face detector, U_ret = +10 V):
data/processed/monomer_clusters_KE/NNN_EEEE_kinetic_energy.npy

Panel layout and shading follow EE_KE_coinc_map_pub.py; fixed 0.5 eV bins on both axes.
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import MaxNLocator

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
# All runs at hv = 1830 eV with U_ret = +10 V (parameter table / thesis Tables 3.1 and 3.2).
# Not used: 005, 008, 010 (1830 eV but U_ret = -2 V; 005 also without the CsTe MCP).
MONOMERS = ["006", "023", "024", "025",               # CsTe, 290-298 K
            "042", "043", "044", "045", "046"]        # open face, 298 K
CLUSTERS = ["009", "011", "019", "020", "021",        # CsTe, 130 K
            "052", "053", "054", "055", "056", "057"] # open face, 130 K
FILE_GROUP = MONOMERS                 # monomers only (CsTe + open face)
SUBSET = "EEEE"
L3_GATE = (145, 165)           # E2: Kr 2p3/2 photoelectron
G_3d2 = (1420, 1490)           # E1: L3-M4,5M4,5  -> Kr2+ 3d-2        (FAC 1463.6-1470.5)
G_3p13d1 = (1300, 1400)        # E1: L3-M2,3M4,5  -> Kr2+ 3p-1 3d-1   (FAC 1325.4-1349.3)

X_COL, Y_COL = 2, 3            # E3 on x, E4 on y
X_MARGIN = 5.0                 # eV shown beyond the E3 gate on both sides
BIN_X = 0.5                    # eV, E3 bin width (map and top projection)
BIN_Y = 0.5                    # eV, E4 bin width (map and side projection)

# Colours (Okabe-Ito) and hatches for the final states. They are assigned from the
# widest FAC range to the narrowest, so the widest range gets the plain fill and the
# narrower ones are hatched on top of it.
FS_STYLE = [
    dict(color="#0072B2", alpha=0.28),                 # solid, blue
    dict(color="#222222", hatch="..."),                # dark grey, dotted
    dict(color="#009E73", hatch="//////", hatch_lw=0.4),  # green, dense thin diagonal
    dict(color="#D55E00", hatch="\\\\\\", hatch_lw=0.9),   # vermilion, sparse thick back-diagonal
]
GATE_STYLE = dict(color="#999999", alpha=0.35)   # the shading marks the E3 gate

# One dict per map. final: (label, (lo, hi)) from FAC 09; the share of the decay is
# given in the comment. legend_y: legend position in the side projection (default upper right).
MAPS = [
    dict(name="A_3d-14p-2", e1=G_3d2, gate=(49.9, 68.1), y_range=(0, 45),
         initial=r"3d$^{-1}$4p$^{-2}$",
         final=[(r"4s$^{-1}$4p$^{-3}$", (10.3, 23.3)),       # 51 %
                (r"4p$^{-4}$", (31.5, 38.3)),                # 12 %
                (r"4p$^{-5}$4d", (5.8, 11.5)),               # 20 %
                (r"4s$^{-2}$4p$^{-2}$", (0.2, 3.9))]),       # 15 %
    dict(name="B_3d-14s-14p-1", e1=G_3d2, gate=(33.4, 49.2), y_range=(0, 45),
         initial=r"3d$^{-1}$4s$^{-1}$4p$^{-1}$",
         final=[(r"4s$^{-2}$4p$^{-2}$", (10.3, 23.1)),       # 51 %
                (r"4s$^{-1}$4p$^{-3}$", (28.3, 40.9)),       # 13 %
                (r"4s$^{-1}$4p$^{-4}$4d", (0.7, 21.6))]),    # 28 %
    dict(name="C_3d-24p-1", e1=G_3p13d1, gate=(72.4, 104.5), y_range=(0, 65),
         initial=r"3d$^{-2}$4p$^{-1}$",
         final=[(r"3d$^{-1}$4s$^{-1}$4p$^{-2}$", (10.8, 41.4)),   # 36 %
                (r"3d$^{-1}$4p$^{-3}$", (38.0, 60.0)),            # 16 %
                (r"3d$^{-1}$4p$^{-4}$4d", (8.9, 29.8)),           # 39 %
                (r"3d$^{-1}$4s$^{-2}$4p$^{-1}$", (0.2, 20.4))]),  #  9 %
    dict(name="D_3d-24s-1", e1=G_3p13d1, gate=(57.1, 86.8), y_range=(0, 70),
         initial=r"3d$^{-2}$4s$^{-1}$",
         final=[(r"3d$^{-1}$4s$^{-1}$4p$^{-2}$", (35.7, 66.2)),      # 11 %
                (r"3d$^{-1}$4s$^{-2}$4p$^{-1}$", (2.9, 39.1)),       # 21 %
                (r"3d$^{-1}$4s$^{-1}$4p$^{-3}$4d", (2.6, 33.1))]),   # 38 %
]

# ---- figure geometry (as in EE_KE_coinc_map_pub.py) ----
FIGSIZE = (5.9, 6.6)
MAP_WIDTH, MAP_HEIGHT = 3.0, 5.0
PANEL_TOP_HEIGHT, PANEL_SIDE_WIDTH = 2.0, 2.4
WSPACE = HSPACE = 0.05

CMAP = "Blues"
MAP_FACECOLOR = "#ffffff"
NORM = "linear"
VMIN = 0
VMAX_PERCENTILE = 99.5      # colour scale ends at this percentile of the non-empty bins (None = maximum)
RASTERIZED = True
CBAR_WIDTH = 0.15

PROJ_COLOR = "k"
PROJ_LINEWIDTH = 1.2
PROJ_NTICKS = 4
HATCH_LINEWIDTH = 0.5

LEGEND_FONTSIZE = 8.5

XLABEL = "Early electron KE (eV)"
YLABEL = "Late electron KE (eV)"
LABEL_FONTSIZE = 15
TICK_FONTSIZE = 14

SAVE_FIGURES = True
FIG_DPI = 600
OUTFILE = "EEEE_Kr4+_map_{name}_monomers+clusters"   # file name kept as in the thesis (data: monomers only)


def shade_region(ax, edges, counts, spec, orientation="vertical"):
    """Shade [lo, hi] of a 1D projection under its histogram (as in EE_KE_coinc_map_pub.py)."""
    lo, hi = spec["range"]
    hatch = spec.get("hatch")
    alpha = spec.get("alpha", 1.0 if hatch else 0.6)
    style = (dict(facecolor="none", edgecolor=spec["color"], hatch=hatch, linewidth=0) if hatch
             else dict(facecolor=spec["color"], edgecolor="none"))
    e = np.unique(np.concatenate(([lo, hi], edges[(edges > lo) & (edges < hi)])))
    idx = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, len(counts) - 1)
    c = counts[idx]
    fill = ax.fill_betweenx if orientation == "horizontal" else ax.fill_between
    coll = fill(e, 0, c, step="post", alpha=alpha, label=spec.get("label"), zorder=0.5, **style)
    if hatch and "hatch_lw" in spec:
        coll.set_hatch_linewidth(spec["hatch_lw"])
    if spec.get("boundaries", False):
        line = ax.axhline if orientation == "horizontal" else ax.axvline
        for v in (lo, hi):
            line(v, color="black", linestyle="--", linewidth=0.9, zorder=0.6)


def load_dataset(file_id):
    return np.load(Path(DATA_PATH) / f"{str(file_id).zfill(3)}_{SUBSET}_kinetic_energy.npy")


def make_map(cfg, data):
    gate = cfg["gate"]
    x_range = (gate[0] - X_MARGIN, gate[1] + X_MARGIN)
    y_range = cfg["y_range"]

    keep = ((data[:, 0] >= cfg["e1"][0]) & (data[:, 0] <= cfg["e1"][1]) &
            (data[:, 1] >= L3_GATE[0]) & (data[:, 1] <= L3_GATE[1]))
    x, y = data[keep, X_COL], data[keep, Y_COL]
    inside = (x >= x_range[0]) & (x <= x_range[1]) & (y >= y_range[0]) & (y <= y_range[1])
    x, y = x[inside], y[inside]
    in_gate = (x >= gate[0]) & (x <= gate[1])

    wx, wy = BIN_X, BIN_Y
    ex = np.arange(x_range[0], x_range[1] + wx / 2, wx)
    ey = np.arange(y_range[0], y_range[1] + wy / 2, wy)
    cmap2d, _, _ = np.histogram2d(x, y, bins=(ex, ey))
    hist_x = np.histogram(x, ex)[0]
    hist_y = np.histogram(y[in_gate], ey)[0]          # E4 of the events inside the E3 gate
    print(f"{cfg['name']}: {len(x):,} events in the map, {int(in_gate.sum()):,} in the E3 gate "
          f"{gate} eV; bins {wx:g} x {wy:g} eV")

    fig = plt.figure(figsize=FIGSIZE, clear=True)
    gs = gridspec.GridSpec(2, 2, width_ratios=[MAP_WIDTH, PANEL_SIDE_WIDTH],
                           height_ratios=[PANEL_TOP_HEIGHT, MAP_HEIGHT], wspace=WSPACE, hspace=HSPACE)
    ax_map = plt.subplot(gs[2])
    ax_map.set_facecolor(MAP_FACECOLOR)
    ax_x = plt.subplot(gs[0], sharex=ax_map)
    ax_y = plt.subplot(gs[3], sharey=ax_map)
    ax_cb = plt.subplot(gs[1])
    plt.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH

    # top projection: all E3 in the x range, the E3 gate shaded
    ax_x.set_xlim(*x_range)
    shade_region(ax_x, ex, hist_x, dict(range=gate, label=cfg["initial"], **GATE_STYLE))
    ax_x.stairs(hist_x, ex, color=PROJ_COLOR, linewidth=PROJ_LINEWIDTH)
    ax_x.set_ylim(bottom=0)

    # side projection: E4 inside the E3 gate, Kr4+ final states shaded (FAC)
    ax_y.set_ylim(*y_range)
    by_width = sorted(cfg["final"], key=lambda f: f[1][1] - f[1][0], reverse=True)
    for (label, rng), style in zip(by_width, FS_STYLE):
        shade_region(ax_y, ey, hist_y, dict(range=rng, label=label, **style), orientation="horizontal")
    ax_y.stairs(hist_y, ey, color=PROJ_COLOR, linewidth=PROJ_LINEWIDTH, orientation="horizontal")
    ax_y.set_xlim(left=0)

    # map
    X, Y = np.meshgrid(ex, ey)
    vmax = (np.percentile(cmap2d[cmap2d > 0], VMAX_PERCENTILE) if VMAX_PERCENTILE else None)
    pcm = ax_map.pcolormesh(X, Y, cmap2d.T, cmap=CMAP, norm=NORM, vmin=VMIN, vmax=vmax,
                            rasterized=RASTERIZED)

    ax_cb.axis("off")
    cb = plt.colorbar(pcm, cax=ax_cb.inset_axes([0.0, 0.0, CBAR_WIDTH, 1.0]))
    cb.ax.tick_params(labelsize=TICK_FONTSIZE)

    ax_map.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
    ax_map.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    ax_map.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)

    # projections: no numbers on the count axes (as in EE_KE_coinc_map_pub.py)
    ax_x.tick_params(axis="x", labelbottom=False)
    ax_x.tick_params(axis="y", labelleft=False)
    ax_y.tick_params(axis="y", labelleft=False)
    ax_y.tick_params(axis="x", labelbottom=False)
    ax_x.yaxis.set_major_locator(MaxNLocator(nbins=PROJ_NTICKS, prune="lower"))
    ax_y.xaxis.set_major_locator(MaxNLocator(nbins=PROJ_NTICKS, prune="lower"))

    # one legend inside the side projection (its high-energy end holds few counts):
    # the Kr3+ state (E3 gate, top projection) first, then the Kr4+ final states
    prop = {"family": ["Arial", "Helvetica", "DejaVu Sans"], "size": LEGEND_FONTSIZE}
    hx, lx = ax_x.get_legend_handles_labels()
    hy, ly = ax_y.get_legend_handles_labels()
    ax_y.legend(hx + hy, lx + ly, loc=cfg.get("legend_y", "upper right"), frameon=False, prop=prop,
                borderaxespad=0.3, handlelength=1.4, handleheight=0.9, labelspacing=0.25).set_zorder(10)

    if SAVE_FIGURES:
        out = OUTFILE.format(name=cfg["name"])
        fig.savefig(os.path.join(FIG_DIR, out + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, out + ".png"), dpi=FIG_DPI, bbox_inches="tight")
        print(f"  saved {out}.pdf / .png")
    return fig


def main():
    parts = []
    for f in FILE_GROUP:
        d = load_dataset(f)
        ok = np.isfinite(d).all(axis=1) & (d > 0).all(axis=1)
        parts.append(d[ok])
    data = np.concatenate(parts)
    print(f"{'+'.join(FILE_GROUP)} ({SUBSET}): {len(data):,} events")
    for cfg in MAPS:
        make_map(cfg, data)
    plt.show()


if __name__ == "__main__":
    main()
