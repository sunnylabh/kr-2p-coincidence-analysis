# -*- coding: utf-8 -*-
"""Raw TOF-TOF coincidence map (EE, no calibration), made from EE_KE_coinc_map_pub.py: same
layout and colours; data = raw TOF (TDC channel x 0.025 ns) of the two hits, 0-1600 ns.

Layout of the KE-KE map script:

A 2D coincidence histogram of two electron
kinetic energies, with the x and y projections drawn as 1D histograms on the
top and right, and a colourbar in the upper-right cell.

Features:

  * The 1D projections show their count scales (ticks, labels, optional
    log scale and scientific notation).
  * Panel sizes are set by name instead of by raw ratio lists. The top
    projection's HEIGHT and the side projection's WIDTH are free; the other
    dimension of each is locked to the map, because the projections share the
    map's x / y axes and must stay in register with it. Changing MAP_WIDTH or
    MAP_HEIGHT rescales the map and its partner panel together.
  * Which columns are histogrammed is a setting (X_COL / Y_COL) rather than a
    hard-coded index, so the same script makes Auger-vs-photoelectron,
    Auger-vs-Auger or any other pairing.
  * Everything else that was a magic number is exposed in USER SETTINGS:
    colours, fonts, normalisation, colourbar geometry, margins, spacing.
  * Optional PDF + PNG output to figures/.

The panel geometry, in GridSpec terms:

        width_ratios  = [MAP_WIDTH, PANEL_SIDE_WIDTH]
        height_ratios = [PANEL_TOP_HEIGHT, MAP_HEIGHT]

        +-------------------+--------+
        |  x projection     | colour |   <- PANEL_TOP_HEIGHT
        +-------------------+--------+
        |                   |        |
        |  coincidence map  | y proj |   <- MAP_HEIGHT
        |                   |        |
        +-------------------+--------+
              MAP_WIDTH       PANEL_SIDE_WIDTH
"""

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.ticker import MaxNLocator
from pathlib import Path

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
})


# Paths (safe for script + notebook)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "raw")
TDC_NS = 0.025                 # ns per TDC channel
CHUNK = 5_000_000

FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)



# ---- data selection ----
FILE_GROUP =  ["006", "023", "024", "025", "042", "043", "044", "045", "046"]   # 006 series + open-face runs (monomers, 1830 eV)
# ["006", "023", "024", "025", '042', '043', '044', '045', '046']

# ["009", "011", "019", "020", "021", "052", "053", "054", "055", "056", "057"]
SUBSET = "EE"

COLUMN_FILTERS = {}            # no gates

X_COL = 0                      # TOF of the first hit
Y_COL = 1                      # TOF of the second hit

BINS = (800, 800)              # 2 ns bins
BIN_STEP = 2.0                 # ns (only used with BINS = "auto")
RANGE = ((0, 1600), (0, 1600))  # ns, the full acquisition window

# ---- figure geometry ----
FIGSIZE = (5.6, 5.6)              # inches (width, height) of the whole figure

# Panel proportions. The top projection shares the map's x axis and the side
# projection shares its y axis, so those two shared dimensions are NOT free:
# the top panel is always exactly as wide as the map, and the side panel always
# exactly as tall. Only the thickness of each projection can be tuned here.
MAP_WIDTH        = 3.0         # relative width  of the map column
MAP_HEIGHT       = 5.0         # relative height of the map row
PANEL_TOP_HEIGHT = 2.0         # relative HEIGHT of the top (x) projection
PANEL_SIDE_WIDTH = 2.0         # relative WIDTH  of the side (y) projection

WSPACE = 0.05                  # horizontal gap between columns
HSPACE = 0.05                  # vertical gap between rows

LEFTSPACE   = None             # figure margins; None = matplotlib default
BOTTOMSPACE = None
RIGHTSPACE  = None
TOPSPACE    = None

# ---- map appearance ----
CMAP          = "Blues"
MAP_FACECOLOR = "#ffffff"    # colour shown where a bin holds no counts
NORM          = "log"             # "log", "linear" or None (log: the TOF map spans 5 decades)
VMIN          = 1
VMAX          = None
RASTERIZED    = True           # keep the map raster inside a vector PDF

# ---- colourbar ----
CBAR_WIDTH = 0.15              # fraction of the upper-right cell's width
#CBAR_LABEL = "Counts"

# ---- 1D projections ----
PROJ_COLOR      = "k"
PROJ_LINEWIDTH  = 1.2
PROJ_FILL       = False        # fill under the projection steps
PROJ_FILL_ALPHA = 0.25

SHOW_PROJ_SCALES = True        # <- the count scales the original hid
#PROJ_COUNT_LABEL = "Counts"    # axis label on both projections ("" to omit)
PROJ_LOG         = False       # log count axis on both projections
PROJ_SCI         = True        # scientific notation on the count axes
PROJ_NTICKS      = 4           # max ticks on each projection's count axis
PROJ_SIDE_ROT    = 0           # rotation (deg) of the side panel's tick labels
PROJ_TICK_LABELS = False       # False -> no numbers on the projections' count axes

# ---- shading of the 1D projections ----
SHADING = False                   # False -> plain projections (no shading, boundary lines or legend)

# Colour palette: C["blue"][0] darkest ... C["blue"][4] lightest
# C = {
#     "blue":   ["#1b2f4a", "#2f4b6e", "#3f7cc4", "#8fb9e8", "#cfe2f6"],
#     "teal":   ["#0b3d3a", "#16625c", "#2a9d8f", "#7fcdc3", "#c9ece7"],
#     "green":  ["#1f3d1f", "#2e6b34", "#4caf50", "#9bd49e", "#d6eed7"],
#     "olive":  ["#3b3d12", "#6b6e1f", "#a4a83a", "#d0d38a", "#eef0cc"],
#     "yellow": ["#5c4a00", "#9c7d00", "#e0b400", "#f5d96b", "#fbefc0"],
#     "orange": ["#5a2a00", "#a14d00", "#f28e2b", "#f9c08a", "#fde3cc"],
#     "red":    ["#4a0f0f", "#8b1e1e", "#d64545", "#ee9a9a", "#f9d6d6"],
#     "pink":   ["#4d1433", "#8c2a5e", "#d15c9a", "#eaa6cb", "#f7dcea"],
#     "purple": ["#2a1a47", "#4b2e83", "#7b5cc4", "#b9a5e3", "#e3dbf4"],
#     "brown":  ["#2e1d12", "#5c3a21", "#8c5a36", "#c49a78", "#e9d7c8"],
#     "grey":   ["#222222", "#4d4d4d", "#808080", "#b3b3b3", "#e0e0e0"],
# }

# One dict per shaded region. Keys: range (required), color, hatch ("///", "xx", ...;
# None = solid), alpha, mode ("curve" = under the histogram, "span" = full panel),
# boundaries (dashed lines at the limits), label (legend entry).
# FAC ranges (L3 hole, consistent cascade, lines >= 3 % of the strongest line of the channel)
SHADE_X = [                    # top projection: Kr3+ states populated by the CK electron (E3)
    {"range": (72.4, 104.5), "color": "#999999", "alpha": 0.35},
]
TOP_TEXT = None   # text in the upper-left corner of the top panel (None = none)
SHADE_Y = [                    # side projection: Kr4+ states from 3d^-2 4p^-1 decay (E4)
    {"range": (10.8, 41.4), "color": "#0072B2", "alpha": 0.28, "label": r"3d$^{-1}$4s$^{-1}$4p$^{-2}$"},
    {"range": (38.0, 60.0), "color": "#D55E00", "hatch": "xxx", "label": r"3d$^{-1}$4p$^{-3}$"},
    {"range": (8.9, 29.8), "color": "#222222", "hatch": "...", "label": r"3d$^{-1}$4p$^{-4}$4d"},
]
SHADE_LEGEND_TITLE = {"x": r"Kr$^{3+}$", "y": r"Kr$^{4+}$"}

# SHADE_X = [                    # top projection (x axis)
#     {"range": (56, 87), "color": C["orange"][2], "hatch": "xxxx", "boundaries": True, "label": "$3d^{-2}4p^{-1}$"},
#     #{"range": (39, 42), "color": C["orange"][2], "hatch": "///", "boundaries": True, "label": "region B"},
# ]
# SHADE_Y = [                    # side projection (y axis)
#     #{"range": (2.8, 39.1),  "color": C["teal"][3], "boundaries": True, "label": "$3d^{-1}4s^{-1}4p^{-2}$"},
#     {"range": (35.7, 77), "color": C["purple"][3], "hatch": "///", "boundaries": True, "label": "$3d^{-1}4s^{-1}4p^{-2}$"},
#     {"range": (2.8, 39.1), "color": C["grey"][1], "hatch": "...", "boundaries": True, "label": "$3d^{-1}4s^{-2}4p^{-1}$"}
# ]

HATCH_LINEWIDTH   = 1.0        # thickness of hatch lines
SHOW_SHADE_LEGEND = True       # legend for regions that have a "label"

# Legend box: white fill, rounded corners
LEGEND_AX        = "side"             # "top" or "side": which projection holds the legend
LEGEND_LOC_X     = "upper left"       # legend of the top projection (drawn inside the map)
LEGEND_LOC_Y     = "above"            # legend of the side projection; "above" = one row above the top panel
LEGEND_FONTSIZE  = 9.5
LEGEND_EDGECOLOR = "black"           # box outline colour
LEGEND_EDGEWIDTH = 0.5               # box outline thickness
LEGEND_ROUNDING  = 0.8               # corner radius (larger -> rounder)

# ---- text ----
XLABEL = "TOF first electron (ns)"
YLABEL = "TOF second electron (ns)"
LABEL_FONTSIZE = 17
TICK_FONTSIZE  = 14
PROJ_LABEL_FONTSIZE = 13       # label/tick size on the projections
PROJ_TICK_FONTSIZE  = 11

MAP_SCI_NOTATION = False       # sci notation on the MAP's energy axes

# ---- output ----
SAVE_FIGURES = True
OUTFILE      = "TOF_coinc_map_EE_0-1600ns_006series+openface"
FIG_DPI      = 600



def shade_region(ax, edges, counts, spec, orientation="vertical"):
    """Shade [lo, hi] of a 1D projection, under its histogram or as a full band.

    orientation="vertical"   -> top projection (energy on x, counts on y)
    orientation="horizontal" -> side projection (energy on y, counts on x)
    """
    lo, hi = spec["range"]
    color = spec.get("color", "tab:blue")
    hatch = spec.get("hatch")
    mode = spec.get("mode", "curve")  
    alpha = spec.get("alpha", 1.0 if hatch else 0.6)
    label = spec.get("label")
    horizontal = (orientation == "horizontal")

    if hatch:
        style = dict(facecolor="none", edgecolor=color, hatch=hatch, linewidth=0)
    else:
        style = dict(facecolor=color, edgecolor="none")

    if mode == "span":
        span = ax.axhspan if horizontal else ax.axvspan
        span(lo, hi, alpha=alpha, label=label, zorder=0.5, **style)
    else:
        # Exact step outline between lo and hi: region limits + all bin edges inside
        e = np.unique(np.concatenate(([lo, hi], edges[(edges > lo) & (edges < hi)])))
        idx = np.clip(np.searchsorted(edges, e, side="right") - 1, 0, len(counts) - 1)
        c = counts[idx]
        if horizontal:
            ax.fill_betweenx(e, 0, c, step="post", alpha=alpha, label=label,
                             zorder=0.5, **style)
        else:
            ax.fill_between(e, 0, c, step="post", alpha=alpha, label=label,
                            zorder=0.5, **style)

    if spec.get("boundaries", False):
        line = ax.axhline if horizontal else ax.axvline
        for v in (lo, hi):
            line(v, color="black", linestyle="--", linewidth=0.9, zorder=0.6)


def plot_coinc_map(coincmap, xedges, yedges, proj=None):
    """Coincidence map with scaled 1D projections. Returns (fig, axes)."""

    fig = plt.figure(figsize=FIGSIZE, clear=True)

    gs = gridspec.GridSpec(
        2, 2,
        width_ratios=[MAP_WIDTH, PANEL_SIDE_WIDTH],
        height_ratios=[PANEL_TOP_HEIGHT, MAP_HEIGHT],
        wspace=WSPACE, hspace=HSPACE,
        left=LEFTSPACE, bottom=BOTTOMSPACE,
        right=RIGHTSPACE, top=TOPSPACE,
    )

    ax_map = plt.subplot(gs[2])
    ax_map.set_facecolor(MAP_FACECOLOR)
    ax_x = plt.subplot(gs[0], sharex=ax_map)   # width locked to the map
    ax_y = plt.subplot(gs[3], sharey=ax_map)   # height locked to the map
    ax_cb = plt.subplot(gs[1])

    # ---- 1D projections ----
    # projections: own (finer) binning if given, else sums of the map
    if proj is not None:
        hist_x, pxedges, hist_y, pyedges = proj
    else:
        hist_x, pxedges = np.sum(coincmap, axis=1), xedges
        hist_y, pyedges = np.sum(coincmap, axis=0), yedges
    ax_x.set_xlim(xedges[0], xedges[-1])
    if SHADING:
        plt.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
        for spec in SHADE_X:
            shade_region(ax_x, pxedges, hist_x, spec, orientation="vertical")
    if TOP_TEXT:
        ax_x.text(0.02, 0.92, TOP_TEXT, transform=ax_x.transAxes, ha="left", va="top",
                  fontsize=LEGEND_FONTSIZE + 0.5)
    ax_x.stairs(hist_x, pxedges, color=PROJ_COLOR, linewidth=PROJ_LINEWIDTH,
                fill=PROJ_FILL, alpha=PROJ_FILL_ALPHA if PROJ_FILL else 1.0)

    ax_y.set_ylim(yedges[0], yedges[-1])
    if SHADING:
        for spec in SHADE_Y:
            shade_region(ax_y, pyedges, hist_y, spec, orientation="horizontal")
    ax_y.stairs(hist_y, pyedges, color=PROJ_COLOR, linewidth=PROJ_LINEWIDTH,
                orientation="horizontal",
                fill=PROJ_FILL, alpha=PROJ_FILL_ALPHA if PROJ_FILL else 1.0)

    if PROJ_LOG:
        ax_x.set_yscale("log")
        ax_y.set_xscale("log")
    else:
        ax_x.set_ylim(bottom=0)
        ax_y.set_xlim(left=0)

    # ---- map ----
    X, Y = np.meshgrid(xedges, yedges)
    pcm = ax_map.pcolormesh(
        X, Y, coincmap.T,
        cmap=CMAP, norm=NORM, vmin=VMIN, vmax=VMAX,
        rasterized=RASTERIZED,
    )

    # ---- colourbar ----
    ax_cb.axis("off")
    ax_cb_inset = ax_cb.inset_axes([0.0, 0.0, CBAR_WIDTH, 1.0])
    cb = plt.colorbar(pcm, cax=ax_cb_inset)
    cb.ax.tick_params(labelsize=TICK_FONTSIZE)
    

    # ---- map axes ----
    ax_map.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
    ax_map.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    ax_map.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE)

    if MAP_SCI_NOTATION:
        ax_map.ticklabel_format(style="sci", scilimits=(0, 0), axis="both")
        ax_map.xaxis.get_offset_text().set_fontsize(TICK_FONTSIZE)
        ax_map.yaxis.get_offset_text().set_fontsize(TICK_FONTSIZE)

    # ---- projection scales ----
    # The shared energy axes stay unlabelled (the map already carries them);
    # only the COUNT axis of each projection gets ticks and a label.
    if SHOW_PROJ_SCALES:
        ax_x.tick_params(axis="x", labelbottom=False)
        ax_x.tick_params(axis="y", labelleft=True, labelsize=PROJ_TICK_FONTSIZE)

        ax_y.tick_params(axis="y", labelleft=False)
        ax_y.tick_params(axis="x", labelbottom=True, labelsize=PROJ_TICK_FONTSIZE,
                         labelrotation=PROJ_SIDE_ROT)

        if not PROJ_LOG:
            ax_x.yaxis.set_major_locator(MaxNLocator(nbins=PROJ_NTICKS, prune="lower"))
            ax_y.xaxis.set_major_locator(MaxNLocator(nbins=PROJ_NTICKS, prune="lower"))

            if PROJ_SCI:
                ax_x.ticklabel_format(style="sci", scilimits=(0, 0), axis="y")
                ax_y.ticklabel_format(style="sci", scilimits=(0, 0), axis="x")
                ax_x.yaxis.get_offset_text().set_fontsize(PROJ_TICK_FONTSIZE)
                ax_y.xaxis.get_offset_text().set_fontsize(PROJ_TICK_FONTSIZE)

    if not PROJ_TICK_LABELS:
        ax_x.tick_params(axis="y", labelleft=False)
        ax_y.tick_params(axis="x", labelbottom=False)
        ax_x.yaxis.get_offset_text().set_visible(False)
        ax_y.xaxis.get_offset_text().set_visible(False)

    # ---- shading legends: one per projection, titled with the charge state ----
    if SHADING and SHOW_SHADE_LEGEND:
        # the top panel is too low for a legend, so its entries go into the empty
        # (kinematically forbidden) upper-left corner of the map
        for a, key, loc, host in ((ax_x, "x", LEGEND_LOC_X, ax_map), (ax_y, "y", LEGEND_LOC_Y, ax_y)):
            h, l = a.get_legend_handles_labels()
            if not h:
                continue
            extra = {}
            if loc == "above":
                host, loc = ax_x, "lower left"
                extra = dict(bbox_to_anchor=(0.0, 1.03), ncol=len(h), columnspacing=1.2)
                l = [l[0]] + l[1:]
            leg = host.legend(h, l, loc=loc, frameon=False, **extra,
                           title=SHADE_LEGEND_TITLE.get(key),
                           title_fontsize=LEGEND_FONTSIZE + 0.5,
                           prop={"family": ["Arial", "Helvetica", "DejaVu Sans"], "size": LEGEND_FONTSIZE},
                           borderaxespad=0.3, handlelength=1.6, handleheight=0.9,
                           labelspacing=0.3)
            leg._legend_box.align = "left"
            leg.set_zorder(10)

    #     if PROJ_COUNT_LABEL:
    #         ax_x.set_ylabel(PROJ_COUNT_LABEL, fontsize=PROJ_LABEL_FONTSIZE)
    #         ax_y.set_xlabel(PROJ_COUNT_LABEL, fontsize=PROJ_LABEL_FONTSIZE)
    # else:
    #     ax_x.tick_params(axis="both", labelleft=False, labelbottom=False)
    #     ax_y.tick_params(axis="both", labelleft=False, labelbottom=False)

    # No suptitle: this figure carries no main heading.

    return fig, (ax_map, ax_x, ax_y, ax_cb_inset)


def main():
    import h5py
    (x0, x1), (y0, y1) = RANGE
    xedges = np.linspace(x0, x1, BINS[0] + 1)
    yedges = np.linspace(y0, y1, BINS[1] + 1)
    coincidence_map = np.zeros((BINS[0], BINS[1]))
    for file in FILE_GROUP:
        with h5py.File(Path(DATA_PATH) / f"{str(file).zfill(3)}_ev.h5", "r") as f:
            d = f[f"0/0.0/{SUBSET}"]
            for i in range(0, len(d), CHUNK):
                t = d[i:i + CHUNK] * TDC_NS
                coincidence_map += np.histogram2d(t[:, X_COL], t[:, Y_COL], bins=(xedges, yedges))[0]
    print(f"{'+'.join(FILE_GROUP)} ({SUBSET}): {int(coincidence_map.sum()):,} pairs inside the range")

    fig, _ = plot_coinc_map(coincidence_map, xedges, yedges)

    if SAVE_FIGURES:
        fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".png"), dpi=FIG_DPI,
                    bbox_inches="tight")
        print(f"  saved {OUTFILE}.pdf / .png")

    plt.show()


if __name__ == "__main__":
    main()