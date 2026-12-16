# -*- coding: utf-8 -*-
"""KE-KE coincidence map with projections.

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

DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "monomer_clusters_KE")

FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)



# ---- data selection ----
FILE_GROUP =  ["006", "023", "024", "025", "042", "043", "044", "045", "046"]   # 006 series + open-face runs (monomers, 1830 eV)
# ["006", "023", "024", "025", '042', '043', '044', '045', '046']

# ["009", "011", "019", "020", "021", "052", "053", "054", "055", "056", "057"]
SUBSET = "EEEE"

COLUMN_FILTERS = {
    # column: (vmin, vmax); either bound may be None
    0: (1300, 1400),           # E1: L3-M2,3M4,5 Auger -> Kr2+ 3p^-1 3d^-1
    1: (145, 165),             # E2: Kr 2p3/2 photoelectron
    2: (72, 105),              # E3: CK electron -> Kr3+ 3d^-2 4p^-1
  
    }

X_COL = 2                      # E3: CK electron, populates the Kr3+ states
Y_COL = 3                      # E4: Auger electron of Kr3+ -> Kr4+

BINS = "auto"                  # (nx, ny), or "auto" = bin width from the number of counts,
                               # Freedman-Diaconis 2 IQR / n^(1/3) per axis, rounded to BIN_STEP;
                               # used for both the map and the projections
BIN_STEP = 0.5                 # eV
RANGE = ((72, 105), (0, 60))    # = the E3 gate; E4 up to the end of the Kr4+ lines
    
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
NORM          = "linear"          # "log", "linear" or None
VMIN          = 0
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
SHADING = True                    # False -> plain projections (no shading, boundary lines or legend)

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
XLABEL = "E$_3$ kinetic energy (eV)"
YLABEL = "E$_4$ kinetic energy (eV)"
LABEL_FONTSIZE = 17
TICK_FONTSIZE  = 14
PROJ_LABEL_FONTSIZE = 13       # label/tick size on the projections
PROJ_TICK_FONTSIZE  = 11

MAP_SCI_NOTATION = False       # sci notation on the MAP's energy axes

# ---- output ----
SAVE_FIGURES = True
OUTFILE      = "EEEE_E1-1300-1400_E2-145-165_E3-72-105_E3vsE4_3d-24p-1_Kr4+_006series+openface"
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


def load_dataset(file_id, path, subset):
    file_id = str(file_id).zfill(3)
    filepath = Path(path) / f"{file_id}_{subset}_kinetic_energy.npy"
    return np.load(filepath)


def apply_ke_validity_mask(dataset):
    mask = np.isfinite(dataset[:, 0]) & np.isfinite(dataset[:, 1])
    mask &= (dataset[:, 0] > 0) & (dataset[:, 1] > 0)

    dataset = dataset[mask]

    mask_window = (
        (dataset[:, 0] >= 0) & (dataset[:, 0] <= 5000) &
        (dataset[:, 1] >= 0) & (dataset[:, 1] <= 5000)
    )

    return dataset[mask_window]


def apply_column_filter(dataset, column_filters=None):
    if not column_filters:
        return dataset

    mask = np.ones(len(dataset), dtype=bool)

    for col, (vmin, vmax) in column_filters.items():
        col_data = dataset[:, col]
        mask &= np.isfinite(col_data)

        if vmin is not None:
            mask &= (col_data >= vmin)

        if vmax is not None:
            mask &= (col_data <= vmax)

    return dataset[mask]




def main():

    combined_data = []

    for file in FILE_GROUP:
        dataset = load_dataset(file, DATA_PATH, SUBSET)
        dataset = apply_ke_validity_mask(dataset)
        dataset = apply_column_filter(dataset, COLUMN_FILTERS)
        combined_data.append(dataset)

    if len(combined_data) == 0:
        return

    dataset = np.concatenate(combined_data)
    print(f"{'+'.join(FILE_GROUP)} ({SUBSET}) events after filtering: {len(dataset):,}")

    x, y = dataset[:, X_COL], dataset[:, Y_COL]
    inside = (x >= RANGE[0][0]) & (x <= RANGE[0][1]) & (y >= RANGE[1][0]) & (y <= RANGE[1][1])
    x, y = x[inside], y[inside]
    proj = None
    if BINS == "auto":
        def width(v, power):
            q75, q25 = np.percentile(v, [75, 25])
            return max(BIN_STEP, round(2 * (q75 - q25) / len(v) ** power / BIN_STEP) * BIN_STEP)

        def edges(r, w):
            return np.arange(r[0], r[1] + w / 2, w)

        px, py = width(x, 1 / 3), width(y, 1 / 3)
        wx, wy = px, py
        bins = (edges(RANGE[0], wx), edges(RANGE[1], wy))
        ex, ey = edges(RANGE[0], px), edges(RANGE[1], py)
        proj = (np.histogram(x, ex)[0], ex, np.histogram(y, ey)[0], ey)
        print(f"  bin widths: map {wx:g} x {wy:g} eV, projections {px:g} / {py:g} eV")
    else:
        bins = BINS

    coincidence_map, xedges, yedges = np.histogram2d(x, y, bins=bins)

    print(f"  map: {coincidence_map.shape[0]}x{coincidence_map.shape[1]} bins, "
          f"{int(coincidence_map.sum()):,} counts inside the range")

    fig, _ = plot_coinc_map(coincidence_map, xedges, yedges, proj)

    if SAVE_FIGURES:
        fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".png"), dpi=FIG_DPI,
                    bbox_inches="tight")
        print(f"  saved {OUTFILE}.pdf / .png")

    plt.show()


if __name__ == "__main__":
    main()