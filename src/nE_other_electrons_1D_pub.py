# -*- coding: utf-8 -*-
"""Publication figure: 1D projection of one electron from n-electron events (n >= 5).

Events with five or more electrons are not in monomer_clusters_KE; they come
from the "other" records of the raw files and are stored per label in
Data/processed/Other_data_KE as NNN_<n>E<m>P_kinetic_energy.npy
(n electrons, m coincident photons). Each row holds the n electron kinetic
energies first, then the m photon columns. The electron columns follow the
same convention as the EE/EEE/EEEE files: ordered by time of flight, so
E1 = column 0 is the fastest electron.

Set N_ELECTRONS, gate any of the electron columns with MASK (e.g. E1-E4 for
5E) and project PROJ_COL (default: the last, slowest electron). PHOTONS picks
which photon multiplicities are summed: "all", or a list such as [0] to keep
only events without a coincident photon. Photon columns are dropped before
gating.

Styling follows EEE_MMN_auger_1D_pub.py.
"""

import os
import re
import glob

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

# Paths (safe for script + notebook)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

path = os.path.join(SCRIPT_DIR, "..", "data", "processed", "Other_data_KE") + os.sep

FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def get_spec(filename, n_electrons, photons, path_to_file):
    """Electron columns of all NNN_<n>E<m>P files of one run, m selected by PHOTONS."""
    filename = str(filename).zfill(3)
    parts = []
    for f in sorted(glob.glob(f"{path_to_file}{filename}_{n_electrons}E*P_kinetic_energy.npy")):
        m = int(re.search(rf"_{n_electrons}E(\d+)P_", os.path.basename(f)).group(1))
        if photons != "all" and m not in photons:
            continue
        data = np.load(f, mmap_mode="r")
        parts.append(np.asarray(data[:, :n_electrons]))
    if not parts:
        return np.empty((0, n_electrons))
    return np.concatenate(parts)


def apply_multi_mask(dataset, mask_conditions):
    if not mask_conditions:
        return dataset

    final_mask = np.ones(len(dataset), dtype=bool)

    for column, windows in mask_conditions.items():
        column_mask = np.zeros(len(dataset), dtype=bool)

        for vmin, vmax in windows:
            column_mask |= (
                (dataset[:, column] >= vmin) &
                (dataset[:, column] <= vmax)
            )

        final_mask &= column_mask

    return dataset[final_mask]




# One spectrum per file group; all use the same N_ELECTRONS / MASK / PROJ_COL / RANGE.
FILE_GROUPS = [ ["006", "023", "024", "025", '042', '043', '044', '045', '046'],
             #  ["009", "011", "019", "020", "021", "052", "053", "054", "055", "056", "057"]
    #["026"], ["014"]
]

# Manual labels (same length as FILE_GROUPS)
LABELS = [
    "Monomer",
    "Cluster",
]

N_ELECTRONS = 6             # 5 -> 5E, 6 -> 6E, ... (files exist up to ~15E)
PHOTONS = "all"             # "all", or a list of photon counts, e.g. [0] or [0, 1]

# Gate on any electron column (0 = E1 ... N_ELECTRONS-1); project PROJ_COL.
# Chain 3p^-2 -> 3p^-1 3d^-1 4p^-1 -> 3d^-2 4p^-2 -> Kr5+ -> Kr6+ (FAC / single-config GRASP, no offsets)
MASK = {
    0: [(1190, 1250)],      # E1: L3-M2,3M2,3 -> Kr2+ 3p^-2
    1: [(145, 165)],        # E2: Kr 2p3/2 photoline
    2: [(63, 102)],         # E3: faster CK electron, mostly 3p^-2 -> 3p^-1 3d^-1 4p^-1 (FAC 63.0-101.9)
    3: [(60, 91)],          # E4: slower CK electron, mostly -> 3d^-2 4p^-2 (FAC 49.4-91.5, centroid 72.6;
                            #     60 cuts most of the -> 3d^-2 4s^-1 4p^-1 branch, centroid 57.5)
    4: [(0, 35)],           # E5: faster of the two slow electrons (Kr4+ -> Kr5+ 2-30 eV); also removes
                            #     the detector double hits at ~E4/1.23 (48-64 eV)
    }

PROJ_COL = N_ELECTRONS - 1  # last (slowest) electron, e.g. E6 for 6E
RANGE = (0, 36)
BINS = 18                   # one per group (a single number applies to all); 1-2 eV suits
                            # the 5E/6E spectra (2 eV below ~2,500 gated events), 0.5 eV is too noisy

GAUSS_SIGMA = 0             # 0 = true histogram; >0 smooths the bin contents
NORMALIZE = False

COLORS = ["black", "orange"]
LINESTYLES = ["-", "-"]     # one per group: "-" solid, "--" dashed, ":" dotted, "-." dash-dot
LINEWIDTH = 2               # a number, or a list with one per group
SHOW_LINES = [True, False]  # one per group; False -> no outline, only its shading
                            # (give that group's shading a "label" to keep it in the legend)

# Scaling of each group, one entry per group:
#   None   -> raw counts
#   "area" -> same area (counts x bin width) as the FIRST group
#   number -> multiplied by that factor
SCALES = [None, "area"]

XLABEL = "Electron kinetic energy (eV)"
YLABEL = "Counts (arb.)"

LABEL_FONTSIZE = 16
TICK_FONTSIZE = 15.5

SHOW_LEGEND = True          # legend is drawn when there is more than one group

# Legend box: white fill, rounded corners
LEGEND_BOX = False                  # False -> no background box/frame around the legend
LEGEND_LOC = "upper right"          # e.g. "upper left", "best"
LEGEND_FONTSIZE = 11
LEGEND_EDGECOLOR = "black"          # box outline colour
LEGEND_EDGEWIDTH = 1.0              # box outline thickness
LEGEND_ROUNDING = 0.8               # corner radius (larger -> rounder)
LEGEND_FONT = ["Arial"]             # first available font is used
LEGEND_ITALIC = False               # True -> whole legend in italics
LEGEND_BOLD = False                 # True -> whole legend in bold

# Extra legend entries that are not tied to a plotted curve ([] = none).
#   "line"  : color, linestyle, linewidth
#   "patch" : color, edgecolor, hatch
#   "text"  : label only, no symbol
EXTRA_LEGEND = [
    # {"type": "text",  "label": "E1 gate: 1300-1400 eV"},
]

# ---- shading under the spectra ----
SHADING = True              # False -> no shading at all
HATCH_LINEWIDTH = 1.0       # thickness of hatch lines

# One dict per shaded region; same keys as in EEE_MMN_auger_1D_pub.py
# (group, range, color, alpha, hatch, facecolor, mode, boundaries, label).
SHADES = [
    {"group": 1, "range": None, "color": "#009E73", "alpha": 0.3},
]

AUTO_OUTFILE = True         # True -> name built from N_ELECTRONS, MASK, PROJ_COL, RANGE and LABELS
OUTFILE_PREFIX = ""         # optional text at the start
OUTFILE = "5E_1830"         # used when AUTO_OUTFILE = False

if AUTO_OUTFILE:
    gate_tag = "_".join(
        f"E{col + 1}-" + "+".join(f"{lo:g}-{hi:g}" for lo, hi in windows)
        for col, windows in MASK.items()
    )
    photon_tag = "" if PHOTONS == "all" else "P" + "+".join(str(m) for m in PHOTONS)
    n_groups = min(len(LABELS), len(FILE_GROUPS))
    parts = [OUTFILE_PREFIX, f"{N_ELECTRONS}E{photon_tag}", gate_tag,
             f"projE{PROJ_COL + 1}-{RANGE[0]:g}-{RANGE[1]:g}",
             "_vs_".join(LABELS[:n_groups])]
    OUTFILE = "_".join(p for p in parts if p)

SAVE_FIGURES = True
FIG_DPI = 600




def shade_region(ax, edges, counts, spec, zorder=0.5):
    """Shade one spectrum between lo and hi (whole RANGE if "range" is None)."""
    lo, hi = spec.get("range") or (edges[0], edges[-1])
    color = spec.get("color", "grey")
    hatch = spec.get("hatch")
    alpha = spec.get("alpha", 1.0 if hatch else 0.3)

    if hatch:
        # hatch lines in "color"; optional background fill in "facecolor"
        style = dict(facecolor=spec.get("facecolor", "none"), edgecolor=color,
                     hatch=hatch, linewidth=0)
    else:
        style = dict(facecolor=color, edgecolor="none")

    if spec.get("mode", "curve") == "span":
        ax.axvspan(lo, hi, alpha=alpha, label=spec.get("label"), zorder=zorder, **style)
    else:
        # Exact step outline between lo and hi: region limits + all bin edges inside
        x = np.unique(np.concatenate(([lo, hi], edges[(edges > lo) & (edges < hi)])))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(counts) - 1)
        ax.fill_between(x, 0, counts[idx], step="post", alpha=alpha,
                        label=spec.get("label"), zorder=zorder, **style)

    if spec.get("boundaries", False):
        for v in (lo, hi):
            ax.axvline(v, color=spec.get("boundary_color", "black"), linestyle="--",
                       linewidth=0.9, zorder=zorder + 0.1)


def shade_patch(spec):
    """Legend symbol that looks like the shading drawn by shade_region."""
    color = spec.get("color", "grey")
    hatch = spec.get("hatch")
    alpha = spec.get("alpha", 1.0 if hatch else 0.3)
    if hatch:
        return Patch(facecolor=spec.get("facecolor", "none"), edgecolor=color,
                     hatch=hatch, linewidth=0, alpha=alpha)
    return Patch(facecolor=color, edgecolor="none", alpha=alpha)


def per_group(value, i):
    """Setting for group i: a list gives one value per group, anything else applies to all."""
    return value[i] if isinstance(value, (list, tuple)) else value


bad_cols = [c for c in list(MASK) + [PROJ_COL] if not 0 <= c < N_ELECTRONS]
if bad_cols:
    raise ValueError(f"columns {bad_cols} do not exist for {N_ELECTRONS}E "
                     f"(valid: 0-{N_ELECTRONS - 1})")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 1.4,
    "mathtext.default": "regular",
})

gate_txt = ", ".join(
    f"E{col + 1}=" + "/".join(f"{lo}-{hi}" for lo, hi in windows)
    for col, windows in MASK.items()
)
print(f"({N_ELECTRONS}E, photons={PHOTONS})  {gate_txt}  ->  E{PROJ_COL + 1}")

fig, ax = plt.subplots(figsize=(8, 5))

ref_area = None             # area of the first group, used by scale="area"
spectra = []                # (edges, counts) of each group, for shading
group_labels = []           # legend label of each group

for i, group in enumerate(FILE_GROUPS):

    gated_parts = []
    n_total = 0
    for file in group:
        data = get_spec(file, N_ELECTRONS, PHOTONS, path)
        if len(data) == 0:
            print(f"    run {file}: no {N_ELECTRONS}E files")
        n_total += len(data)
        gated_parts.append(apply_multi_mask(data, MASK))

    gated = np.concatenate(gated_parts)

    n_bins = per_group(BINS, i)
    edges = np.linspace(RANGE[0], RANGE[1], n_bins + 1)
    counts, _ = np.histogram(gated[:, PROJ_COL], bins=edges)
    counts = counts.astype(float)

    label = LABELS[i] if i < len(LABELS) else "+".join(group)
    group_labels.append(label)
    print(f"  {label} ({'+'.join(group)}): {n_total:,} {N_ELECTRONS}E events, "
          f"{len(gated):,} after gating, "
          f"{int(counts.sum()):,} counts inside {RANGE[0]}-{RANGE[1]} eV "
          f"({(RANGE[1] - RANGE[0]) / n_bins:.2f} eV/bin)")

    if NORMALIZE and counts.sum() > 0:
        counts = counts / counts.sum()

    if GAUSS_SIGMA:
        counts = gaussian_filter1d(counts, sigma=GAUSS_SIGMA)

    area = np.sum(counts * np.diff(edges))
    if ref_area is None:
        ref_area = area

    scale = per_group(SCALES, i) if i < len(SCALES) or not isinstance(SCALES, list) else None
    if scale == "area":
        if area > 0:
            counts = counts * ref_area / area
    elif scale is not None:
        counts = counts * scale

    spectra.append((edges, counts))

    if per_group(SHOW_LINES, i):
        ax.stairs(counts, edges,
                  color=per_group(COLORS, i) if i < len(COLORS) else None,
                  linewidth=per_group(LINEWIDTH, i),
                  linestyle=per_group(LINESTYLES, i),
                  fill=False)

if SHADING:
    plt.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
    for spec in SHADES:
        g = spec["group"]
        if g < len(spectra):
            shade_region(ax, *spectra[g], spec)

if SHOW_LEGEND and len(FILE_GROUPS) > 1:
    # Legend built from what is actually drawn:
    #   one entry per spectrum = its unlabelled shading (if any) + its outline (if shown);
    #   shaded regions that have their own "label" get their own entry.
    handles, labels = [], []
    for i, label in enumerate(group_labels):
        parts = []
        if SHADING:
            own = [sp for sp in SHADES if sp["group"] == i and not sp.get("label")]
            if own:
                parts.append(shade_patch(own[0]))
        if per_group(SHOW_LINES, i):
            parts.append(Line2D([], [],
                                color=per_group(COLORS, i) if i < len(COLORS) else "black",
                                linestyle=per_group(LINESTYLES, i),
                                linewidth=per_group(LINEWIDTH, i)))
        if parts:
            handles.append(parts[0] if len(parts) == 1 else tuple(parts))
            labels.append(label)

    if SHADING:
        for sp in SHADES:
            if sp.get("label") and sp["group"] < len(spectra):
                handles.append(shade_patch(sp))
                labels.append(sp["label"])

    for e in EXTRA_LEGEND:
        if e["type"] == "line":
            h = Line2D([], [], color=e.get("color", "black"),
                       linestyle=e.get("linestyle", "-"), linewidth=e.get("linewidth", 2))
        elif e["type"] == "patch":
            h = Patch(facecolor=e.get("color", "grey"), edgecolor=e.get("edgecolor", "none"),
                      hatch=e.get("hatch"))
        else:
            h = Line2D([], [], linestyle="none")    # text only
        handles.append(h)
        labels.append(e["label"])

    leg = ax.legend(
        handles, labels,
        handler_map={tuple: HandlerTuple(ndivide=1)},   # shade + line drawn on top of each other
        loc=LEGEND_LOC,
        frameon=LEGEND_BOX,
        fancybox=True,
        facecolor="white",
        framealpha=1.0,
        edgecolor=LEGEND_EDGECOLOR,
        prop={"family": LEGEND_FONT, "size": LEGEND_FONTSIZE,
              "style": "italic" if LEGEND_ITALIC else "normal",
              "weight": "bold" if LEGEND_BOLD else "normal"},
        borderpad=0.7,
        handlelength=1.8,
        handleheight=1.0,
    )
    if LEGEND_BOX:
        leg.get_frame().set_boxstyle("round", pad=0.3, rounding_size=LEGEND_ROUNDING)
        leg.get_frame().set_linewidth(LEGEND_EDGEWIDTH)
    leg.set_zorder(10)

ax.set_axisbelow(True)

ax.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
ax.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)

xlo, xhi = RANGE
ax.set_xlim(xlo - 0.015 * (xhi - xlo), xhi)
ax.set_ylim(bottom=0)

ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
ax.yaxis.get_offset_text().set_fontsize(TICK_FONTSIZE)

ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE, length=7,
               width=1.4, direction="in", top=True, right=True)
ax.tick_params(axis="x", which="major", pad=8)
ax.tick_params(axis="y", which="major", pad=6)
ax.tick_params(axis="both", which="minor", length=4, width=1.1,
               direction="in", top=True, right=True)
ax.minorticks_on()

fig.tight_layout()

if SAVE_FIGURES:
    fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, OUTFILE + ".png"), dpi=FIG_DPI,
                bbox_inches="tight")
    print(f"  saved {OUTFILE}.pdf / .png")

plt.show()
