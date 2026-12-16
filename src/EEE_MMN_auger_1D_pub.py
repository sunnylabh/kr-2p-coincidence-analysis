# -*- coding: utf-8 -*-
"""Publication figure: Kr M2,3-M4,5N Coster-Kronig (CK) electrons from the
Kr2+ 3p^-2 and 3p^-1 3d^-1 parents.

Run 006 series (006, 023-025, monomers, 1830 eV), subset EEE (three-electron
coincidences). Columns are stored sorted by kinetic energy, so E1 = column 0
(fast, primary L3-MM Auger), E2 = column 1 (photoelectron), E3 = column 2
(slow, CK electron).

Gating (one figure per parent)

    E1 = 1190-1250 eV   -> L3-M2,3M2,3, leaves Kr2+ 3p^-2
    E1 = 1300-1400 eV   -> L3-M2,3M4,5, leaves Kr2+ 3p^-1 3d^-1
    E2 =  145-165 eV    -> the Kr 2p3/2 photoline

E3 is projected over 20-120 eV (the CK region; below 20 eV the slow-electron rise dominates). The shading marks the FAC kinetic-energy ranges of
the two CK channels (L3 hole, lines >= 3 % of the strongest line of the
channel; FAC-Kr-2p, kr2p/05_spectrum_and_summary):

    3p^-2       : M2,3M4,5N2,3 (3p^-1 3d^-1 4p^-1) 63.0-108.8 eV
                  M2,3M4,5N1   (3p^-1 3d^-1 4s^-1) 32.4-86.0 eV
    3p^-1 3d^-1 : M2,3M4,5N2,3 (3d^-2 4p^-1)       72.4-104.5 eV
                  M2,3M4,5N1   (3d^-2 4s^-1)       49.8-86.8 eV

"""

import os

import numpy as np
import matplotlib.pyplot as plt

# Paths (safe for script + notebook)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

path = os.path.join(SCRIPT_DIR, "..", "data", "processed", "monomer_clusters_KE") + os.sep

FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def get_spec(filename, subset, path_to_file):
    filename = str(filename).zfill(3)
    return np.load(f"{path_to_file}{filename}_{subset}_kinetic_energy.npy", mmap_mode="r")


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


FILES = ["006", "023", "024", "025"]
SUBSET = "EEE"
PE_GATE = (145, 165)        # E2: Kr 2p3/2 photoline

# Shading style per channel: (colour, alpha, hatch). A hatch is drawn without fill
# on top of the fills, so overlapping ranges show both patterns.
STYLES = {
    "blue":   ("#0072B2", 0.28, None),
    "orange": ("#D55E00", 1.0, "///"),
    "green":  ("#009E73", 0.28, None),
    "orange_fill": ("#D55E00", 0.28, None),
    "grey":   ("#555555", 1.0, "///"),
}

# One figure per parent: E1 gate, name, file tag, E3 range and FAC channel ranges
# (lo, hi, label, style, FAC final configurations). FAC: L3 hole, lines >= 3 % of the
# strongest line of the channel; "fac" = (unit, parent label) in FAC_DIR/records_<unit>.npz.
PARENTS = {
    "3p-2": {"E1": (1190, 1250), "fac": ("A", "3p-2"), "label": r"3p$^{-2}$", "range": (20, 120),
             "ch": [(32.4, 86.0, r"M$_{2,3}$M$_{4,5}$N$_{1}$", "blue", ["3p-1 3d-1 4s-1"]),
                    (63.0, 108.8, r"M$_{2,3}$M$_{4,5}$N$_{2,3}$", "orange", ["3p-1 3d-1 4p-1"])]},
    "3p-13d-1": {"E1": (1300, 1400), "fac": ("B", "3p-1 3d-1"), "label": r"3p$^{-1}$3d$^{-1}$", "range": (20, 120),
                 "ch": [(49.8, 86.8, r"M$_{2,3}$M$_{4,5}$N$_{1}$", "blue", ["3d-2 4s-1"]),
                        (72.4, 104.5, r"M$_{2,3}$M$_{4,5}$N$_{2,3}$", "orange", ["3d-2 4p-1"])]},
    # 3d-hole parents: normal M4,5NN Auger (FAC consistent cascade, cascade_summary.md)
    "3d-2": {"E1": (1420, 1490), "fac": ("D", "3d-2"), "label": r"3d$^{-2}$", "range": (0, 80),
             "ch": [(1.8, 26.0, r"M$_{4,5}$N$_{1}$N$_{1}$", "green", ["3d-1 4s-2"]),
                    (33.4, 49.2, r"M$_{4,5}$N$_{1}$N$_{2,3}$", "blue", ["3d-1 4s-1 4p-1"]),
                    (49.9, 68.1, r"M$_{4,5}$N$_{2,3}$N$_{2,3}$", "orange_fill", ["3d-1 4p-2"]),
                    # 3d-1 4p-3 4d / 5s: 4s-1 4p-1 <-> 4p-3 nl CI partners of N1N2,3
                    (19.4, 39.8, r"M$_{4,5}$N$_{1}$N$_{2,3}$ CI satellite", "grey",
                     ["3d-1 4p-3 4d", "3d-1 4p-3 5s"])]},
    "3d-14p-1": {"E1": (1545, 1565), "fac": ("M", "3d-1 4p-1"), "label": r"3d$^{-1}$4p$^{-1}$", "range": (0, 60), "ytop": 1.75,
                 "ch": [(13.2, 17.1, r"M$_{4,5}$N$_{1}$N$_{1}$", "green", ["4s-2 4p-1"]),
                        (26.7, 35.6, r"M$_{4,5}$N$_{1}$N$_{2,3}$", "blue", ["4s-1 4p-2"]),
                        (44.0, 49.1, r"M$_{4,5}$N$_{2,3}$N$_{2,3}$", "orange_fill", ["4p-3"]),
                        # 4p-4 4d: 4s-1 4p-2 <-> 4p-4 4d CI partner of N1N2,3
                        (16.5, 30.1, r"M$_{4,5}$N$_{1}$N$_{2,3}$ CI satellite", "grey", ["4p-4 4d"])]},
}
PLOT = ["3p-2", "3p-13d-1", "3d-2", "3d-14p-1"]  # keys of PARENTS to plot

# FAC lines (consistent cascade, Kr2+ -> Kr3+ step, L3 hole) drawn as sticks under the data
SHOW_FAC = False
FAC_DIR = os.environ.get("KR_FAC_DIR", os.path.expanduser("~/Desktop/FAC/Kr 2p/09_consistent_cascade"))
FAC_STICK_BIN = 0.1         # eV; FAC lines are summed in bins of this width
FAC_SCALE = 0.85            # tallest stick = FAC_SCALE x highest data bin
FAC_OTHER_COLOR = "#B0B0B0" # lines of final states without a shaded channel
FAC_LW = 1.0

PROJ_COL = 2                # E3, the slow (secondary) electron
BIN_WIDTH = 0.5             # eV

COLOR = "black"
LINEWIDTH = 1.4
HATCH_LINEWIDTH = 1.0
YTOP = 1.30                 # y-axis top = YTOP x highest bin in the range ("ytop" per parent overrides)

XLABEL = "Electron kinetic energy (eV)"
YLABEL = "Counts"

LABEL_FONTSIZE = 16
TICK_FONTSIZE = 15.5
LEGEND_FONTSIZE = 12.5

SAVE_FIGURES = True
FIG_DPI = 600


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 1.4,
    "mathtext.default": "regular",
    "hatch.linewidth": HATCH_LINEWIDTH,
})

data = [np.asarray(get_spec(f, SUBSET, path)) for f in FILES]

for tag in PLOT:
    parent = PARENTS[tag]
    RANGE = parent["range"]
    edges = np.arange(RANGE[0], RANGE[1] + BIN_WIDTH / 2, BIN_WIDTH)
    mask = {0: [parent["E1"]], 1: [PE_GATE]}
    gated = np.concatenate([apply_multi_mask(d, mask) for d in data])
    counts, _ = np.histogram(gated[:, PROJ_COL], bins=edges)
    print(f"({SUBSET}) {tag}: E1={parent['E1']}, E2={PE_GATE}: {len(gated):,} events, "
          f"{int(counts.sum()):,} counts in {RANGE[0]}-{RANGE[1]} eV ({BIN_WIDTH} eV/bin)")

    fig, ax = plt.subplots(figsize=(8, 5))

    # FAC channel ranges shaded under the spectrum; hatches last so they lie on top
    for lo, hi, lab, st, _ in sorted(parent["ch"], key=lambda ch: STYLES[ch[3]][2] is not None):
        c, a, h = STYLES[st]
        x = np.unique(np.concatenate(([lo, hi], edges[(edges > lo) & (edges < hi)])))
        idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(counts) - 1)
        style = (dict(facecolor="none", edgecolor=c, hatch=h, linewidth=0) if h
                 else dict(facecolor=c, edgecolor="none"))
        ax.fill_between(x, 0, counts[idx], step="post", alpha=a, label=lab,
                        zorder=0.5, **style)

    if SHOW_FAC:
        unit, fac_parent = parent["fac"]
        z = np.load(os.path.join(FAC_DIR, f"records_{unit}.npz"))
        lab_ = z["labels"]
        r = z["rows"]       # hole (0 = L3), q, parent, final, photon flag, KE, weight
        r = r[(r[:, 0] == 0) & (r[:, 1] == 2) & (r[:, 4] == 0) & (lab_[r[:, 2].astype(int)] == fac_parent)]
        finals = lab_[r[:, 3].astype(int)]
        colour = {f: STYLES[ch[3]][0] for ch in parent["ch"] for f in ch[4]}
        sbins = np.arange(RANGE[0], RANGE[1] + FAC_STICK_BIN / 2, FAC_STICK_BIN)
        sticks = {c: np.histogram(r[np.array([colour.get(f, FAC_OTHER_COLOR) == c for f in finals]), 5],
                                  bins=sbins, weights=r[np.array([colour.get(f, FAC_OTHER_COLOR) == c for f in finals]), 6])[0]
                  for c in set(colour.values()) | {FAC_OTHER_COLOR}}
        scale = FAC_SCALE * counts.max() / max(v.max() for v in sticks.values())
        xc = 0.5 * (sbins[:-1] + sbins[1:])
        for c, v in sorted(sticks.items(), key=lambda kv: kv[0] != FAC_OTHER_COLOR):
            m = v > 0
            ax.vlines(xc[m], 0, v[m] * scale, color=c, linewidth=FAC_LW, zorder=0.8)

    ax.stairs(counts, edges, color=COLOR, linewidth=LINEWIDTH, zorder=1)

    leg = ax.legend(loc="upper right", frameon=False, fontsize=LEGEND_FONTSIZE,
                    title=parent["label"] + " decay\nCalculated ranges (FAC):", title_fontsize=LEGEND_FONTSIZE + 1,
                    handlelength=1.6, borderaxespad=0.6)
    leg._legend_box.align = "left"

    ax.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE)
    ax.set_xlim(*RANGE)
    ax.set_ylim(0, parent.get("ytop", YTOP) * counts.max())
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    ax.yaxis.get_offset_text().set_fontsize(TICK_FONTSIZE - 2)
    ax.tick_params(axis="both", which="major", labelsize=TICK_FONTSIZE, length=7,
                   width=1.4, direction="in", top=True, right=True)
    ax.tick_params(axis="x", which="major", pad=8)
    ax.tick_params(axis="y", which="major", pad=6)
    ax.tick_params(axis="both", which="minor", length=4, width=1.1,
                   direction="in", top=True, right=True)
    ax.minorticks_on()

    fig.tight_layout()

    if SAVE_FIGURES:
        outfile = (f"{SUBSET}_{tag}_E1-{parent['E1'][0]}-{parent['E1'][1]}"
                   f"_E2-{PE_GATE[0]}-{PE_GATE[1]}_projE{PROJ_COL + 1}-{RANGE[0]:g}-{RANGE[1]:g}_006series")
        fig.savefig(os.path.join(FIG_DIR, outfile + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, outfile + ".png"), dpi=FIG_DPI, bbox_inches="tight")
        print(f"  saved {outfile}.pdf / .png")

plt.show()
