# -*- coding: utf-8 -*-
"""Kr3+ binding-energy map after Kr 3d ionisation with random coincidences removed.

Same representation as EE_KE_coinc_map_pub.py in BE mode (x: BE = E_3D_HOLE - E2 - E3,
y: E3), but the contribution of uncorrelated third electrons is estimated by
event mixing and subtracted.

Random model
------------
  * Parent pairs: every event with a 3d photoelectron (E1 gate) and a first
    Auger electron E2 in E2_RANGE, taken from the EE, EEE and EEEE files
    (columns 0 and 1), i.e. all photoelectron-Auger pairs whether or not a
    third electron was detected.
  * Random E3 spectrum: E3 > 0 of EEE events whose E2 lies on the Kr2+ 4p-2
    Auger line (CONTROL_E2). These states cannot emit a further electron in
    atoms or clusters (they decay only radiatively / by RCT), so every third
    electron there is random or false. The spectrum is smoothed with a
    Gaussian kernel.
  * Random rate r: the fraction of control-line pairs that carry such a third
    electron, measured separately for each data set.
  * Each parent pair is combined with N_MIX random E3 values (weight r/N_MIX);
    combinations with E3 >= E2 are dropped because the columns are sorted by
    kinetic energy.

The subtracted map is the measured EEE map minus this random map.
"""

import os
import gc

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import EE_KE_coinc_map_pub as base


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_PATH = os.path.join(SCRIPT_DIR, "..", "data", "processed", "monomer_clusters_KE")
FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")


DATASETS = {
    "monomers_1830eV": {"files": ["006", "023", "024", "025"], "E1": (1720, 1750)},
    "clusters_1830eV": {"files": ["009", "011", "019", "020", "021",
                                  "052", "053", "054", "055", "056", "057"], "E1": (1720, 1750)},
}

E2_RANGE   = (0, 60)
CONTROL_E2 = (54, 60)          # Kr2+ 4p-2 Auger line (atoms 55-56 eV, clusters 58-59 eV)
E_3D_HOLE  = 94.29             # eV, weighted Kr 3d5/2 / 3d3/2 binding energy

N_MIX      = 20                # random E3 draws per parent pair
KDE_SIGMA  = 0.5               # eV, smoothing of the random E3 spectrum
SEED       = 1

BINS  = (50, 15)               # 1 eV x 1 eV
RANGE = ((40, 90), (0, 15))

SAVE_FIGURES = True
FIG_DPI      = 600


def gated(file_id, subset, e1):
    d = np.load(Path(DATA_PATH) / f"{file_id}_{subset}_kinetic_energy.npy", mmap_mode="r")
    m = np.asarray((d[:, 0] >= e1[0]) & (d[:, 0] <= e1[1]) &
                   (d[:, 1] >= E2_RANGE[0]) & (d[:, 1] <= E2_RANGE[1]))
    out = np.asarray(d[m])
    del d
    return out


def collect(files, e1):
    parents_e2, eee = [], []
    for f in files:
        for sub in ("EE", "EEE", "EEEE"):
            s = gated(f, sub, e1)
            parents_e2.append(s[:, 1])
            if sub == "EEE":
                eee.append(s[:, :3])
            gc.collect()
    return np.concatenate(parents_e2), np.concatenate(eee)


def to_map(e2, e3, weights=None):
    x = E_3D_HOLE - e2 - e3
    h, xe, ye = np.histogram2d(x, e3, bins=BINS, range=RANGE, weights=weights)
    return h, xe, ye


def analyse(name, files, e1, rng):
    parents_e2, eee = collect(files, e1)
    eee = eee[eee[:, 2] > 0]

    on_ctrl_parent = (parents_e2 >= CONTROL_E2[0]) & (parents_e2 <= CONTROL_E2[1])
    ctrl = eee[(eee[:, 1] >= CONTROL_E2[0]) & (eee[:, 1] <= CONTROL_E2[1])]
    r = len(ctrl) / on_ctrl_parent.sum()
    pool = ctrl[:, 2]

    # event mixing
    e2_mix = np.repeat(parents_e2, N_MIX)
    e3_mix = rng.choice(pool, size=e2_mix.size) + rng.normal(0, KDE_SIGMA, e2_mix.size)
    keep = (e3_mix > 0) & (e3_mix < e2_mix)
    w = np.full(keep.sum(), r / N_MIX)

    meas, xe, ye = to_map(eee[:, 1], eee[:, 2])
    rand, _, _ = to_map(e2_mix[keep], e3_mix[keep], w)
    sub = meas - rand

    below = xe[:-1] < 74            # below the atomic Kr3+ threshold
    print(f"{name}: parents {parents_e2.size:,}, EEE {len(eee):,}, control r = {r:.3f} "
          f"(pool {pool.size} electrons)")
    print(f"   counts in map: measured {meas.sum():.0f}, random {rand.sum():.0f}, "
          f"subtracted {sub.sum():.0f}")
    print(f"   below 74 eV:   measured {meas[below].sum():.0f}, random {rand[below].sum():.0f}, "
          f"subtracted {sub[below].sum():.0f}")
    return meas, rand, sub, xe, ye


def plot_map(sub, xe, ye, outfile):
    base.NORM = None                 # linear: the subtracted map has negative bins
    base.VMIN = 0
    base.VMAX = None
    base.SHADING = False
    base.X_REVERSE = True
    base.Y_REVERSE = True
    base.XLABEL = "Kr$^{3+}$ binding energy (eV)"
    base.YLABEL = "E3 kinetic energy (eV)"
    fig, (ax_map, ax_x, ax_y, _) = base.plot_coinc_map(sub, xe, ye)
    ax_x.set_ylim(auto=True)
    ax_y.set_xlim(auto=True)
    ax_x.relim(); ax_x.autoscale_view()
    ax_y.relim(); ax_y.autoscale_view()
    ax_x.axhline(0, color="grey", linewidth=0.6)
    ax_y.axvline(0, color="grey", linewidth=0.6)
    if SAVE_FIGURES:
        fig.savefig(os.path.join(FIG_DIR, outfile + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, outfile + ".png"), dpi=FIG_DPI, bbox_inches="tight")
        print(f"   saved {outfile}.pdf / .png")
    plt.close(fig)


def plot_projections(results, outfile):
    fig, axes = plt.subplots(len(results), 1, figsize=(7, 3.2 * len(results)), sharex=True)
    for ax, (name, (meas, rand, sub, xe, ye)) in zip(np.atleast_1d(axes), results.items()):
        ax.stairs(meas.sum(axis=1), xe, color="k", linewidth=1.2, label="measured")
        ax.stairs(rand.sum(axis=1), xe, color="#d64545", linewidth=1.2, label="random (event mixing)")
        ax.stairs(sub.sum(axis=1), xe, color="#3f7cc4", linewidth=1.6, label="measured $-$ random")
        ax.axhline(0, color="grey", linewidth=0.6)
        ax.axvline(74.197, color="k", linestyle=":", linewidth=0.8)
        ax.set_xlim(xe[-1], xe[0])
        ax.set_ylabel("Counts per eV", fontsize=13)
        ax.text(0.03, 0.85, name.replace("_", ", "), transform=ax.transAxes, fontsize=12)
        ax.tick_params(labelsize=11)
    np.atleast_1d(axes)[0].legend(fontsize=10, frameon=False, loc="upper center")
    np.atleast_1d(axes)[-1].set_xlabel("Kr$^{3+}$ binding energy (eV)", fontsize=13)
    fig.tight_layout()
    if SAVE_FIGURES:
        fig.savefig(os.path.join(FIG_DIR, outfile + ".pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(FIG_DIR, outfile + ".png"), dpi=FIG_DPI, bbox_inches="tight")
        print(f"saved {outfile}.pdf / .png")
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    results = {}
    for name, ds in DATASETS.items():
        results[name] = analyse(name, ds["files"], ds["E1"], rng)
        meas, rand, sub, xe, ye = results[name]
        plot_map(sub, xe, ye, f"EEE_3d_Kr3+_BE_vs_E3_random_subtracted_{name}")
    plot_projections(results, "EEE_3d_Kr3+_BE_random_subtraction_projections")


if __name__ == "__main__":
    main()
