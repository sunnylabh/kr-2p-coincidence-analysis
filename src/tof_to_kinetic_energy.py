"""Convert the raw TOF records of the *_ev.h5 run files to electron kinetic energy.

Input : data/raw/NNN_ev.h5, group "0/0.0"
        datasets E, EE, EEE, EEEE  -> one TDC channel per detected hit (columns in TOF order)
        dataset  "other"            -> text records "<n>E<m>P|e1,...,en|p1,...,pm" for events
                                       with five or more hits
Output: data/processed/monomer_clusters_KE/NNN_<subset>_kinetic_energy.npy
        data/processed/Other_data_KE/NNN_<n>E<m>P_kinetic_energy.npy
        (n electron columns, then m photon columns; column 0 = shortest TOF = fastest electron)

Calibration: Ar 2p3/2 photoline scanned in photon energy (calibration_Ar_curve_pub.py),
    Ek = P0 + P1 / (t - x0) + P2 / (t - x0)^2,   t = TDC channel x 0.025 ns.
Hits at or below x0 give unphysical values; they are kept and removed by the energy
gates of the analysis scripts.

Usage: python tof_to_kinetic_energy.py [run numbers ...]     (default: all runs below)
       OUT_DIR=<path> writes to <path>/monomer_clusters_KE and <path>/Other_data_KE instead.
"""

import os
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR.parent / "data" / "raw"
OUT_DIR = Path(os.environ.get("OUT_DIR", SCRIPT_DIR.parent / "data" / "processed"))

TDC_NS = 0.025                 # ns per TDC channel
X0 = 5.032156e+01              # ns       (+- 0.099)
P0 = -1.219962e+01             # eV       (+- 0.93)
P1 = 1.110483e+03              # eV ns    (+- 216)
P2 = 1.145306e+06              # eV ns^2  (+- 1.3e4)

SUBSETS = ["E", "EE", "EEE", "EEEE"]
RUNS = ["006", "009", "011", "014", "015", "019", "020", "021", "023", "024", "025", "026",
        "028", "029", "037", "038", "039", "040", "042", "043", "044", "045", "046", "047",
        "048", "049", "052", "053", "054", "055", "056", "057", "058", "060", "061", "062", "063"]


def tof_to_ke(channels):
    """TDC channels -> kinetic energy in eV (works on any array shape)."""
    u = np.asarray(channels, dtype=float) * TDC_NS - X0
    with np.errstate(divide="ignore", invalid="ignore"):
        return P0 + P1 / u + P2 / u**2


def parse_other(text):
    """Group the "other" text records by label; returns {label: 2D array of TDC channels}."""
    groups = defaultdict(list)
    for line in text.split("\n"):
        parts = line.split("|")
        if len(parts) < 2 or not parts[0]:
            continue
        electrons = [int(v) for v in parts[1].split(",") if v]
        photons = [int(v) for v in parts[2].split(",") if v] if len(parts) > 2 else []
        groups[parts[0]].append(electrons + photons)
    return {label: np.array(rows, dtype=float) for label, rows in groups.items()}


def convert_run(run):
    path = RAW_DIR / f"{run}_ev.h5"
    if not path.exists():
        print(f"{run}: {path.name} not found, skipped")
        return
    out_main = OUT_DIR / "monomer_clusters_KE"
    out_other = OUT_DIR / "Other_data_KE"
    out_main.mkdir(parents=True, exist_ok=True)
    out_other.mkdir(parents=True, exist_ok=True)

    with h5py.File(path, "r") as f:
        grp = f["0/0.0"]
        for subset in SUBSETS:
            if subset in grp:
                ke = tof_to_ke(grp[subset][()])
                np.save(out_main / f"{run}_{subset}_kinetic_energy.npy", ke)
                print(f"{run} {subset:5s} {len(ke):>12,d} events")
        if "other" in grp:
            raw = grp["other"][()]
            text = raw.decode() if isinstance(raw, bytes) else str(raw)
            groups = parse_other(text)
            for label, channels in groups.items():
                np.save(out_other / f"{run}_{label}_kinetic_energy.npy", tof_to_ke(channels))
            print(f"{run} other: {len(groups)} labels")


if __name__ == "__main__":
    for run in (sys.argv[1:] or RUNS):
        convert_run(run.zfill(3))
