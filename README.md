# Kr 2p multi-electron coincidence analysis

Analysis code for Kr 2p photoionisation and the following Auger cascade, measured with a
magnetic-bottle time-of-flight (TOF) electron spectrometer at beamline P04 of PETRA III (DESY),
hν = 1830 eV. Each event holds the arrival times of all detected electrons (up to 16), so the
photoelectron and the Auger electrons of one atom can be analysed together.
MSc thesis, University of Kassel.

The code goes from the raw TDC records to calibrated kinetic energies, coincidence maps and
gated electron spectra, and compares them with cascade calculations made with the Flexible
Atomic Code ([FAC-Kr-2p](https://github.com/sunnylabh/FAC-Kr-2p)).

## Pipeline

```mermaid
flowchart LR
    A["Ar 2p3/2 photoline<br/>TOF vs hν"] --> B["calibration_Ar_curve_pub.py<br/>Ek(t) fit"]
    R["raw runs<br/>NNN_ev.h5 (TDC)"] --> C["tof_to_kinetic_energy.py"]
    B --> C
    R --> T["TOF_coinc_map_pub.py<br/>raw TOF-TOF map"]
    C --> D["KE arrays<br/>E, EE, EEE, EEEE, nE"]
    D --> M["coincidence maps<br/>EE / EEE / EEEE"]
    D --> G["gated 1D spectra<br/>photoelectron, LMM, CK, n ≥ 5"]
    D --> S["random-coincidence<br/>subtraction"]
    F["FAC cascade<br/>(FAC-Kr-2p)"] --> G
```

| Step | Script | Output |
|---|---|---|
| 1. TOF calibration | `calibration_Ar_curve_pub.py` | Fit of Ek = P0 + P1/(t−x0) + P2/(t−x0)² to the Ar 2p3/2 line (R² = 0.99999, RMSE 1.5 eV) |
| 2. TOF → kinetic energy | `tof_to_kinetic_energy.py` | `data/processed/monomer_clusters_KE/NNN_<E…>_kinetic_energy.npy`, `Other_data_KE/NNN_<n>E<m>P_kinetic_energy.npy` |
| 3. Raw coincidence map | `TOF_coinc_map_pub.py` | TOF–TOF map of EE events (before calibration) |
| 4. KE coincidence map | `EE_KE_coinc_map_pub.py` | 2D map of any two electron columns with gated projections; also binding-energy mode |
| 5. Photoelectron spectrum | `EE_2p_photoelectron_pub.py` | Kr 2p photoelectrons in coincidence with the L2,3-MM Auger electron |
| 6. Primary Auger spectra | `EE_LMM_FAC_overlay_pub.py` | L3-MM and L2-MM Auger spectra (gated on 2p3/2 and 2p1/2) with FAC lines |
| 7. Second step | `EEE_MMN_auger_1D_pub.py` | M2,3-M4,5N Coster–Kronig electrons from the Kr²⁺ 3p⁻² and 3p⁻¹3d⁻¹ states |
| 8. 3d ionisation maps | `EEE_3d_coinc_maps_pub.py` | E2 vs E3 after Kr 3d ionisation, monomers and clusters |
| 9. Random subtraction | `EEE_3d_Kr3+_BE_map_random_subtracted_pub.py` | Kr³⁺ binding-energy map with random third electrons removed by event mixing |
| 10. Third step | `EEEE_Kr4+_coinc_maps_pub.py` | Kr³⁺ → Kr⁴⁺ maps (E3 vs E4) for four Kr³⁺ states, FAC final states shaded |
| 11. Five or more electrons | `nE_other_electrons_1D_pub.py` | Gated projection of one electron in events with five or more electrons (Kr⁵⁺, Kr⁶⁺) |

All figures are written to `figures/` (PNG and PDF).

## Conventions

- **Columns.** In every event array the electrons are ordered by time of flight: column 0 (E1)
  is the fastest electron. For Kr 2p events E1 is the primary L-MM Auger electron (1100–1600 eV)
  and E2 the 2p photoelectron.
- **Gates.** 2p3/2 (L3) photoelectron 145–165 eV, 2p1/2 (L2) 95–110 eV. Kr²⁺ parent states are
  selected with E1: 3p⁻² 1190–1250, 3p⁻¹3d⁻¹ 1300–1400, 3d⁻² 1420–1490, 3d⁻¹4p⁻¹ 1545–1565 eV.
- **Subsets.** EE, EEE and EEEE hold events with exactly two, three and four detected electrons.
  Long cascades lose electrons to the detection efficiency and the dead time, so they are
  under-represented in the low-multiplicity subsets.
- **Runs.** 1830 eV, retarding voltage +10 V: monomers 006, 023–025 (CsTe detector) and 042–046
  (open face); clusters (130 K) 009, 011, 019–021 and 052–057.
- **Random coincidences.** About 5–7 % of the third electrons, estimated on the Kr²⁺ 4p⁻² Auger
  line, which cannot emit another electron.
- **FAC.** FAC spectra are plotted as calculated (no energy shifts, no fitted intensities);
  one overall scale factor puts them on the plot.

## Running

```bash
pip install -r requirements.txt
cd src
python calibration_Ar_curve_pub.py
python tof_to_kinetic_energy.py            # all runs; or: python tof_to_kinetic_energy.py 006 023
python EE_2p_photoelectron_pub.py          # any analysis script
```

The scripts expect the data in `data/` next to `src/` (not included: 16 GB of raw files, 67 GB of processed arrays):

```
data/raw/NNN_ev.h5                                     raw event files (group 0/0.0)
data/processed/monomer_clusters_KE/NNN_<subset>_kinetic_energy.npy
data/processed/Other_data_KE/NNN_<n>E<m>P_kinetic_energy.npy
```

The FAC overlays (steps 6 and 7) read `cascade_lines.csv` and `records_<unit>.npz` from the
consistent-cascade stage of [FAC-Kr-2p](https://github.com/sunnylabh/FAC-Kr-2p)
(`kr2p/09_consistent_cascade`). Set `KR_FAC_DIR` to that folder.

Settings (gates, runs, binning, colours) are constants at the top of each script.

## Figures

| | |
|---|---|
| ![calibration](figures/calibration_Ar_curve_pub.png) | ![photoelectron](figures/EE_2p_photoelectron_1830.png) |
| TOF → kinetic energy calibration (Ar 2p3/2) | Kr 2p photoelectrons, gated on the L-MM Auger electron |
| ![LMM](figures/EE_LMM_L3_L2_FAC_overlay.png) | ![Kr4+](figures/EEEE_Kr4+_map_A_3d-14p-2_monomers+clusters.png) |
| L3-MM and L2-MM Auger spectra with FAC | Kr³⁺ 3d⁻¹4p⁻² → Kr⁴⁺ coincidence map |
| ![TOF map](figures/TOF_coinc_map_EE_0-1600ns_006series+openface.png) | ![random subtracted](figures/EEE_3d_Kr3+_BE_vs_E3_random_subtracted_monomers_1830eV.png) |
| Raw TOF–TOF map of EE events (bunch period 191 ns) | Kr³⁺ binding energy vs E3 after 3d ionisation, random coincidences subtracted |

## Notes

- `tof_to_kinetic_energy.py` reproduces the processed E, EE, EEE and EEEE arrays exactly. The
  n ≥ 5 arrays used in the thesis were made with an earlier calibration fit; they differ from the
  output of this script by at most 0.17 eV below 2 keV, well inside the calibration RMSE.
- Hits at or below x0 give unphysical energies; they are kept in the arrays and removed by the
  energy gates.

## Related

- [FAC-Kr-2p](https://github.com/sunnylabh/FAC-Kr-2p): FAC calculations of the Kr 2p, 3p and 3d cascades.
- [grasp-kr-3p-auger](https://github.com/sunnylabh/grasp-kr-3p-auger): GRASP2018 check of the Kr 3p Coster–Kronig energies.

## License

BSD 3-Clause, see [LICENSE](LICENSE).
