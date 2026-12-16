"""Ar 2p3/2 TOF -> kinetic energy calibration curve.

The Ar 2p3/2 photoline (binding energy 248.6 eV) was recorded at known photon
energies; its TOF is fitted with Ek = P0 + P1/(t-x0) + P2/(t-x0)^2. The fitted
parameters are used in tof_to_kinetic_energy.py.
"""

import os

import numpy as np

import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# All generated figures go to figures/
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
FIG_DIR = os.path.join(SCRIPT_DIR, "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Raw data

hv = np.array(
    [
        250, 251, 252, 253, 254, 255, 256, 257, 258, 259, 260,
        262, 264, 266, 268, 270, 272, 274, 276, 278, 280,
        282, 284, 286, 288, 290, 292, 294, 296, 298, 300,
        302, 307, 312, 317, 322, 327, 332, 337, 342, 347,
        352, 357, 362, 367, 372, 377, 382, 387, 392, 397,
        402, 407, 412, 462, 512, 562, 612, 662, 712, 762,
        812, 862, 912, 962, 1012, 1062, 1112, 1162, 1212, 1468.6, 1578.6, 1628.6, 1708.6, 1868.6, 1763.6, 1808.6,
    ]
)

tof = np.array(
    [
        408.37, 391.12, 373.87, 361.87, 348.13, 337.37, 328.87,
        316.87, 310.87, 304.13, 297.63, 285.87, 275.63, 266.87,
        258.87, 251.63, 245.37, 239.37, 234.13, 229.13, 224.63,
        220.37, 216.37, 212.87, 209.37, 206.13, 203.13, 200.37,
        197.63, 195.13, 192.87, 190.12, 184.88, 180.12, 176.12,
        171.88, 168.62, 165.12, 162.12, 159.38, 156.88, 155.38,
        152.12, 150.12, 148.12, 146.38, 144.38, 142.38, 141.38,
        139.88, 138.38, 137.12, 135.62, 134.38, 125.56, 116.89,
        111.36, 107.11, 103.61, 100.61, 98.108, 95.86, 94.109,
        92.38, 90.87, 89.38, 88.12, 87.12, 86.12, 85.12, 81.26, 79.95, 79.41, 78.59, 77.16,  78.09, 77.66,
    ]
)


# Photon energy → kinetic energy (Ar 2p3/2)
EB = 248.6  # eV
Ek = hv - EB

# Remove near-threshold points
mask = Ek > 2.0
tof = tof[mask]
Ek = Ek[mask]


# Calibration model: Laurent series with offset
# f^N(x) = sum_{n=0}^N P_n / (x - x0)^n

def tof_series(tof_values, x0, P0, P1, P2):
    u = tof_values - x0
    return (
        P0
        + P1 / u
        + P2 / u**2
            )

#initial guess
x0_guess = 50     # Time offset, slightly below minimum TOF
P0_guess = 0  # Constant energy term
P1_guess = 1  # Linear inverse term
P2_guess = 10e6  # Quadratic inverse term

p0 = [x0_guess, P0_guess, P1_guess, P2_guess]

# Fit
popt, pcov = curve_fit(tof_series, tof, Ek, p0=p0, maxfev=200000,)

x0, P0, P1, P2 = popt
param_errs = np.sqrt(np.diag(pcov))

Ek_fit = tof_series(tof, *popt)


# Residuals & statistics
residuals = Ek - Ek_fit
rmse = np.sqrt(np.mean(residuals**2))
r2 = 1 - np.sum(residuals**2) / np.sum((Ek - np.mean(Ek))**2)


# Plot calibration (publication style: black & white, no title, no error bars)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 1.4,
    "mathtext.default": "regular",
})

fig, ax = plt.subplots(figsize=(8, 6))

ax.plot(
    tof,
    Ek,
    linestyle="none",
    marker="^",
    markersize=5.5,
    markerfacecolor="none",
    markeredgecolor="black",
    markeredgewidth=1.1,
    label="Measured data",
)

tof_smooth = np.linspace(tof.min(), tof.max(), 600)
Ek_smooth = tof_series(tof_smooth, *popt)

ax.plot(
    tof_smooth,
    Ek_smooth,
    color="black",
    lw=1.8,
    label="Calibration fit",
)

# Fit parameters, top-right corner
param_text = (
    f"$x_0$ = {x0:.2f} ns\n"
    f"$P_0$ = {P0:.3e} eV\n"
    f"$P_1$ = {P1:.3e} eV ns\n"
    f"$P_2$ = {P2:.3e} eV ns$^2$"
)
ax.text(
    0.97,
    0.95,
    param_text,
    transform=ax.transAxes,
    va="top",
    ha="right",
    fontsize=17,
    color="black",
    linespacing=1.5,
)

ax.grid(True, which="major", color="black", linewidth=0.5, alpha=0.18)
ax.set_axisbelow(True)

ax.set_xlabel("Time of flight (ns)", fontsize=18)
ax.set_ylabel("Kinetic energy $E_k$ (eV)", fontsize=18)
ax.tick_params(axis="both", which="major", labelsize=15.5, length=7, width=1.4,
               direction="in", top=True, right=True)
ax.tick_params(axis="both", which="minor", length=4, width=1.1,
               direction="in", top=True, right=True)
ax.minorticks_on()

ax.legend(loc="upper right", bbox_to_anchor=(0.97, 0.60), fontsize=16,
          frameon=False, handlelength=1.8, labelcolor="black")

fig.tight_layout()

fig.savefig(os.path.join(FIG_DIR, "calibration_Ar_curve_pub.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "calibration_Ar_curve_pub.png"), dpi=600, bbox_inches="tight")


print("=" * 70)
print("TOF → Kinetic Energy Calibration")
print("=" * 70)
print("Model:")
print("Ek = P0 + P1/(t-x0) + P2/(t-x0)^2")

for lbl, val, err in zip(
    ["x0", "P0", "P1", "P2"],
    popt,
    param_errs,
):
    print(f"  {lbl} = {val:.6e} ± {err:.6e}")

print("\nFit quality:")
print(f"  R²   = {r2:.6f}")
print(f"  RMSE = {rmse:.4f} eV")
print("=" * 70)

plt.show()
