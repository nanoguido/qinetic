"""Tutorial 56: virtual EELS of a 2D electron gas with qinetic.experiments.eels.  Checks:
  * the band of input.toml: m* = (hbar^2/2m_e)/(t a^2), E_F and the density n = k_F^2 / 2 pi;
  * the closed-form 2D Lindhard function (Stern, PRL 18, 546 (1967)) against the independent quadrature of
    engines.bethe_salpeter.ElectronGas2D, and its static value -m/pi;
  * the RPA plasmon against ElectronGas2D.plasmon and the long-wavelength law omega_p = sqrt(2 pi n e^2 q/(eps m))
    (Stern 1967);
  * the f-sum rule of the loss function, int omega (-Im 1/eps) d omega = (pi/2) omega_p(q)^2 (Pines and Nozieres
    1966), with the plasmon pole and without it;
  * Landau damping: the momentum q_c where the plasmon enters the particle-hole continuum against the closed form
    1 = (2 m e^2 / eps q)[sqrt(2x + x^2)/x - 1], x = q/k_F (Re chi0 at the upper edge, written below).
No published EELS dispersion is compared here (see the README).  Writes docs/images/tutorial_56_eels.png."""
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style, pick  # noqa: E402

from qinetic.engines import bethe_salpeter as BS                  # noqa: E402
from qinetic.experiments import eels as EE                        # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 56: virtual EELS, plasmon and Landau damping of a 2D electron gas")
cfg = inputs(HERE)
HBAR2_2ME = 3.80998212
EPS_B = 12.9                                    # GaAs background dielectric constant

# ------------------------------------------------------------------ 1. the band of input.toml
t = -cfg["hopping"][0]["bonds"][0][4]
a = cfg["lattice"]["a1"][0]
mass = HBAR2_2ME / (t * a * a)
E_F = cfg["model"]["mu"] + 4 * t
n_cm2 = E_F * mass / HBAR2_2ME / (2 * math.pi) * 1e16
r.close("m* (m_e)", mass, 0.067, rtol=1e-4, source="GaAs conduction band")
r.close("n (cm^-2)", n_cm2, 3.0e11, rtol=1e-4, source="n = m* E_F / (pi hbar^2)")
gas = EE.Gas2D.lab(n_cm2, mass, EPS_B)
r.close("E_F (meV) from Gas2D.lab", gas.kF ** 2 / (2 * gas.m) * EE.HARTREE_MEV, 1e3 * E_F, rtol=1e-6,
        source="input.toml")
kF, m = gas.kF, gas.m

# ------------------------------------------------------------------ 2. Lindhard function
ref = BS.ElectronGas2D(m=m, kF=kF, eps=EPS_B, nr=pick(240, 120), nphi=pick(288, 144))
q = 0.3 * kF
for f in (1.5, 3.0):
    w = f * gas.continuum(q)[1]
    r.close(f"Re chi0(0.3 k_F, {f:g} x edge) / N0", float(np.real(gas.chi0(q, w))) / (m / math.pi),
            float(np.real(ref.chi0(q, w)[0])) / (m / math.pi), rtol=pick(1e-6, 1e-5),
            source="quadrature (ElectronGas2D)")
r.close("chi0(q < 2k_F, 0) / N0", float(np.real(gas.chi0(0.7 * kF, 0.0))) / (m / math.pi), -1.0, rtol=1e-6,
        source="Stern 1967")

# ------------------------------------------------------------------ 3. plasmon
w_pl, Z = gas.plasmon(0.1 * kF)
r.close("plasmon at 0.1 k_F (meV)", w_pl * EE.HARTREE_MEV, ref.plasmon(0.1 * kF) * EE.HARTREE_MEV,
        rtol=pick(1e-6, 1e-5), source="ElectronGas2D.plasmon")
qs = 1e-3 * kF
r.close("plasmon at 1e-3 k_F / sqrt(2 pi n q / eps m)", gas.plasmon(qs)[0] / gas.omega_p(qs), 1.0, rtol=5e-3,
        source="Stern 1967 (small q)")

# ------------------------------------------------------------------ 4. f-sum rule
for x in (0.1, 0.5, 2.5):
    s, fs = gas.fsum(x * kF)
    r.close(f"f-sum at q = {x:g} k_F (pole: {'yes' if not np.isnan(gas.plasmon(x * kF)[0]) else 'no'})", s / fs, 1.0,
            rtol=1e-6, source="(pi/2) omega_p(q)^2")


# ------------------------------------------------------------------ 5. Landau damping threshold
def edge_condition(x):
    """v_q Re chi0 - 1 at the upper continuum edge (nu_- = 1, nu_+ = 1 + x): (2m/eps q)[sqrt(2x+x^2)/x - 1] - 1."""
    return 2 * m / (EPS_B * x * kF) * (math.sqrt(2 * x + x * x) / x - 1) - 1


x_c = brentq(edge_condition, 1e-3, 50.0, xtol=1e-14)
has = lambda x: not np.isnan(gas.plasmon(x * kF)[0])
lo, hi = 1e-3, 50.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if has(mid) else (lo, mid)
r.close("q_c / k_F: plasmon enters the continuum", 0.5 * (lo + hi), x_c, rtol=1e-4,
        source="closed form below (plasmon() tests 1e-12 above the square-root edge)")

# ------------------------------------------------------------------ figure: EELS map (lab units)
plt, COLOR, INK, MUTED = style()
qq = np.linspace(0.02, 1.6 * x_c, pick(240, 60)) * kF
top = 1.3 * max(gas.continuum(qq[-1])[1], gas.plasmon(qq[0])[0], float(gas.omega_p(qq[-1])))
ww = np.linspace(1e-4 * top, top, pick(500, 120))
L = gas.eels_map(qq, ww, dE=0.03 * top, gamma=0.02 * top)
qA, wM = EE.Gas2D.to_lab(qq, ww)
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3))
ax[0].pcolormesh(1e3 * qA, wM, L.T, shading="auto", cmap="Greens", vmax=np.percentile(L, 99))
lo_e = [gas.continuum(x)[0] for x in qq]; hi_e = [gas.continuum(x)[1] for x in qq]
ax[0].plot(1e3 * qA, np.array(lo_e) * EE.HARTREE_MEV, color=MUTED, lw=0.8)
ax[0].plot(1e3 * qA, np.array(hi_e) * EE.HARTREE_MEV, color=MUTED, lw=0.8, label="particle-hole continuum")
ax[0].plot(1e3 * qA, gas.omega_p(qq) * EE.HARTREE_MEV, "--", color=COLOR["heat"], lw=1,
           label=r"$\sqrt{2\pi n q/\epsilon m}$")
ax[0].set(ylim=(0, wM[-1]), xlabel=r"$q$ (10$^{-3}$/Å)", ylabel="energy loss (meV)", title="(a) EELS map, GaAs 2DEG")
ax[0].legend(fontsize=7, loc="upper left")
for x, col in ((0.2, COLOR["spin"]), (1.2 * x_c, COLOR["light"])):
    wl = np.linspace(1e-4, 1.5 * max(gas.continuum(x * kF)[1], float(gas.omega_p(x * kF))), 600)
    ax[1].plot(wl * EE.HARTREE_MEV, gas.eels_map([x * kF], wl, gamma=0.02 * wl[-1])[0], color=col,
               label=f"q = {x:.2f} k_F")
ax[1].set(xlabel="energy loss (meV)", ylabel=r"$-$Im 1/$\epsilon$", title="(b) plasmon and Landau damping")
ax[1].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_56_eels", out)
r.finish()
