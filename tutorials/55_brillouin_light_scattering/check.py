"""Tutorial 55: Brillouin light scattering (BLS) by magnons with qinetic.experiments.bls.  Checks:
  * momentum transfer of backscattering, q = (4 pi / lambda) sin theta (532 nm, 45 deg; Demokritov, Hillebrands and
    Slavin, Phys. Rep. 348, 441 (2001));
  * the Damon-Eshbach line of a 50 nm YIG film (layers L = 10 and 20 of models.dipolar.yig_film, extrapolated in 1/L
    as in tutorial 41) against the lowest mode of Kalinikos and Slavin, J. Phys. C 19, 7013 (1986), Eq. 45, and the
    exchange-free formula of Damon and Eshbach, J. Phys. Chem. Solids 19, 308 (1961);
  * detailed balance: anti-Stokes / Stokes = exp(-h f / k_B T) for uniform optical weight and a one-component
    magneto-optical vector (the bulk-like part);
  * magneto-optical (circular) selection: with linear + quadratic coupling (Wettling, Cottam and Sandercock, J. Phys.
    C 8, 211 (1975)) and circular precession, I_AS / I_S = e^{-hf/kT} |c.e^-|^2 / |c.e^+|^2 (closed form below);
  * Damon-Eshbach surface asymmetry with an optical decay length of 20 nm: Stokes (mode at +q) and anti-Stokes (mode
    at -q) differ, and q -> -q exchanges them exactly (Camley, Grunberg and Mayr, PRB 26, 2609 (1982)); the
    asymmetry grows with q d (the surface localization e^{-qz}).
Writes docs/images/tutorial_55_bls.png."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style, pick  # noqa: E402

from qinetic.experiments import bls as BL                         # noqa: E402
from qinetic.experiments import neutron as NE                     # noqa: E402
from qinetic.inputs import config as C                            # noqa: E402
from qinetic.models import dipolar as DP                          # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 55: Brillouin light scattering by the magnons of a YIG film")
cfg = inputs(HERE)
film = cfg["film"]
d_m, H_Oe = film["thickness_nm"] * 1e-9, film["field_Oe"]
LAMBDA_NM, THETA, T_K, DELTA_NM = 532.0, 45.0, 300.0, 20.0

# ------------------------------------------------------------------ 1. geometry
q_si = BL.bls_wavevector(THETA, LAMBDA_NM)
r.close("q = (4 pi/lambda) sin theta (rad/cm)", q_si * 1e-2, 4 * math.pi / 532e-7 * math.sin(math.pi / 4), rtol=1e-12,
        source="backscattering, 532 nm, 45 deg")


# ------------------------------------------------------------------ 2. Damon-Eshbach line
def build(cell):
    p = DP.yig_film(d_m, H_Oe, cell=cell)
    return p, DP.film_ferromagnet(p["L"], p["S"], p["J"], B=p["h"], Ed=p["Ed"])


films = [build(c) for c in film["cells"]]
T = BL.kelvin_to_model(T_K)
c_polar = np.array([0.0, 0.0, 1.0])                         # polar Kerr: out-of-plane fluctuation only


def de_line(p, m, qd, delta=np.inf, sign=1.0):
    q = np.array([0.0, sign * qd / p["d"]])                 # k along y, perpendicular to M along x
    return BL.line_weights(m, q, c_polar, T, delta=delta if np.isinf(delta) else delta / (p["l"] * 1e9))


qd = q_si * d_m
lines = [de_line(p, m, qd) for p, m in films]
f_DE = 2 * lines[1][0] - lines[0][0]                        # 1/L extrapolation
p1 = films[0][0]
h, wM, wex_d = p1["h"], p1["wM"], p1["wex"] / p1["d"] ** 2
r.close(f"Damon-Eshbach line at q d = {qd:.3f} (GHz)", f_DE, float(DP.kalinikos_slavin(qd, 1.0, h, wM, wex_d,
        phi=math.pi / 2)), rtol=2e-2, source="Kalinikos-Slavin Eq. 45 (n = 0)")
r.close("  vs Damon-Eshbach (no exchange) (GHz)", f_DE, float(DP.damon_eshbach(qd, 1.0, h, wM)), rtol=0.1,
        source="DE 1961; exchange raises it")

# ------------------------------------------------------------------ 3. detailed balance
pL, mL = films[-1]
E, IS, IAS = de_line(pL, mL, qd)
r.close("I_AS / I_S, uniform depth", IAS / IS, math.exp(-E / T), rtol=1e-8, source="exp(-h f / k_B T)")

# ------------------------------------------------------------------ 4. circular selection (one layer: circular modes)
layer = C.model_from_config(cfg)
qv = np.array([0.0, qd / films[0][0]["d"]])
c_mix = BL.optical_vector([1, 0, 0], [0, 1, 0], [1, 0, 0], K=1.0, G=0.5)    # E_in || M, E_out in plane: -i K z + G y
u = NE.spin_vertices(layer, qv[None])[0]                     # rows 0: e^+ (creation), 1: e^- (annihilation)
ratio = abs(np.dot(c_mix, u[1])) ** 2 / abs(np.dot(c_mix, u[0])) ** 2
E1, S1, A1 = BL.line_weights(layer, qv, c_mix, T)
r.close("I_AS / I_S, linear + quadratic MO (layer)", A1 / S1, math.exp(-E1 / T) * ratio, rtol=1e-8,
        source="e^{-hf/kT} |c.e^-|^2/|c.e^+|^2")
r.true("  quadratic term makes the lines asymmetric", abs(ratio - 1) > 0.05, f"|c.e^-|^2/|c.e^+|^2 = {ratio:.3f}",
       source="Wettling, Cottam, Sandercock 1975")

# ------------------------------------------------------------------ 5. surface asymmetry
def asymmetry(x, sign=1.0):
    """R = e^{hf/kT} I_AS / I_S: the Stokes / anti-Stokes asymmetry with the thermal factor removed."""
    E, S, A = de_line(pL, mL, x, DELTA_NM, sign)
    return A / S * math.exp(E / T)


R_p, R_m = asymmetry(qd), asymmetry(qd, -1.0)
r.close("R(q) R(-q), R = e^{hf/kT} I_AS/I_S (delta = 20 nm)", R_p * R_m, 1.0, rtol=1e-8,
        source="q -> -q swaps the surfaces")
r.true("  R(q) != 1: surface modes", abs(math.log(R_p)) > 0.02, f"R = {R_p:.3f}", source="Camley et al. 1982")
asym = []
for dn in (200.0, 50.0, 20.0, 5.0):                         # optical decay length (nm)
    E_, S_, A_ = de_line(pL, mL, qd, dn)
    asym.append(abs(math.log(A_ / S_ * math.exp(E_ / T))))
r.true("  |ln R| grows as the optical depth shrinks (200, 50, 20, 5 nm)", all(np.diff(asym) > 0),
       ", ".join(f"{a:.3f}" for a in asym), source="surface probe of a localized mode")

# ------------------------------------------------------------------ figure: spectra
plt, COLOR, INK, MUTED = style()
f = np.linspace(-12, 12, pick(2401, 601))
qy = np.array([0.0, qd / pL["d"]])
fw = 0.15                                                    # GHz, magnon linewidth + interferometer
Iu = BL.bls_spectrum(mL, qy, f, c_polar, T, fwhm=fw)
Is = BL.bls_spectrum(mL, qy, f, c_polar, T, delta=DELTA_NM / (pL["l"] * 1e9), fwhm=fw)
qs = np.linspace(0.05, 2.0, pick(25, 8))
fs = [de_line(pL, mL, x)[0] for x in qs]
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
ax[0].plot(f, Iu / Iu.max(), color=COLOR["spin"], label="uniform depth")
ax[0].plot(f, Is / Is.max(), color=COLOR["light"], label=f"optical depth {DELTA_NM:g} nm")
ax[0].set(xlabel="frequency shift (GHz)", ylabel="BLS intensity (norm.)",
          title=f"(a) Stokes (f > 0) / anti-Stokes, q d = {qd:.2f}")
ax[0].legend(fontsize=7)
ax[1].plot(qs, fs, "o", color=COLOR["spin"], ms=3, label=f"lattice, L = {pL['L']}")
ax[1].plot(qs, DP.kalinikos_slavin(qs, 1.0, h, wM, wex_d, phi=math.pi / 2), color=MUTED, label="Kalinikos–Slavin")
ax[1].plot(qs, DP.damon_eshbach(qs, 1.0, h, wM), "--", color=MUTED, label="Damon–Eshbach")
ax[1].axvline(qd, color=COLOR["light"], lw=0.8)
ax[1].set(xlabel=r"$q d$", ylabel="f (GHz)", title="(b) Damon–Eshbach dispersion")
ax[1].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_55_bls", out)
r.finish()
