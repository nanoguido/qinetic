"""Tutorial 42: spin pumping into Pt and inverse spin Hall detection, ferromagnets and antiferromagnets
(qinetic.experiments.spin_pumping).  Checks:
  * Py|Pt with the data of Mosendz et al., PRL 104, 046601 (2010) (Table I, 4 GHz, h_rf = 4.5 Oe, Delta H = 16.9 Oe):
    pumped current (Tserkovnyak, Brataas and Bauer 2002) -> ISHE voltage through the Pt strip of the package equals
    their Eq. 10; the exact elliptical precession of the driven film (linearized LLG) equals Ando et al.'s closed form;
    its ratio to the circular-cone estimate is w (H + 4 pi M) / (gamma (2H + 4 pi M)^2); Gilbert damping enhancement
    and its inversion from the linewidth;
  * a dipolar ferromagnetic film (qinetic.models.dipolar, YIG): the k = 0 magnon follows Kittel, its precession
    ellipse sqrt(h / (h + w_M)), and the pumped spin per magnon is 2 w / S whatever the ellipticity;
  * the antiferromagnet of input.toml (MnF2 stand-in): k = 0 modes at w_0 -+ gamma B (Keffer and Kittel 1952),
    w_0 = 261 GHz = the measured 8.7 cm^-1 of MnF2 (Johnson and Nethercot 1959); sublattice cones against the classical
    two-sublattice LLG; the two modes pump opposite spins, each (w_E + w_A)/w_0 = 5.7 times a ferromagnet per magnon
    (Cheng, Xiao, Niu and Brataas, PRL 113, 057601 (2014)).
Writes docs/images/tutorial_42_spin_pumping.png."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style  # noqa: E402

from qinetic.experiments import spin_pumping as SP                # noqa: E402
from qinetic.experiments.nonlocal_pt import PtContact             # noqa: E402
from qinetic.inputs import config as C                            # noqa: E402
from qinetic.models import dipolar as DP                          # noqa: E402
from qinetic.units import HBAR, HPLANCK                           # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 42: spin pumping and inverse spin Hall effect, ferromagnet and antiferromagnet")

# ------------------------------------------------------------------------------------------------ 1. Py|Pt
fourpiM = 4 * math.pi * 852.0                 # G (M_s = 852 G, Mosendz et al.)
f, h_rf, dH = 4e9, 4.5, 16.9                  # Hz, Oe, Oe (half width of Py|Pt)
w = 2 * math.pi * f
g_r = 2.1e19                                  # m^-2
pt = PtContact(thickness=15e-9, sigma_e=2.42e6, theta=0.0067, lambda_s=10e-9, length=1e-3)   # Table I; 1 mm strip
gam = SP.GAMMA_E
H_r = SP.kittel_field(w, fourpiM)
alpha = gam * dH / w                          # Delta H = alpha w / gamma (half width)
cone = h_rf / dH                              # Mosendz et al.: theta = h_rf / Delta H at resonance
js_c = SP.pumped_current(w, g_r, cone=cone)
V = SP.ishe_voltage(js_c, pt)
r.close("Py|Pt: V_ISHE from j_s and the Pt strip (uV per mm)", V * 1e6,
        SP.mosendz_voltage(0.0067, g_r, 1e-3, 10e-9, w, 2.42e6, 15e-9, cone) * 1e6, rtol=1e-12,
        source="Mosendz et al. Eq. 10")
p = SP.driven_film_precession(w, H_r, fourpiM, h_rf, alpha)
js_e = HBAR * g_r / (4 * math.pi) * p["cross"]
r.close("Py|Pt: j_s of the driven LLG film (J/m^2)", js_e, SP.ando_spin_current(w, fourpiM, h_rf, alpha, g_r),
        rtol=1e-4, source="Ando et al. 2011 (O(alpha^2))")
r.close("  elliptical / circular-cone estimate", js_e / js_c,
        w * (H_r + fourpiM) / (gam * (2 * H_r + fourpiM) ** 2) * cone ** 2 / math.sin(cone) ** 2,
        rtol=1e-4, source="w (H + 4piM) / gamma (2H + 4piM)^2 x cone^2 / sin^2 cone")
Ms = 852e3                                    # A/m
da = SP.gilbert_enhancement(g_r, Ms, 15e-9)
dHp = da * w / gam
r.close("Py(15 nm)|Pt: Delta alpha -> linewidth -> g_r", SP.mixing_conductance_from_linewidth(12.9 + dHp, 12.9, f, Ms,
                                                                                             15e-9), g_r, rtol=1e-12,
        source="TBB 2002; Mosendz Eq. 5")

# ------------------------------------------------------------------------------------------------ 2. dipolar FM film
n_mag = 1e-4                                  # magnons per cell in the k = 0 mode
fil = {}
for d in (40e-9, 80e-9):
    pf = DP.yig_film(d, 1000.0, cell=4)
    mf = DP.film_ferromagnet(pf["L"], pf["S"], pf["J"], B=pf["h"], Ed=pf["Ed"])
    pr = SP.precession_from_mode(mf, n_mag, axis=(1, 0, 0))
    Z = pr["Z"]                               # layer-resolved precession (the surface layers differ by O(1))
    ell = math.sqrt(np.sum(abs(Z[:, 2]) ** 2) / np.sum(abs(Z[:, 1]) ** 2))
    fil[pf["L"]] = dict(p=pf, w=pr["omega"], ell=ell, cross=pr["cross"])
L1, L2 = sorted(fil)
pf = fil[L1]["p"]
kit = DP.kittel(pf["h"], pf["wM"], (0, 1, 0))
r.close(f"YIG film, k = 0 magnon (GHz), L = {L1}, {L2} -> 1/L = 0", 2 * fil[L2]["w"] - fil[L1]["w"], kit, rtol=1e-4,
        source="Kittel sqrt(h (h + w_M))")
r.close("  precession ellipse |m_z|/|m_y| (rms over layers, 1/L -> 0)", 2 * fil[L2]["ell"] - fil[L1]["ell"],
        math.sqrt(pf["h"] / (pf["h"] + pf["wM"])), rtol=1e-3, source="sqrt(h / (h + w_M))")
r.close("  pumped spin per magnon, sum over layers / (2 w n / S)", -np.sum(fil[L1]["cross"]) * pf["S"] /
        (2 * fil[L1]["w"] * n_mag), 1.0, rtol=1e-9, source="u^2 - v^2 = 1")

# ------------------------------------------------------------------------------------------------ 3. antiferromagnet
cfg = inputs(HERE)
S = cfg["model"]["S"]
JS = cfg["interaction"][0]["J"] * S
wE, wA, Bz = 4 * JS, -cfg["anisotropy"]["K"] * (2 * S - 1), cfg["field"]["Bz"]
afm = C.model_from_config(cfg)
lo, hi = SP.keffer_kittel(wE, wA, Bz)
p0 = SP.precession_from_mode(afm, n_mag, band=0, S=S)            # spin +1 mode (w_0 - B)
p1 = SP.precession_from_mode(afm, n_mag, band=1, S=S)            # spin -1 mode (w_0 + B)
r.close("AFM k = 0 modes: lower (GHz)", p0["omega"], lo, rtol=1e-10, source="Keffer-Kittel w_0 - gamma B")
r.close("AFM k = 0 modes: upper (GHz)", p1["omega"], hi, rtol=1e-10, source="w_0 + gamma B")
w0 = 0.5 * (p0["omega"] + p1["omega"])
r.close("MnF2 antiferromagnetic resonance w_0 (GHz)", w0, 8.7 * 29.9792458, rtol=1e-2,
        source="8.7 cm^-1, Johnson and Nethercot 1959")
# classical two-sublattice LLG, transverse a+ (up sublattice) and b+ (down): mode e^{-iwt}
Mc = np.array([[-(wE + wA + Bz), -wE], [wE, wE + wA - Bz]])
wc, vc = np.linalg.eig(Mc)
j = int(np.argmin(abs(wc - p0["omega"])))
ratio_cl = abs(vc[1, j] / vc[0, j]) ** 2
r.close("  lower mode: cone^2 down / up sublattice", p0["cross"][1] / p0["cross"][0], ratio_cl, rtol=1e-9,
        source="classical LLG, (w_E + w_A + w_0)^2 / w_E^2")
enh = SP.afm_pumping_enhancement(wE, wA)
r.close("  pumped spin per magnon / ferromagnet (u^2 + v^2)", np.mean(p0["cross"]) * S / (p0["omega"] * n_mag), enh,
        rtol=1e-9, source="Cheng et al.: (w_E + w_A) / w_0")
r.true("  the two modes pump opposite spins", np.mean(p0["cross"]) > 0 > np.mean(p1["cross"]),
       f"{np.mean(p0['cross']):+.3g}, {np.mean(p1['cross']):+.3g}", source="spin +1 / -1 magnons")
E_J = HPLANCK * 1e9                                              # energy unit: h x 1 GHz
js_afm = SP.pumping_from_mode(afm, n_mag, g_r, E_J, band=0, S=S)
V_afm = SP.ishe_voltage(js_afm, pt)
r.true("  ISHE voltage of the lower mode (uV per mm)", V_afm > 0, f"{V_afm * 1e6:.3g} for {n_mag} magnons per cell",
       source="sign of the spin +1 mode")

# ------------------------------------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(12.0, 3.6))
a = ax[0]
Hs = np.linspace(H_r - 6 * dH, H_r + 6 * dH, 241)
Vs = [SP.ishe_voltage(HBAR * g_r / (4 * math.pi) * SP.driven_film_precession(w, H, fourpiM, h_rf, alpha)["cross"], pt)
      for H in Hs]
a.plot(Hs, np.array(Vs) * 1e6, color=COLOR["spin"], label="driven LLG (Kittel ellipse)")
a.axhline(V * 1e6, color=MUTED, ls="--", lw=1, label="circular cone h/ΔH at resonance")
a.set_xlabel("H (Oe)"); a.set_ylabel(r"$V_{\rm ISHE}$ (µV per mm)"); a.legend(fontsize=7)
a.set_title("Py|Pt, 4 GHz (Mosendz et al. 2010)", fontsize=9)
a = ax[1]
Bs = np.linspace(0, 0.95 * w0, 60)
a.plot(Bs, w0 - Bs, color=COLOR["spin"], label=r"spin $+1$ mode")
a.plot(Bs, w0 + Bs, color=COLOR["heat"], label=r"spin $-1$ mode")
for Bv in (0.0, Bz, 120.0, 240.0):
    c2 = dict(cfg, field={"Bz": float(Bv)})
    m2 = C.model_from_config(c2)
    q0 = SP.precession_from_mode(m2, n_mag, band=0, S=S)["omega"]
    q1 = SP.precession_from_mode(m2, n_mag, band=1, S=S)["omega"]
    a.plot([Bv, Bv], [q0, q1], "o", color=INK, ms=3)
a.plot([], [], "o", color=INK, ms=3, label="LSWT (input.toml)")
a.set_xlabel(r"$\gamma B$ (GHz)"); a.set_ylabel("ω/2π (GHz)"); a.legend(fontsize=7)
a.set_title("MnF$_2$ stand-in: Keffer–Kittel modes", fontsize=9)
a = ax[2]
Bp = np.linspace(0.05, 0.95, 10) * w0                             # B > 0: the two modes are split (spin +-1)
jp = [SP.pumping_from_mode(C.model_from_config(dict(cfg, field={"Bz": float(Bv)})), n_mag, g_r, E_J, band=0, S=S)
      for Bv in Bp]
jm = [SP.pumping_from_mode(C.model_from_config(dict(cfg, field={"Bz": float(Bv)})), n_mag, g_r, E_J, band=1, S=S)
      for Bv in Bp]
jfm = [HBAR * g_r / (4 * math.pi) * 2 * (w0 - Bv) * 2 * math.pi * 1e9 * (n_mag / 2) / S for Bv in Bp]
a.plot(Bp, np.array(jp) * 1e9, "o-", color=COLOR["spin"], ms=3, label=r"AFM, spin $+1$ mode")
a.plot(Bp, np.array(jm) * 1e9, "s-", color=COLOR["heat"], ms=3, label=r"AFM, spin $-1$ mode")
a.plot(Bp, np.array(jfm) * 1e9, "--", color=MUTED, label="ferromagnet, same ω and magnons per spin")
a.axhline(0, color=MUTED, lw=0.6)
a.set_xlabel(r"$\gamma B$ (GHz)"); a.set_ylabel(r"$j_s$ (nJ/m$^2$)")
a.set_title(rf"pumped spin current, $10^{{-4}}$ magnons/cell (×{enh:.1f})", fontsize=9); a.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_42_spin_pumping", out)
r.finish()
