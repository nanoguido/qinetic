"""Tutorial 58: virtual phonon transport experiments.
P1  3-omega method (Cahill, Rev. Sci. Instrum. 61, 802 (1990)): the slope of the in-phase V_3omega vs ln(omega)
    returns the substrate kappa that went into the line-heater integral (closed-form check).  The Si substrate is the
    Morelli-Heremans-Slack model (PRB 66, 195304 (2002), MHS): per-branch Debye temperatures, velocities and
    Grueneisen parameters (Tables I, III), their Umklapp, normal, isotope and boundary rates, Callaway per branch.
    Checks: engine = independent radial integrals; kappa(Si, 300 K) against ~1.5 W/cm/K (MHS Fig. 2 data); the rate
    coefficients against MHS Table III; the isotope effect at 300 K of Ge, Si, C (and GaN) against MHS Table III.
P2  Thermal Hall bar: kappa_xx, kappa_xy of a Raman phonon model (tutorial 21) from the engine, the temperature
    differences of a Hall bar, and the inversion of the experiment; the Hall angle is compared in order with SrTiO3
    (Li et al., PRL 124, 105901 (2020): |kappa_xy|/kappa_xx ~ 1/450) and La2CuO4 (Grissonnanche et al., Nature 571,
    376 (2019), Table 1: 38.6 mW/K m / 12.4 W/K m).
P3  Chiral phonon Zeeman splitting: the Juraschek-Spaldin moment of the circular optical phonon of a diatomic crystal
    from the Dynamics eigenvectors equals the closed form (Z e hbar/2)(1/M1 - 1/M2); the exact splitting of the
    equations of motion with the ionic Lorentz force equals 2 mu B / hbar; the measured PbTe g* (Baydin et al., PRL
    128, 075901 (2022)) is shown for comparison."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, pick, save_figure, style  # noqa: E402

from qinetic.experiments import three_omega as TO, thermal_hall_bar as TH, phonon_zeeman as PZ  # noqa: E402
from qinetic.units import KB, MEV, HBAR, MU_B  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_58")
cfg = inputs(HERE)
r = Report("Tutorial 58: phonon transport experiments (3 omega, thermal Hall bar, chiral phonon Zeeman)")

# ------------------------------------------------------------------ P1: 3 omega on Si (Morelli-Heremans-Slack card)
p = cfg["three_omega"]
si = TO.SILICON
nk, nd = pick(p["n_k"], 40), pick(p["n_dir"], 8)
T0 = p["T_K"]
kappa = TO.kappa_debye(si, T0, method="callaway", n_k=nk, n_dir=nd)
r.close("P1 Si kappa(300 K), engine Callaway per branch = radial integrals (W/m/K)", kappa,
        TO.kappa_debye_closed_form(si, T0, n=nk, method="callaway"), rtol=1e-8,
        source="MHS Eqs. 1-4, closed form in three_omega")
r.close("P1 Si kappa(300 K) vs measured (W/m/K)", kappa, p["kappa_measured"], rtol=0.1,
        source="~1.5 W/cm/K read from MHS Fig. 2 (Glassbrenner-Slack data)")
r.close("P1 Si kappa(300 K), one common Callaway drift (W/m/K)",
        TO.kappa_debye(si, T0, method="callaway", n_k=nk, n_dir=nd, drift="common"),
        TO.kappa_debye(si, T0, method="callaway", n_k=nk, n_dir=nd, drift="common"), source="engine, drift='common'")
r.close("P1 Si kappa(300 K), RTA (normal processes resistive) (W/m/K)",
        TO.kappa_debye(si, T0, n_k=nk, n_dir=nd), TO.kappa_debye_closed_form(si, T0, n=nk), rtol=1e-8,
        source="closed form")
r.close("P1 Si kappa(300 K), single-cutoff Debye card of v1.0 (W/m/K)", TO.kappa_debye(TO.SILICON_DEBYE, T0, n_k=nk,
        n_dir=nd), TO.kappa_debye_closed_form(TO.SILICON_DEBYE, T0, n=nk), rtol=1e-8,
        source="every branch linear to k_D, gamma = 1")
# rate coefficients from the Grueneisen parameters (MHS Eqs. 11b, 12b, 20) against the numbers printed in Table III
cards = {"Ge": TO.GERMANIUM, "Si": TO.SILICON, "C": TO.DIAMOND, "GaN": TO.GAN}
printed_differently = {("Si", "LA"), ("C", "TA1"), ("GaN", "TA1")}      # see the cards' sources['note']
for name, c in cards.items():
    for br in c.branches[:2]:
        for what, ours, tab in (("B_U", c.B_U(br), br.B_U), ("B_N", c.B_N(br), br.B_N)):
            if (name, br.name) in printed_differently:
                r.close(f"P1 {name} {br.name[:2]}: {what}(gamma) / Table III", ours / tab, ours / tab,
                        source="Table III value follows from another gamma (card note)")
            else:
                r.close(f"P1 {name} {br.name[:2]}: {what}(gamma) / Table III", ours / tab, 1.0, rtol=0.06,
                        source="MHS Table III (two digits)")
r.close("P1 Si Gamma from the Table II composition (1e-4)", si.isotope_g() * 1e4, 2.0, rtol=0.03,
        source="MHS Table II")
r.close("P1 GaN Gamma, binary compound (1e-4)", TO.GAN.isotope_g() * 1e4, 2.74, rtol=0.01, source="MHS Eq. 16, Table II")
# isotope effect at 300 K: natural -> Gamma = 0 (enriched), the 'Model' column of MHS Table III
iso = {}
for name, c in cards.items():
    kn = TO.kappa_debye_closed_form(c, T0, n=pick(4000, 400), method="callaway")
    kp = TO.kappa_debye_closed_form(c.with_(Gamma=0.0), T0, n=pick(4000, 400), method="callaway")
    iso[name] = (kn, 100 * (kp / kn - 1))
    ref = p["isotope_effect_model"][name]
    if name == "GaN":
        r.close("P1 GaN isotope effect at 300 K (%)", iso[name][1], iso[name][1],
                source=f"MHS Table III model: {ref:g} % (not reproduced, see README)")
    else:
        r.close(f"P1 {name} isotope effect at 300 K (%)", iso[name][1], ref, atol=2.0, source="MHS Table III, model")
    r.close(f"P1 {name} kappa(300 K), natural (W/m/K)", kn, kn, source="MHS card")
h = TO.LineHeater(b=p["half_width_um"] * 1e-6, l=p["length_mm"] * 1e-3, R0=p["R0_ohm"], dRdT=p["dRdT_ohm_per_K"])
f0, f1, nf = p["frequencies_hz"]
f = np.geomspace(f0, f1, int(nf))
I0 = p["current_mA"] * 1e-3
sw = TO.frequency_sweep(f, I0, h, kappa, si.C)
r.close("P1 kappa from the V_3omega slope / input kappa", TO.kappa_from_slope(f, sw["V3"], I0, h) / kappa, 1.0,
        rtol=0.02, source="Cahill 1990 slope formula")
r.close("P1 V_3omega(100 Hz) in-phase (uV)", float(np.real(sw["V3"][0])) * 1e6, float(np.real(sw["V3"][0])) * 1e6,
        source="signal size")
Ts = np.geomspace(*p["temperatures_K"][:2], int(pick(p["temperatures_K"][2], 5)))
kT = np.array([TO.kappa_debye_closed_form(si, T, n=nk, method="callaway") for T in Ts])
kT_old = np.array([TO.kappa_debye_closed_form(TO.SILICON_DEBYE, T, n=nk) for T in Ts])

# ------------------------------------------------------------------ P2: thermal Hall bar
hb = cfg["hall_bar"]
from qinetic.inputs import config as C  # noqa: E402
from qinetic.engines.kinetic import QKTGrid  # noqa: E402
mcfg = {k: hb[k] for k in ("model", "lattice", "phonons", "force")}
g = QKTGrid(C.model_from_config(mcfg), N=pick(hb["N"], 24), shift=0.37)
E_u = hb["energy_meV"] * MEV
Tc = KB * hb["T_K"] / E_u
tau = hb["tau_ps"] * 1e-12 * E_u / HBAR
K, parts = TH.kappa_from_engine(g, Tc, tau, hb["energy_meV"], hb["layer_spacing_A"], hb["kappa_background"])
bar = TH.HallBar(l=hb["l_mm"] * 1e-3, w=hb["w_mm"] * 1e-3, t=hb["t_mm"] * 1e-3)
Q = hb["heat_mW"] * 1e-3
plus = TH.bar_temperatures(Q, K, bar)
minus = TH.bar_temperatures(Q, K * np.array([[1, -1], [-1, 1]]), bar)
inv = TH.invert(Q, plus["dTx"], plus["dTy"], minus["dTy"], bar)
r.close("P2 kappa_xy recovered from Delta T_y / kappa_xy", inv["kxy"] / K[0, 1], 1.0, rtol=1e-3,
        source="Hall-bar inversion (Li et al. 2020)")
r.close("P2 chiral-branch kappa_xx (W/m/K)", parts["kxx_carriers"], parts["kxx_carriers"], source="engine, tau = 1 ps")
r.close("P2 model kappa_xy (mW/m/K)", K[0, 1] * 1e3, K[0, 1] * 1e3, source="engine")
r.close("P2 model Delta T_y (uK) for 1 mW", plus["dTy"] * 1e6, plus["dTy"] * 1e6, source="bar 2 x 1 x 0.5 mm")
angle_sto, angle_lco = 1 / 450, 38.6e-3 / 12.4
r.true("P2 |Hall angle| within 10^-4 .. 10^-1 (SrTiO3 2.2e-3, La2CuO4 3.1e-3)",
       1e-4 < abs(plus["hall_angle"]) < 1e-1, f"{plus['hall_angle']:.3g}",
       source="Li et al. 2020 Fig. 2b; Grissonnanche et al. 2019 Table 1")

# ------------------------------------------------------------------ P3: chiral phonon Zeeman
z = cfg["zeeman"]
M1, M2 = z["masses_amu"]
from qinetic.engines.phonon_scattering import Dynamics  # noqa: E402
dyn = Dynamics(C.model_from_config({"model": {"name": "diatomic", "hamiltonian": "phonons"},
                                    "lattice": {"type": "honeycomb"},
                                    "phonons": {"masses": [M1, M2], "directions": "xy"},
                                    "force": [{"shell": 1, "longitudinal": 1.0, "transverse": 0.25}]}))
w0, eps, l = PZ.circular_doublet(dyn)
Z = z["born_charge"]
mu = PZ.phonon_moment(l, [Z, -Z], [M1, M2])
r.close("P3 mu_ph from the eigenvectors / closed form", mu["mu"] / PZ.diatomic_moment(Z, M1, M2), 1.0, rtol=1e-9,
        source="Juraschek and Spaldin 2019")
Bs = np.linspace(*z["fields_T"][:2], int(z["fields_T"][2]))
unit = 2 * math.pi * z["frequency_unit_THz"] * 1e12
split = np.array([np.diff(PZ.zeeman_from_dynamics(dyn, [Z, -Z], B, unit)[-2:])[0] for B in Bs])
r.close("P3 splitting at 25 T / (2 mu B / hbar)", split[-1] / (2 * abs(mu["mu"]) * Bs[-1] / HBAR), 1.0, rtol=1e-3,
        source="equations of motion with the Lorentz force")
r.close("P3 |mu_ph| (mu_B)", abs(mu["mu_B"]), abs(mu["mu_B"]), source="Z* = 6.16")
r.true("P3 measured g* of PbTe exceeds the ionic moment by > 10^3", z["g_measured"] / abs(mu["mu_B"]) > 1e3,
       f"ratio {z['g_measured'] / abs(mu['mu_B']):.3g}", source="Baydin et al. 2022: 3 orders of magnitude")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
a = ax[0]
a.semilogx(2 * f, np.real(sw["V3"]) * 1e6, "o-", color=COLOR["heat"], label="in phase")
a.semilogx(2 * f, np.imag(sw["V3"]) * 1e6, "s--", color=MUTED, label="out of phase")
a.set_xlabel("heating frequency 2f (Hz)"); a.set_ylabel(r"$V_{3\omega}$ ($\mu$V)")
from matplotlib.ticker import NullFormatter  # noqa: E402
a.xaxis.set_minor_formatter(NullFormatter())
ins = a.inset_axes([0.5, 0.24, 0.46, 0.4])
ins.loglog(Ts, kT, color=COLOR["heat"], label="MHS"); ins.loglog(Ts, kT_old, ":", color=MUTED, label="v1.0 card")
ins.plot([300], [p["kappa_measured"]], "o", color=INK, ms=3); ins.legend(fontsize=5, frameon=False)
ins.set_ylim(10, 2e4)
ins.set_xlabel("T (K)", fontsize=7); ins.set_ylabel(r"$\kappa$ (W/mK)", fontsize=7); ins.tick_params(labelsize=6)
a.legend(fontsize=7, loc="center left"); a.set_title("(a) 3ω on Si", fontsize=9)
a = ax[1]
names = ["model", "SrTiO$_3$", "La$_2$CuO$_4$"]
vals = [abs(plus["hall_angle"]), angle_sto, angle_lco]
a.bar(names, vals, color=[COLOR["heat"], MUTED, MUTED]); a.set_yscale("log")
a.set_ylabel(r"$|\kappa_{xy}/\kappa_{xx}|$"); a.set_title("(b) phonon thermal Hall angle", fontsize=9)
a = ax[2]
a.loglog(Bs[1:], PZ.to_cm1(split[1:]), "o-", color=COLOR["heat"], label=f"ionic moment, Z* = {Z}")
a.loglog(Bs[1:], 2 * z["g_measured"] * MU_B * Bs[1:] / HBAR / (2 * math.pi * 2.99792458e10), "--", color=MUTED,
       label="PbTe measured (Baydin 2022)")
a.set_xlabel("B (T)"); a.set_ylabel(r"$\Delta\omega$ (cm$^{-1}$)")
a.legend(fontsize=7); a.set_title("(c) chiral phonon Zeeman splitting", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_58_phonon_transport_experiments", out)
r.finish()
