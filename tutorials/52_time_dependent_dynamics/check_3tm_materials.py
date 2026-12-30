"""Tutorial 52, materials section: ultrafast demagnetization of Ni, Co, Fe and Gd with literature parameters
(qinetic.engines.demagnetization).

  7. Microscopic three-temperature model (M3TM; B. Koopmans et al., Nat. Mater. 9, 259 (2010)) with the material
     tables of demagnetization.MATERIALS.  All parameters are INPUTS from the literature (sources printed below);
     the only quantity that is not is the Fe spin-flip probability, which is implied by its tabulated R.  The pump
     is described by the absorbed energy density, chosen (an input of this check, not a fit) so that electrons and
     phonons equilibrate 100 K above the start temperature (80 K for Gd).
       a. The spin-S ladder rates reduce to Koopmans' S = 1/2 equation, and the Weiss magnetization is stationary.
       b. R formula R = 8 a_sf g_ep k_B T_C^2 V_at / (mu_at E_D^2): the g_ep implied by the tabulated R against the
          tabulated g_ep (Ni, Co, Gd).
       c. Koopmans' classification: Ni and Co (295 K) are type I (minimum within ~ the electron-phonon time), Gd
          (120 K, S = 7/2) is type II (a fast first step and a slow second step over tens of ps).
       d. Ni at a higher start temperature (T. Roth et al., PRX 2, 021006 (2012): at 3.5 mJ/cm^2 the quench grows
          and the dynamics slows from 300 K to 480 K, where two steps of ~0.2 ps and ~4 ps appear): with Koopmans'
          inputs the larger, slower quench is reproduced but not the second step; the refined M3TM (C_e(T_e) and
          g_ep(T_e) of Lin, Zhigilei and Celli, PRB 77, 075133 (2008), Roth's a_sf = 0.08) gives the second step at
          480 K and one step at 300 K.
       e. Beaurepaire's 3TM of Ni with the paper's parameters (E. Beaurepaire et al., PRL 76, 4250 (1996): 22 nm
          film, T_e max 675 K, minimum of the magnetization after ~2 ps): the 2 ps lies between a constant small
          C_s and the Weiss C_s(T_s) of the Ni atoms; the constant C_s implied by 2 ps is printed (not a measurement).
       f. Electron-phonon coupling: Allen's G = 3 hbar gamma lambda<omega^2> / (pi k_B) (P. B. Allen, PRL 59, 1460
          (1987)) in SI = time_dependent.allen_coupling (the formula the Holstein collision operator of check.py
          reproduces), and the lambda<omega^2> (and Debye-model lambda) implied by each tabulated g_ep.
Writes docs/images/tutorial_52_3tm_materials.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import demagnetization as DM             # noqa: E402
from qinetic.engines import time_dependent as TD              # noqa: E402

out = results_folder("tutorial_52")
t0 = time.time()
r = Report("Tutorial 52 (materials): M3TM and 3TM of Ni, Co, Fe and Gd with literature parameters")
KOOP = "Koopmans et al., Nat. Mater. 9, 259 (2010)"


def stamp(what):
    print(f"[{time.time() - t0:7.1f} s] {what}", flush=True)


# ====================================================================== inputs
print("\nInputs (literature; 'implied' = derived from the other inputs, not fitted to data here)")
print(f"{'':3} {'T_C':>6} {'mu_at':>6} {'a_sf':>6} {'S':>4} {'gamma_e':>8} {'C_p':>8} {'g_ep':>8} {'T_D':>5} "
      f"{'V_at':>9} {'R':>7}")
for name in ("Ni", "Co", "Fe", "Gd"):
    m = DM.material(name)
    print(f"{name:3} {m.T_C:6.0f} {m.mu_at:6.2f} {m.a_sf:6.3f} {m.S:4.1f} {m.gamma_e:8.0f} {m.C_p:8.2e} "
          f"{m.g_ep:8.2e} {m.T_D:5.0f} {m.V_at:9.3e} {m.R_ps():7.3f}" + ("  (a_sf implied)" if m.fitted else ""))
print("units: K, mu_B, -, -, J m^-3 K^-2, J m^-3 K^-1, W m^-3 K^-1, K, m^3, ps^-1")
for name in ("Ni", "Co", "Fe", "Gd"):
    for k, v in DM.material(name).sources.items():
        print(f"  {name} {k}: {v}")

# ====================================================================== a. spin-S ladder = Koopmans
dev = 0.0
for (m, Te, Tp) in ((0.9, 400.0, 350.0), (0.5, 1500.0, 600.0), (0.2, 300.0, 900.0)):
    f = DM.level_populations(m, 0.5, 627.0)
    dm = DM._levels(0.5) @ DM.spin_rates(f, 0.5, 627.0, 17.2, Te, Tp) / 0.5
    dev = max(dev, abs(dm / TD.m3tm_rate(m, Te, Tp, 17.2, 627.0) - 1))
r.close("S = 1/2 ladder rates / Koopmans dm/dt = R m (T_p/T_C)(1 - m coth(m T_C/T_e)) - 1", dev, 0.0, atol=1e-12,
        source=KOOP)
st = 0.0
for S in (0.5, 3.5):
    for T in (120.0, 250.0):
        mw = float(DM.weiss_m(T, 297.0, S)[0])
        st = max(st, float(np.max(np.abs(DM.spin_rates(DM.level_populations(mw, S, 297.0), S, 297.0, 1.0, T, T)))))
r.close("Weiss m(T) stationary under the ladder rates at T_e = T_p = T (S = 1/2, 7/2), max |df/dt| (ps^-1)", st, 0.0,
        atol=1e-11, source="detailed balance")

# ====================================================================== b. R formula and g_ep
for name, tol in (("Ni", 0.25), ("Co", 0.25), ("Gd", 0.5)):
    m = DM.material(name)
    r.close(f"{name}: g_ep implied by R through the R formula / tabulated g_ep", m.implied_g_ep() / m.g_ep, 1.0,
            rtol=tol, source=f"{KOOP}: R = 8 a_sf g_ep k_B T_C^2 V_at/(mu_at E_D^2)")
fe = DM.material("Fe")
print(f"\nFe: implied a_sf = {fe.a_sf:.4f} (Griepe and Atxitia, arXiv:2210.15269: 0.07 from their M3TM fit; ab initio "
      "0.04-0.07)")

# ====================================================================== c. type I and type II
fig = {}
traces = {}
for name, T0, dT in (("Ni", 295.0, 100.0), ("Co", 295.0, 100.0), ("Fe", 295.0, 100.0), ("Gd", 120.0, 80.0)):
    m = DM.material(name)
    t = np.r_[np.linspace(-0.3, 3.0, 1321), np.linspace(3.02, 30.0, 900), np.linspace(30.2, 300.0, 600)]
    E = DM.equilibrium_energy(m, T0, T0 + dT)
    tr = DM.m3tm(m, t, E, 0.05, T0=T0)
    feat = DM.demag_features(tr["t"], tr["m"])
    typ = DM.koopmans_type(feat, m.tau_E(T0))
    traces[name] = dict(tr=tr, feat=feat, typ=typ, E=E, T0=T0)
    print(f"{name}: E = {E:.3e} J/m^3 ({E * 20e-9 * 0.1:.2f} mJ/cm^2 absorbed in 20 nm), T_e max = "
          f"{tr['Te'].max():.0f} K, m_min/m0 = {feat['m_min']:.3f} at {feat['t_min']:.3f} ps, tau_E(T0) = "
          f"{m.tau_E(T0):.3f} ps, type {typ}")
    stamp(name)
r.equal("Ni (295 K): Koopmans type", traces["Ni"]["typ"], "I", source=KOOP)
r.equal("Co (295 K): Koopmans type", traces["Co"]["typ"], "I", source=KOOP)
r.equal("Gd (120 K, S = 7/2): Koopmans type", traces["Gd"]["typ"], "II", source=KOOP)
r.true("Ni, Co: magnetization minimum within 1 ps (sub-ps demagnetization of 3d ferromagnets)",
       max(traces["Ni"]["feat"]["t_min"], traces["Co"]["feat"]["t_min"]) < 1.0,
       f"{traces['Ni']['feat']['t_min']:.2f}, {traces['Co']['feat']['t_min']:.2f} ps", source=KOOP)
fg = DM.two_step_fit(traces["Gd"]["tr"]["t"], traces["Gd"]["tr"]["m"])
print(f"Gd two-step fit: A1 = {fg['A1']:.3f}, tau1 = {fg['tau1']:.2f} ps; A2 = {fg['A2']:.3f}, tau2 = "
      f"{fg['tau2']:.1f} ps")
r.true("Gd: two time scales, tau2 / tau1 > 10 and tau2 > 10 ps (slow second step)",
       fg["tau2"] / fg["tau1"] > 10 and fg["tau2"] > 10, f"tau1 = {fg['tau1']:.2f} ps, tau2 = {fg['tau2']:.1f} ps",
       source=KOOP)

# ====================================================================== d. Ni at 300 K and 480 K
ni = DM.material("Ni")
E_roth = DM.equilibrium_energy(ni, 300.0, 400.0)
roth = {}
t_r = np.r_[np.linspace(-0.3, 3.0, 1321), np.linspace(3.02, 30.0, 900)]
for T0 in (300.0, 480.0):
    tr = DM.m3tm(ni, t_r, E_roth, 0.05, T0=T0)
    feat = DM.demag_features(tr["t"], tr["m"])
    roth[T0] = dict(tr=tr, feat=feat)
    print(f"Ni T0 = {T0:.0f} K (Koopmans inputs): m_min/m0 = {feat['m_min']:.3f} at {feat['t_min']:.2f} ps")
r.true("Ni: larger quench at 480 K than at 300 K (same absorbed energy)",
       roth[480.0]["feat"]["m_min"] < roth[300.0]["feat"]["m_min"],
       f"{roth[300.0]['feat']['m_min']:.2f} -> {roth[480.0]['feat']['m_min']:.2f}",
       source="Roth et al., PRX 2, 021006 (2012)")
r.true("Ni: slower demagnetization at 480 K (later minimum)",
       roth[480.0]["feat"]["t_min"] > roth[300.0]["feat"]["t_min"],
       f"{roth[300.0]['feat']['t_min']:.2f} -> {roth[480.0]['feat']['t_min']:.2f} ps",
       source="Roth et al., PRX 2, 021006 (2012)")
# refined M3TM in the spirit of Roth et al.: temperature-dependent C_e(T_e) (Roth: measured, Meschter et al.; here the
# DFT tables of Lin, Zhigilei and Celli, PRB 77, 075133 (2008)), g_ep(T_e) of the same tables, and Roth's fitted
# a_sf = 0.08 (inputs; R rescaled as R a_sf g_ep(T_e) / (a_sf g_ep)_Koopmans).  Same absorbed energy (100 K heating
# with these C_e, C_p).
from scipy.integrate import quad  # noqa: E402
Ce_lin, G_lin = DM.lin2008_table("Ni", "Ce"), DM.lin2008_table("Ni", "G")
E_ref = quad(Ce_lin, 300.0, 400.0)[0] + ni.C_p * 100.0
VAR = {"Koopmans": dict(), "C_e, G (Lin)": dict(Ce=Ce_lin, g_ep=G_lin),
       "C_e, G (Lin) + a_sf 0.08": dict(Ce=Ce_lin, g_ep=G_lin, a_sf=0.08),
       "  + spin energy": dict(Ce=Ce_lin, g_ep=G_lin, a_sf=0.08, spin_heat=True)}
ref = {}
print("Ni, M3TM variants (same absorbed energy): m/m0 at 0.2, 0.5, 1 and 4 ps; minimum")
for name, kw in VAR.items():
    for T0 in (300.0, 480.0):
        tr = DM.m3tm(ni, t_r, E_roth if name == "Koopmans" else E_ref, 0.05, T0=T0, **kw)
        q = tr["m"] / tr["m"][0]
        ft = DM.demag_features(tr["t"], tr["m"])
        ref[name, T0] = dict(tr=tr, q=q, feat=ft, at=lambda x, q=q, tt=tr["t"]: float(np.interp(x, tt, q)))
        a_ = ref[name, T0]["at"]
        print(f"  {name:26s} {T0:4.0f} K: {a_(0.2):.3f} {a_(0.5):.3f} {a_(1.0):.3f} {a_(4.0):.3f}   "
              f"min {ft['m_min']:.3f} at {ft['t_min']:.2f} ps")
rf = ref["C_e, G (Lin) + a_sf 0.08", 480.0]
slow = (rf["at"](0.5) - rf["feat"]["m_min"]) / (1 - rf["feat"]["m_min"])
r.true("refined M3TM, Ni at 480 K: fast first step, then a slow second step to a minimum after a few ps",
       rf["feat"]["t_min"] > 2.0 and slow > 0.25 and ref["Koopmans", 480.0]["feat"]["t_min"] < 0.5,
       f"minimum at {rf['feat']['t_min']:.1f} ps, {slow:.0%} of the quench after 0.5 ps (Koopmans inputs: "
       f"{ref['Koopmans', 480.0]['feat']['t_min']:.2f} ps)", source="Roth et al. 2012: ~0.2 ps + ~4 ps at 480 K")
r.true("  same inputs at 300 K: one step, minimum within ~1 ps, then recovery",
       ref["C_e, G (Lin) + a_sf 0.08", 300.0]["feat"]["t_min"] < 1.5
       and ref["C_e, G (Lin) + a_sf 0.08", 300.0]["at"](10.0) > ref["C_e, G (Lin) + a_sf 0.08", 300.0]["feat"]["m_min"],
       f"minimum at {ref['C_e, G (Lin) + a_sf 0.08', 300.0]['feat']['t_min']:.2f} ps",
       source="Roth et al. 2012: type I at 300 K")
print("  (with the spin energy paid by the electrons the quench is smaller and the second step weaker: printed only)")
stamp("Roth")

# ====================================================================== e. Beaurepaire's 3TM
# the paper's parameters (inputs): C_e = gamma_e T_e (6e3 J m^-3 K^-2), C_l 2.2e6 J m^-3 K^-1, G_el 8e17, G_es 6e17,
# G_sl 3e16 W m^-3 K^-1; the absorbed energy is set by the measured T_e maximum (675 K), as in the paper.  Their C_s(T_s)
# (measured specific heat minus the linear parts) is not tabulated: Weiss C_s(T_s) of the Ni atoms (an assumption) or
# a constant (the one implied by the 2 ps is printed)
B = DM.BEAUREPAIRE_NI
tb = np.r_[np.linspace(-0.5, 5.0, 1101), np.linspace(5.02, 20.0, 750)]
bea = {"weiss": DM.beaurepaire_3tm(tb, "weiss"), "constant": DM.beaurepaire_3tm(tb, "constant")}
from scipy.optimize import brentq  # noqa: E402


def _t_peak(Cs):
    P = dict(B)
    P["C_s"] = Cs
    return DM.beaurepaire_3tm(tb, "constant", params=P)["features"]["t_Ts_max"]


Cs_2ps = brentq(lambda c: _t_peak(c) - B["t_min_ps"], 2e5, 1e6, xtol=1e3)
P2 = dict(B)
P2["C_s"] = Cs_2ps
bea["implied"] = DM.beaurepaire_3tm(tb, "constant", params=P2)
print("Beaurepaire 3TM (paper parameters, T_e max = 675 K): T_s max, time of the T_s max (= magnetization minimum)")
for k, lab in (("weiss", "C_s Weiss (Ni atoms)"), ("constant", f"C_s = {B['C_s']:.0e} (constant)"),
               ("implied", f"C_s = {Cs_2ps:.2e} (implied by 2 ps)")):
    fb = bea[k]["features"]
    print(f"  {lab:32s} T_s max {fb['Ts_max']:5.0f} K at {fb['t_Ts_max']:.2f} ps, m_min {fb['m_min']:.3f}, "
          f"T_e(20 ps) {fb['Te_end']:.0f} K")
print(f"  experiment: T_s max ~{B['Ts_max']:.0f} K at ~{B['t_min_ps']:g} ps, plateau ~{B['Te_plateau']:.0f} K")
fw, fc = bea["weiss"]["features"], bea["constant"]["features"]
r.true("Beaurepaire's 3TM: the measured ~2 ps lies between a constant small C_s and the Weiss C_s(T_s)",
       fc["t_Ts_max"] < B["t_min_ps"] < fw["t_Ts_max"],
       f"{fc['t_Ts_max']:.2f} ps < 2 ps < {fw['t_Ts_max']:.2f} ps; constant C_s for 2 ps: {Cs_2ps:.1e} J m^-3 K^-1",
       source="Beaurepaire et al., PRL 76, 4250 (1996)")
r.close("  late electron temperature (20 ps, Weiss C_s) / measured plateau", fw["Te_end"] / B["Te_plateau"], 1.0,
        rtol=0.1, source="Beaurepaire et al. 1996: ~550 K")
stamp("Beaurepaire")

# ====================================================================== f. electron-phonon coupling
# Allen in SI = Allen in reduced units: G = pi N_F lambda<w^2> with gamma = pi^2 k_B^2 N_F / 3 (hbar = 1 -> hbar w)
gam, lw2 = 1000.0, 50.0                                      # J m^-3 K^-2, meV^2
NF = 3 * gam / (np.pi ** 2 * DM.KB ** 2)                     # states J^-1 m^-3
G_red = TD.allen_coupling(NF, lw2 * DM.MEV ** 2) * DM.KB / DM.HBAR   # pi N_F (hbar w)^2 k_B / hbar
r.close("Allen G(SI, demagnetization.allen_g) / time_dependent.allen_coupling (k_B, hbar restored)",
        DM.allen_g(gam, lw2) / G_red, 1.0, rtol=1e-12, source="Allen, PRL 59, 1460 (1987)")
print("\nlambda<omega^2> implied by g_ep (Allen) and the Debye-model mass enhancement "
      "lambda = 2 lambda<w^2>/(k_B T_D)^2:")
eph = {}
for name in ("Ni", "Co", "Fe", "Gd"):
    m = DM.material(name)
    lw = m.g_ep / DM.allen_g(m.gamma_e, 1.0)
    lam = lw / DM.debye_lambda_omega2(1.0, m.T_D)
    eph[name] = (lw, lam)
    print(f"  {name}: lambda<w^2> = {lw:7.1f} meV^2, lambda (Debye) = {lam:.2f}")
r.true("implied mass enhancement lambda of Ni and Co between 0.1 and 2 (metals)",
       all(0.1 < eph[n][1] < 2 for n in ("Ni", "Co")), f"{eph['Ni'][1]:.2f}, {eph['Co'][1]:.2f}",
       source="Allen 1987; Debye a^2F")
stamp("e-ph")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
f, ax = plt.subplots(2, 2, figsize=(10, 7.2))
blues = {"Ni": COLOR["spin"], "Co": "#5b8fd6", "Fe": "#9bbbe8", "Gd": COLOR["spin"]}
a = ax[0, 0]
for name, ls in (("Ni", "-"), ("Co", "--"), ("Fe", ":")):
    d = traces[name]["tr"]
    a.plot(d["t"], d["m"] / d["m0"], ls, color=blues[name], label=f"{name} (295 K)")
a.set_xlim(-0.2, 3.0)
a.set_xlabel("t (ps)")
a.set_ylabel(r"$m/m_0$")
a.set_title("(a) type I: Ni, Co, Fe (M3TM, literature inputs)", fontsize=9)
a.legend(fontsize=7)
a = ax[0, 1]
d = traces["Gd"]["tr"]
sel = d["t"] > 0.01
a.semilogx(d["t"][sel], d["m"][sel] / d["m0"], color=COLOR["spin"], label="Gd (120 K, S = 7/2)")
tt = d["t"][sel]
a.semilogx(tt, 1 - fg["A1"] * (1 - np.exp(-tt / fg["tau1"])) - fg["A2"] * (1 - np.exp(-tt / fg["tau2"])), "--",
           color=MUTED, label=rf"two-step fit $\tau_1$={fg['tau1']:.1f}, $\tau_2$={fg['tau2']:.0f} ps")
a2 = a.twinx()
a2.semilogx(tt, d["Te"][sel], color=COLOR["heat"], lw=0.8)
a2.semilogx(tt, d["Tp"][sel], ":", color=COLOR["heat"], lw=0.8)
a2.set_ylabel(r"$T_e$, $T_p$ (K)", color=COLOR["heat"])
a.set_xlabel("t (ps)")
a.set_ylabel(r"$m/m_0$")
a.set_title("(b) type II: Gd, two steps", fontsize=9)
a.legend(fontsize=7, loc="lower left")
a = ax[1, 0]
for T0, ls in ((300.0, "-"), (480.0, "--")):
    d = roth[T0]["tr"]
    a.plot(d["t"], d["m"] / d["m0"], ls, color=MUTED, lw=1.0, label=f"Koopmans inputs, $T_0$ = {T0:.0f} K")
    d = ref["C_e, G (Lin) + a_sf 0.08", T0]
    a.plot(d["tr"]["t"], d["q"], ls, color=COLOR["spin"], label=rf"refined ($C_e$, $G$ of Lin; $a_{{sf}}$ = 0.08), {T0:.0f} K")
a.set_xlim(-0.2, 10.0)
a.set_xlabel("t (ps)")
a.set_ylabel(r"$m/m_0$")
a.set_title("(c) Ni at 300 K and 480 K, same absorbed energy (cf. Roth et al. 2012)", fontsize=9)
a.legend(fontsize=6.5)
a = ax[1, 1]
for k, ls, lab in (("weiss", "-", "Weiss $C_s(T_s)$"), ("implied", "--", rf"$C_s$ = {Cs_2ps:.1e} (2 ps)"),
                   ("constant", ":", rf"$C_s$ = {B['C_s']:.0e}")):
    a.plot(tb, bea[k]["m"], ls, color=COLOR["spin"], label=f"3TM, {lab}")
a.axvline(B["t_min_ps"], color=MUTED, lw=0.8, label="experiment: minimum ~2 ps")
a2 = a.twinx()
a2.plot(tb, bea["weiss"]["Te"], color=COLOR["heat"], lw=0.8)
a2.plot(tb, bea["weiss"]["Ts"], ":", color=COLOR["heat"], lw=0.8)
a2.set_ylabel(r"$T_e$, $T_s$ (K, Weiss $C_s$)", color=COLOR["heat"])
a.set_xlim(-0.2, 8.0)
a.set_xlabel("t (ps)")
a.set_ylabel(r"$m/m_0$")
a.set_title("(d) Ni: Beaurepaire's 3TM (paper parameters)", fontsize=9)
a.legend(fontsize=6.5, loc="lower right")
f.tight_layout()
save_figure(f, "tutorial_52_3tm_materials", out)
stamp("figure")
r.finish()
