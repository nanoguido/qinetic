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
          and the dynamics slows from 300 K to 480 K, where two steps of ~0.2 ps and ~4 ps appear): the larger,
          slower quench is reproduced; the slow second step is not (Roth et al. needed a refined M3TM; printed).
       e. Beaurepaire's 3TM of Ni (E. Beaurepaire et al., PRL 76, 4250 (1996): 22 nm film, 60 fs pulses, minimum of
          the magnetization after ~2 ps) with its couplings G_el, G_es, G_sl: slower than the M3TM, but with the
          accessible heat capacities the minimum comes at 0.2-0.5 ps, not 2 ps (printed, not checked).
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
for T0 in (300.0, 480.0):
    t = np.r_[np.linspace(-0.3, 3.0, 1321), np.linspace(3.02, 30.0, 900)]
    tr = DM.m3tm(ni, t, E_roth, 0.05, T0=T0)
    feat = DM.demag_features(tr["t"], tr["m"])
    roth[T0] = dict(tr=tr, feat=feat)
    print(f"Ni T0 = {T0:.0f} K: m_min/m0 = {feat['m_min']:.3f} at {feat['t_min']:.2f} ps")
q480 = roth[480.0]["tr"]["m"] / roth[480.0]["tr"]["m0"]
i10 = int(np.searchsorted(roth[480.0]["tr"]["t"], 10.0))
print(f"Ni 480 K: m/m0 at 10 ps = {q480[i10]:.3f} > m_min/m0 = {roth[480.0]['feat']['m_min']:.3f}: recovery, no slow "
      "second step with these inputs (Roth et al. observe ~0.2 ps + ~4 ps with their refined M3TM: spin specific heat, "
      "C_e of Meschter et al.)")
r.true("Ni: larger quench at 480 K than at 300 K (same absorbed energy)",
       roth[480.0]["feat"]["m_min"] < roth[300.0]["feat"]["m_min"],
       f"{roth[300.0]['feat']['m_min']:.2f} -> {roth[480.0]['feat']['m_min']:.2f}",
       source="Roth et al., PRX 2, 021006 (2012)")
r.true("Ni: slower demagnetization at 480 K (later minimum)",
       roth[480.0]["feat"]["t_min"] > roth[300.0]["feat"]["t_min"],
       f"{roth[300.0]['feat']['t_min']:.2f} -> {roth[480.0]['feat']['t_min']:.2f} ps",
       source="Roth et al., PRX 2, 021006 (2012)")
stamp("Roth")

# ====================================================================== e. Beaurepaire's 3TM
B = DM.BEAUREPAIRE_NI
tb = np.r_[np.linspace(-0.3, 5.0, 1061), np.linspace(5.02, 20.0, 750)]
T0b = 300.0
m0b = float(DM.weiss_m(T0b, ni.T_C)[0])
bea = {}
for dT in (50.0, 100.0, 150.0):
    Eb = DM.equilibrium_energy(ni, T0b, T0b + dT) + B["C_s"] * dT
    s3 = DM.three_temperature_si(tb, ni.gamma_e, B["C_s"], ni.C_p, B["G_el"], B["G_es"], B["G_sl"], Eb, B["fwhm_ps"],
                                 T0=T0b)
    m3 = DM.weiss_m(s3["Ts"], ni.T_C) / m0b
    mk = DM.m3tm(ni, tb, Eb, B["fwhm_ps"], T0=T0b)
    bea[dT] = dict(s3=s3, m3=m3, mk=mk, f3=DM.demag_features(tb, m3), fk=DM.demag_features(mk["t"], mk["m"]))
    print(f"Beaurepaire 3TM, dT = {dT:.0f} K: m_min = {bea[dT]['f3']['m_min']:.3f} at {bea[dT]['f3']['t_min']:.2f} ps"
          f";  M3TM (Koopmans): m_min = {bea[dT]['fk']['m_min']:.3f} at {bea[dT]['fk']['t_min']:.2f} ps")
tmins = [bea[d]["f3"]["t_min"] for d in bea]
print(f"Beaurepaire experiment: minimum after ~{B['t_min_ps']:g} ps.  3TM with these inputs: {min(tmins):.2f}-"
      f"{max(tmins):.2f} ps; the spin bath equilibrates in C_s/G_es = {B['C_s'] / B['G_es'] / DM.PS:.2f} ps, "
      "so no electron "
      "heat capacity brings the minimum to 2 ps (gamma_e up to 1e4 J m^-3 K^-2 gives < 1 ps): Beaurepaire's own C_s, "
      "C_e, C_l (not accessible here) are needed for that comparison.")
r.true("M3TM with Koopmans' Ni parameters demagnetizes faster than the 3TM (t_min, every excitation)",
       all(bea[d]["fk"]["t_min"] < bea[d]["f3"]["t_min"] for d in bea),
       ", ".join(f"{bea[d]['fk']['t_min']:.2f}" for d in bea) + " ps", source=KOOP)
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
    a.plot(d["t"], d["m"] / d["m0"], ls, color=COLOR["spin"], label=f"Ni, $T_0$ = {T0:.0f} K")
a.set_xlim(-0.2, 15.0)
a.set_xlabel("t (ps)")
a.set_ylabel(r"$m/m_0$")
a.set_title("(c) Ni at 300 K and 480 K, same absorbed energy (cf. Roth et al. 2012)", fontsize=9)
a.legend(fontsize=7)
a = ax[1, 1]
d = bea[100.0]
a.plot(tb, d["m3"], color=COLOR["spin"], label="3TM (Beaurepaire couplings)")
a.plot(d["mk"]["t"], d["mk"]["m"] / d["mk"]["m0"], "--", color=COLOR["spin"], label="M3TM (Koopmans)")
a.axvline(B["t_min_ps"], color=MUTED, lw=0.8, label="experiment: minimum ~2 ps")
a2 = a.twinx()
a2.plot(tb, d["s3"]["Te"], color=COLOR["heat"], lw=0.8, label=r"$T_e$")
a2.plot(tb, d["s3"]["Ts"], ":", color=COLOR["heat"], lw=0.8, label=r"$T_s$")
a2.set_ylabel("T (K)", color=COLOR["heat"])
a.set_xlim(-0.2, 8.0)
a.set_xlabel("t (ps)")
a.set_ylabel(r"$m/m_0$")
a.set_title("(d) Ni: Beaurepaire's 3TM vs the M3TM", fontsize=9)
a.legend(fontsize=7, loc="lower right")
f.tight_layout()
save_figure(f, "tutorial_52_3tm_materials", out)
stamp("figure")
r.finish()
