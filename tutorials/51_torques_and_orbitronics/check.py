"""Tutorial 51: spin-orbit torques, orbital Hall effect and orbital pumping (qinetic.engines.torques,
qinetic.experiments.orbital_pumping).  Checks:
  1. spin-orbit torques of the 2D Rashba ferromagnet (continuum, m = z, E = x, electrons, hbar = e = 1):
     Boltzmann (field-like) spin density = the Boltzmann limit of Manchon and Zhang, PRB 78, 212405 (2008);
     intrinsic (damping-like) = the interband formula of Kurebayashi et al., Nat. Nanotech. 9, 211 (2014), whose
     torque tends to e alpha m / 2 pi independent of Delta; Delta = 0: Edelstein, Solid State Commun. 73, 233 (1990);
     intrinsic spin Hall conductivity e / 8 pi (Sinova et al., PRL 92, 126603 (2004)); orbital Edelstein effect of
     the L = 1 orbital Rashba model (same closed form with sigma -> L); the lattice model of input.toml: field-like
     only from the Boltzmann part, damping-like only from the intrinsic part, Gamma-broadened Kubo (Li et al.,
     PRB 91, 134402 (2015)) -> clean limit, and the continuum closed forms at low filling;
  2. orbital Hall effect of the s+p simple-cubic model of Go, Jo, Kim and Lee, PRL 121, 086602 (2018): OHC and SHC
     vs Fermi energy against their Fig. 3 (digitized; ratios and positions, which do not depend on the lattice
     constant, which the paper does not give); OHE without SOC, SHE from L -> S;
  3. orbital pumping (Keller et al., Nano Lett. 25, 13462 (2025)): the sign of the pumping voltage of Nb/Ni,
     Nb/FeCoB, Pt/Ni, Pt/FeCoB, the exact angular separation of pumping and rectification, the Ni-thickness trend.
Writes docs/images/tutorial_51_torques_orbitronics.png."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style, pick  # noqa: E402

from qinetic.engines import torques as TQ                          # noqa: E402
from qinetic.experiments import orbital_pumping as OP              # noqa: E402
from qinetic.experiments import spin_pumping as SP                 # noqa: E402
from qinetic.inputs import config as C                             # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 51: spin-orbit torques, orbital Hall effect, orbital pumping")
OPS = {"sx": TQ.PAULI[0], "sy": TQ.PAULI[1], "sz": TQ.PAULI[2]}
T_SMEAR = 0.004

# ================================================================================ 1. spin-orbit torques
alpha, Delta = 0.3, 0.5                                   # continuum: k^2 + alpha (s x k)_z + Delta s.z (m_e = 1/2)
rfm = TQ.rashba_ferromagnet(alpha, Delta)


def continuum(EF, model=rfm, ops=OPS, a=alpha, D=Delta):
    kF = TQ.rashba_closed_forms(a, max(D, 1e-12), EF)["k_minus"]
    return TQ.response(model, TQ.polar_grid(kF + 0.6, pick(12000, 1500), 16), ops, EF, T_SMEAR, (1, 0))


EF0 = 2.0
cf = TQ.rashba_closed_forms(alpha, Delta, EF0)
R = continuum(EF0)
r.close("Rashba FM: Boltzmann d<sigma_y> / tau (field-like)", R["sy"]["boltzmann_per_tau"], cf["sigma_y_boltzmann"],
        rtol=1e-4, source="Manchon & Zhang 2008, Boltzmann limit")
r.close("Rashba FM: intrinsic d<sigma_x> (damping-like)", R["sx"]["intrinsic"], cf["sigma_x_intrinsic"], rtol=1e-4,
        source="Kurebayashi et al. 2014, interband")
r.true("  no Boltzmann sigma_x, no intrinsic sigma_y (m = z)",
       abs(R["sx"]["boltzmann_per_tau"]) < 1e-12 and abs(R["sy"]["intrinsic"]) < 1e-12)
EFg = 0.3                                                  # only the lower band at the Fermi level
cfg_ = TQ.rashba_closed_forms(alpha, Delta, EFg)
Rg = continuum(EFg)
r.close(f"  E_F = {EFg} (upper band empty): intrinsic d<sigma_x>", Rg["sx"]["intrinsic"], cfg_["sigma_x_intrinsic"],
        rtol=1e-4, source="same, b(k_+) -> Delta")
D_big = 4.0
cfb = TQ.rashba_closed_forms(0.1, D_big, D_big + 1.0)
Rb = continuum(D_big + 1.0, TQ.rashba_ferromagnet(0.1, D_big), a=0.1, D=D_big)
r.close(f"  Delta = {D_big} >> alpha k_F: torque Delta d<sigma_x> / (e alpha m / 2pi)",
        -D_big * Rb["sx"]["intrinsic"] / (0.1 * 0.5 / (2 * math.pi)), 1.0, rtol=5e-3,
        source="Kurebayashi et al.: independent of Delta")
R0 = continuum(EF0, TQ.rashba_ferromagnet(alpha, 0.0), dict(OPS, js=("current", TQ.PAULI[2] / 2, 1)), D=0.0)
r.close("Delta = 0: Edelstein d<sigma_y> / tau", R0["sy"]["boltzmann_per_tau"], -0.5 * alpha / (2 * math.pi),
        rtol=1e-4, source="Edelstein 1990: -e m alpha / 2 pi")
r.close("  intrinsic spin Hall conductivity (e/8pi)", R0["js"]["intrinsic"] * 8 * math.pi, 1.0, rtol=1e-6,
        source="Sinova et al. 2004")
Lp = TQ.p_matrices()
Ro = continuum(EF0, TQ.orbital_rashba(alpha), {"Ly": Lp[1]}, D=0.0)
r.close("orbital Rashba (L = 1): orbital Edelstein d<L_y> / tau", Ro["Ly"]["boltzmann_per_tau"],
        -0.5 * alpha / (2 * math.pi), rtol=1e-4, source="same closed form, sigma -> L")

# the lattice model of input.toml
cfg = inputs(HERE)
lat_model = TQ.from_quadratic(C.model_from_config(cfg))
t_hop, lam = 1.0, 0.3
make = lambda m: TQ.rashba_lattice(t_hop, lam, Delta, m)
kk = np.random.default_rng(0).uniform(-np.pi, np.pi, (40, 2))
r.true("input.toml model = rashba_lattice(t = 1, lam = 0.3, Delta = 0.5) - mu",
       np.allclose(lat_model.H(kk), make((0, 0, 1)).H(kk) - cfg["model"]["mu"] * np.eye(2), atol=1e-12))
mu_l = cfg["model"]["mu"]
gl = TQ.bz_grid(make((0, 0, 1)), pick(300, 60))
tq = TQ.spin_orbit_torque(make, (0, 0, 1), gl, mu_l, 0.01, Delta)
fl_b, dl_b = TQ.torque_components(tq["boltzmann"], (0, 0, 1))
fl_i, dl_i = TQ.torque_components(tq["intrinsic"], (0, 0, 1))
r.true(f"lattice, mu = {mu_l}: FL only from Boltzmann, DL only intrinsic",
       abs(dl_b) < 1e-10 * abs(fl_b) and abs(fl_i) < 1e-10 * abs(dl_i), f"tau_FL/tau = {fl_b:.4g}, tau_DL = {dl_i:.4g}")
G = 0.01
tg = TQ.spin_orbit_torque(make, (0, 0, 1), gl, mu_l, 0.0, Delta, gamma=G)
r.close(f"  Gamma = {G}: broadened interband DL / clean intrinsic", TQ.torque_components(tg["intrinsic"],
                                                                                         (0, 0, 1))[1] / dl_i, 1.0,
        rtol=2e-3, source="Li et al. 2015, O(Gamma^2)")
# low filling: the lattice tends to the continuum (mass 1/2t, alpha = lam, energies from -4t)
mu_low, Tl = -4.3, 0.02
gl2 = TQ.bz_grid(make((0, 0, 1)), pick(700, 100))
tql = TQ.spin_orbit_torque(make, (0, 0, 1), gl2, mu_low, Tl, Delta)
cfl = TQ.rashba_closed_forms(lam, Delta, mu_low + 4 * t_hop, mass=1 / (2 * t_hop))
r.close(f"  mu = {mu_low}: lattice tau_DL / continuum closed form",
        TQ.torque_components(tql["intrinsic"], (0, 0, 1))[1] / (-Delta * cfl["sigma_x_intrinsic"]), 1.0, rtol=0.05,
        source="lattice corrections O(k_F^2 a^2)")
r.close(f"  mu = {mu_low}: lattice tau_FL / continuum closed form",
        TQ.torque_components(tql["boltzmann"], (0, 0, 1))[0] / (-Delta * cfl["sigma_y_boltzmann"]), 1.0, rtol=0.05,
        source="lattice corrections O(k_F^2 a^2)")

# curves for the figure: continuum torques vs E_F
EFs = np.linspace(-0.4, 3.0, pick(18, 4))
EFc = np.linspace(-0.45, 3.0, 300)
tfl_num = [-Delta * continuum(e)["sy"]["boltzmann_per_tau"] for e in EFs]
tdl_num = [-Delta * continuum(e)["sx"]["intrinsic"] for e in EFs]
tfl_cf = [-Delta * TQ.rashba_closed_forms(alpha, Delta, e)["sigma_y_boltzmann"] for e in EFc]
tdl_cf = [-Delta * TQ.rashba_closed_forms(alpha, Delta, e)["sigma_x_intrinsic"] for e in EFc]

# ================================================================================ 2. orbital Hall effect
# Go et al. 2018, Fig. 3 (gamma_sp = 0.5 eV, alpha_so = 0.1 eV), digitized, units 10^3 (hbar/2|e|)(Ohm cm)^-1.
# Their Eq. 2 is our intrinsic formula with the opposite overall sign (e -> -|e|): GO_SIGN converts.
GO_SIGN = -1.0
GO = dict(oh_peak=2.25, oh_peak_E=-1.10, oh_zero=0.45, sh_zero=-0.22, sh_m10=-0.68, sh_p03=0.28,
          oh_ratio_soc=2.28 / 1.80, sh_over_oh=0.35 / 1.80)
Lop, Sop = TQ.p_orbital_operators(), TQ.spin_operators(4)
hops = {"OH": ("current", Lop[2], 1), "SH": ("current", Sop[2], 1)}
mus = np.round(np.arange(-2.0, 1.0001, 0.05), 3)
Tgo, Ngo = 0.01, pick(60, 16)
go = {}
for aso in (0.1, 0.0):
    mod = TQ.go2018_sp_cubic(alpha_so=aso)
    g = TQ.bz_grid(mod, Ngo)
    D = TQ.band_quantities(mod, g, hops, (1, 0, 0))
    Rm = TQ.response(mod, g, hops, mus, Tgo, (1, 0, 0), data=D)
    R7 = TQ.response(mod, g, hops, -0.7, Tgo, (1, 0, 0), data=D)
    go[aso] = dict(OH=GO_SIGN * Rm["OH"]["intrinsic"], SH=GO_SIGN * Rm["SH"]["intrinsic"],
                   OH7=GO_SIGN * R7["OH"]["intrinsic"], SH7=GO_SIGN * R7["SH"]["intrinsic"],
                   rho7=TQ.density(mod, g, -0.7, Tgo), mu25=TQ.chemical_potential(mod, g, 2.5, Tgo))


def zero_crossing(x, y, lo, hi):
    s = np.nonzero((x[:-1] >= lo) & (x[1:] <= hi) & (np.sign(y[:-1]) != np.sign(y[1:])))[0][0]
    return x[s] - y[s] * (x[s + 1] - x[s]) / (y[s + 1] - y[s])


o, s = go[0.1]["OH"], go[0.1]["SH"]
ip = int(np.argmax(o))
peak = o[ip]
r.close("Go et al.: E_F of the OHC maximum (eV)", mus[ip], GO["oh_peak_E"], atol=0.1, rtol=0,
        source="Fig. 3(a), digitized")
r.close("  E_F where the OHC changes sign (eV)", zero_crossing(mus, o, 0.0, 0.8), GO["oh_zero"], atol=0.1, rtol=0,
        source="Fig. 3(a)")
r.close("  E_F where the SHC changes sign (eV)", zero_crossing(mus, s, -0.5, 0.0), GO["sh_zero"], atol=0.1, rtol=0,
        source="Fig. 3(b)")
r.close("  SHC(-1.0 eV) / OHC maximum", s[np.argmin(abs(mus + 1.0))] / peak, GO["sh_m10"] / GO["oh_peak"], rtol=0.15,
        source="Fig. 3(a,b), digitized")
r.close("  SHC(+0.3 eV) / OHC maximum", s[np.argmin(abs(mus - 0.3))] / peak, GO["sh_p03"] / GO["oh_peak"], rtol=0.2,
        source="Fig. 3(a,b), digitized")
r.close("  OHC(alpha_so = 0) / OHC(0.1), E_F = -0.7 eV", go[0.0]["OH7"] / go[0.1]["OH7"], GO["oh_ratio_soc"],
        rtol=0.15, source="Fig. 3(c), rho = 2.5")
r.close("  |SHC / OHC|, alpha_so = 0.1, E_F = -0.7 eV", abs(go[0.1]["SH7"] / go[0.1]["OH7"]), GO["sh_over_oh"],
        rtol=0.15, source="Fig. 3(c) inset")
r.true("  OHC without SOC, SHC = 0 without SOC", abs(go[0.0]["OH7"]) > 0.1 and np.max(abs(go[0.0]["SH"])) < 1e-12,
       f"OHC = {go[0.0]['OH7']:.3g}")
a_impl = 2 * TQ.hall_units_si(peak, 1.0) / (GO["oh_peak"] * 1e3)        # (hbar/2e) units: value = 2 sigma e/hbar
print(f"\nGo model: OHC peak {peak:.4f} (code units, a = 1) = {GO['oh_peak']}e3 (hbar/2|e|)(Ohm cm)^-1 for a = "
      f"{a_impl * 1e10:.2f} A; electrons per cell at E_F = -0.7 eV: {go[0.1]['rho7']:.3f} (paper: rho = 2.5 at about "
      f"-0.7 eV; here rho = 2.5 at {go[0.1]['mu25']:.3f} eV)")

# importer hook: the same curve as a table (as from Wannier / OrbiTrans), back to Hall angles
hall = OP.HallConductivities(TQ.hall_units_si(s, a_impl), TQ.hall_units_si(o, a_impl), mus,
                             source="Go et al. model, engines.torques")
th_s, th_o = hall.angles(1e6, E=mus[ip])
r.close("  importer: theta_OH = (2e/hbar) sigma_OH / sigma_xx", th_o,
        2 * TQ.hall_units_si(peak, a_impl) * 100 / 1e6, rtol=1e-9, source="definition")

# ================================================================================ 3. orbital pumping
# Inputs: Nb, Pt from Morota et al., PRB 83, 174405 (2011) (sigma, theta_SH, lambda_s); eta_L(Ni) = 0.15, eta_L(Fe)
# = 0.05 from Go et al., PRB 111, L140409 (2025) (FeCoB: the Fe value as an upper bound); g_r, damping, AMR and
# the rf drive are typical values (inputs, not fitted to the paper); theta_OH of the metals is the one free
# parameter: the sign pattern of Keller et al. fixes it to a window (sign_reversal_window).
ni = OP.Ferromagnet("Ni", 6.0e3, 4.8e5, 0.03, 5.0e6, 10e-9, 0.02, 0.15, 5e-9, 2e19)
fecob = OP.Ferromagnet("FeCoB", 1.5e4, 1.2e6, 0.006, 6.7e5, 8e-9, 0.002, 0.05, 5e-9, 2e19)
nb0 = OP.NormalMetal("Nb", 1.1e6, 4e-9, -0.0087, 5.9e-9, 0.0, 5e-9)
lo, hi = OP.sign_reversal_window(nb0, OP.orbital_ratio(ni), OP.orbital_ratio(fecob))
theta_OH = math.sqrt(lo * hi)
nb = OP.NormalMetal("Nb", 1.1e6, 4e-9, -0.0087, 5.9e-9, theta_OH, 5e-9)
pt = OP.NormalMetal("Pt", 8.1e6, 4e-9, 0.021, 11e-9, theta_OH, 5e-9)
print(f"theta_OH window from the sign pattern: {lo:.3f} .. {hi:.3f}; used {theta_OH:.3f} (Nb and Pt)")
drive = dict(f=8e9, h_op=5.0, I_nl=1e-3 * np.exp(0.5j), I_st=0.5e-3)         # inputs (V ~ h_op^2)
phis = np.deg2rad(np.arange(0, 360, 10) + 5.0)
res = {}
for m in (nb, pt):
    for f_ in (ni, fecob):
        st = OP.Stack(m, f_, **drive)
        sim = OP.simulate(st, phis)
        res[(m.name, f_.name)] = dict(st=st, sim=sim, sep=OP.separate(sim), own=OP.separate(sim, "pump"))
sign = lambda key: "+" if res[key]["sep"]["decomposition"]["pump"] > 0 else "-"
for key, exp in ((("Pt", "Ni"), "+"), (("Pt", "FeCoB"), "+"), (("Nb", "FeCoB"), "-"), (("Nb", "Ni"), "+")):
    r.equal(f"sign of V_pump, {key[0]}(4)/{key[1]}", sign(key), exp, source="Keller et al. 2025")
d = res[("Nb", "Ni")]
r.close("Nb/Ni: V_pump from the angular fit of the total signal / pump channel alone",
        d["sep"]["decomposition"]["pump"] / d["own"]["decomposition"]["pump"], 1.0, rtol=1e-9,
        source="Keller et al. Eq. 1, linear")
for ch in ("amr_nl", "amr_st_fmr"):
    r.close(f"  {ch}: from the total / channel alone", d["sep"]["decomposition"][ch]
            / OP.separate(d["sim"], ch)["decomposition"][ch], 1.0, rtol=1e-9, source="sin 2phi, cos phi sin 2phi")
pv = OP.pumping_voltage(d["st"], d["sim"]["j_s"][len(d["sim"]["H"]) // 2])
r.close("  V_pump / (spin + orbital ISHE voltage at resonance)", d["own"]["decomposition"]["pump"] / pv["total"], 1.0,
        rtol=0.03, source="field-swept lineshape ~ Lorentzian")
tN = np.array([3, 6, 10, 15]) * 1e-9
tN_f = np.linspace(2e-9, 16e-9, pick(60, 15))
thick = {}
for m in (nb, pt):
    st0 = OP.Stack(m, ni, **drive)
    thick[m.name] = [OP.separate(OP.simulate(OP.with_thickness(st0, t), [math.pi / 2]))["VS"][0] for t in tN_f]
    for t in tN:
        stt = OP.with_thickness(st0, t)
        print(f"  {m.name}(4)/Ni({t * 1e9:.0f}): V_pump = "
              f"{OP.separate(OP.simulate(stt, [math.pi / 2]))['VS'][0] * 1e6:+.3f} uV, orbital share "
              f"{OP.orbital_ratio(stt.fm):.3f}")
tn = np.array(thick["Nb"])
grow = all(OP.orbital_ratio(OP.with_thickness(OP.Stack(nb, ni), t).fm) < OP.orbital_ratio(
    OP.with_thickness(OP.Stack(nb, ni), t2).fm) for t, t2 in zip(tN[:-1], tN[1:]))
crossing = (f"V_pump = 0 at t_Ni = {tN_f[np.nonzero(np.diff(np.sign(tn)))[0][0]] * 1e9:.1f} nm"
            if np.any(np.diff(np.sign(tn))) else "no sign change")
r.true("Nb/Ni: orbital share grows with t_Ni, V_pump > 0 for t_Ni = 6-15 nm (prediction, lambda_LF = 5 nm input)",
       grow and np.all(tn[tN_f >= 6e-9] > 0), crossing)

# ================================================================================ figure
plt, COLOR, INK, MUTED = style()
ORB = "#7b3294"
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
a = ax[0]
a.plot(EFc, np.array(tfl_cf) * 1e3, color=MUTED, lw=2.5, alpha=0.6, label="closed forms")
a.plot(EFc, np.array(tdl_cf) * 1e3, color=MUTED, lw=2.5, alpha=0.6)
a.plot(EFs, np.array(tfl_num) * 1e3, "o", color=COLOR["spin"], ms=4, label=r"field-like $\tau_{FL}/\tau$ (Boltzmann)")
a.plot(EFs, np.array(tdl_num) * 1e3, "s", color=COLOR["spin"], mfc="white", ms=4,
       label=r"damping-like $\tau_{DL}$ (intrinsic)")
a.axvspan(-Delta, Delta, color="#eeeeee", lw=0)
a.set_xlabel(r"$E_F$ ($\hbar = 1$, $m = 1/2$)"); a.set_ylabel(r"torque / $eE$ ($10^{-3}$)")
a.set_title("Rashba ferromagnet, m = z", fontsize=9); a.legend(fontsize=7)
a = ax[1]
a.plot(mus, o, color=ORB, label="orbital Hall (Qinetic)")
a.plot(mus, s, color=COLOR["spin"], label="spin Hall (Qinetic)")
sc = peak / GO["oh_peak"]
a.plot([GO["oh_peak_E"], GO["oh_zero"], GO["sh_zero"], -1.0, 0.3],
       [GO["oh_peak"] * sc, 0, 0, GO["sh_m10"] * sc, GO["sh_p03"] * sc], "D", color=MUTED, ms=5,
       label="Go et al. 2018 (digitized)")
a.axhline(0, color=MUTED, lw=0.6)
a.set_xlabel(r"$E_F$ (eV)"); a.set_ylabel(r"$\sigma^{X_z}_{yx}$ ($e/a$, $X$ in $\hbar$)")
a.set_title("s+p cubic model, SOC 0.1 eV", fontsize=9); a.legend(fontsize=7, loc="upper right")
a = ax[2]
pf = np.linspace(0, 2 * np.pi, 361)
for (key, c, ls) in ((("Nb", "Ni"), ORB, "-"), (("Nb", "FeCoB"), COLOR["spin"], "-"), (("Pt", "Ni"), MUTED, "--")):
    dec = res[key]["sep"]["decomposition"]
    amr = sum(dec[k] * SP.ANGULAR_BASIS[k](phis) for k in ("amr_nl", "amr_st_fmr"))
    a.plot(np.rad2deg(phis), (res[key]["sep"]["VS"] - amr) * 1e6, "o", ms=3, color=c)
    a.plot(np.rad2deg(pf), dec["pump"] * np.sin(pf) * 1e6, ls, color=c, lw=1,
           label=f"{key[0]}/{key[1]}: V_pump {dec['pump'] * 1e6:+.2f} uV")
a.axhline(0, color=MUTED, lw=0.6)
a.set_xlabel(r"in-plane angle $\varphi$ (deg)"); a.set_ylabel(r"$V_S$ minus AMR fit ($\mu$V)")
a.set_title("pumping after the angular separation", fontsize=9); a.legend(fontsize=7)
a = ax[3]
a.plot(tN_f * 1e9, np.array(thick["Nb"]) * 1e6, color=ORB, label="Nb(4)/Ni")
a.plot(tN_f * 1e9, np.array(thick["Pt"]) * 1e6, color=COLOR["spin"], label="Pt(4)/Ni")
a.axhline(0, color=MUTED, lw=0.6)
a.set_xlabel(r"$t_{Ni}$ (nm)"); a.set_ylabel(r"$V_{pump}$ ($\mu$V), $\varphi = 90°$")
a.set_title("spin + orbital pumping", fontsize=9); a.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_51_torques_orbitronics", out)
r.finish()
