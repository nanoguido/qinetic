"""Tutorial 51, section 4: orbital torque through the spin-orbit coupling lambda L.S of the ferromagnet
(qinetic.engines.orbital_torque).  Checks:
  1. lambda = 0: no torque at all (delta<sigma> = 0 exactly), while the orbital Edelstein accumulation is
     2 x (-e m alpha / 2 pi) (two spins of the orbital Rashba model);
  2. small lambda (Go and Lee, PRR 2, 013177 (2020)): the first-order torque is lambda times the spin polarization
     of the orbital Edelstein accumulation (closed form from the spinless orbital model), odd in lambda; in the
     continuum model the orbital Edelstein effect is filling independent and the torque starts at lambda^2;
  3. lambda >> alpha k_F, Delta, Fermi level in the j = 1/2 doublet: the spin Rashba ferromagnet of
     engines.torques with alpha' = 2 alpha/3, Delta' = -Delta/3 (field-like: Manchon and Zhang, PRB 78, 212405
     (2008); damping-like: Kurebayashi et al., Nat. Nanotech. 9, 211 (2014)), 1/lambda corrections removed by extrapolation;
  4. orbital-to-spin conversion eta_LS = delta<S_perp>/delta<L_perp> -> Lande ratios c_S/c_L (-1/4 for j = 1/2,
     +1/2 for j = 3/2) with the sign of <L.S> at the Fermi level (Lee et al., Nat. Commun. 12, 6710 (2021):
     C_FM has the sign of R_FM = <L.S>, positive for more than half filled 3d shells);
  5. bilayer: sigma_net = sigma_SH f_s + C_FM sigma_OH f_L with the Go et al. (2018) s+p source; the orbital
     accumulation profile from engines.accumulation gives f_L = 1 - sech(t/lambda_L); the sign of the torque changes
     at C_FM* = -sigma_SH f_s / (sigma_OH f_L) (the Ni/Ta vs CoFeB/Ta sign of Lee et al. 2021).
  6. d shell (L = 2, cubic crystal field): first-order intrinsic (damping-like) closed form, Lande limits
     j = 3/2 (-1/6) and j = 5/2 (+1/4), and Fe/Co/Ni-like fillings (torque largest in Ni, Lee et al. 2021);
     with a cubic crystal field the closed form holds up to a lambda^2 remainder (checked at lambda = 1e-6).
  7. real bands: bcc Fe and fcc Ni from the spd Slater-Koster fit of Shi and Papaconstantopoulos, PRB 70, 205101
     (2004) + xi L.S: spin and orbital moments, <L.S> at the Fermi level and the orbital-to-spin conversion
     eta_LS = chi(S_x, L_x) / chi(L_x, L_x), positive and larger in Ni (Lee et al. 2021).
Writes docs/images/tutorial_51_orbital_torque.png and tutorial_51_orbital_torque_d.png."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, save_figure, style, pick  # noqa: E402

from qinetic.engines import orbital_torque as OT                    # noqa: E402
from qinetic.engines import slater_koster as SK                     # noqa: E402
from qinetic.engines import torques as TQ                           # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 51 (4): orbital torque through L.S")
A, D, TS = 0.3, 0.5, 0.004
Z = (0.0, 0.0, 1.0)


def cont(lam, EF, kF, Delta=D):
    make = lambda m: OT.orbital_ferromagnet(A, Delta, lam, m)
    return OT.orbital_torque(make, Z, TQ.polar_grid(kF + 0.6, pick(12000, 1500), 16), EF, TS, Delta)


# ---------------------------------------------------------------- 1. lambda = 0
R0 = cont(0.0, 2.0, 1.8)
r.true("lambda = 0: torque and delta<sigma> vanish (both parts)",
       max(np.max(np.abs(R0[k])) for k in ("boltzmann", "intrinsic", "dsigma_boltzmann", "dsigma_intrinsic")) < 1e-12,
       f"|T| < 1e-12, d<L_y>/tau = {R0['dL_boltzmann'][1]:.5f}")
r.close("  orbital Edelstein d<L_y>/tau (two spins)", R0["dL_boltzmann"][1], -2 * 0.5 * A / (2 * math.pi), rtol=1e-4,
        source="2 x (-e m alpha / 2 pi)")

# ---------------------------------------------------------------- 2. small lambda
# lattice, mu = 0.5: first order = (lambda/Delta) x spin polarization of the orbital Edelstein accumulation
mk = lambda lam: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m))
g_l = TQ.bz_grid(mk(0.0)(Z), pick(200, 32))
lin = {l: OT.orbital_torque(mk(l), Z, g_l, 0.5, 0.03, D) for l in (1e-3, 2e-3, -1e-3)}
fo = OT.first_order_spin_density(OT.orbital_rashba_lattice(1.0, A), g_l, 0.5, 0.03, D, 1e-3)
r.close("small lambda (lattice, mu = 0.5): odd part of d<sigma_y>/tau / first-order closed form",
        0.5 * (lin[1e-3]["dsigma_boltzmann"][1] - lin[-1e-3]["dsigma_boltzmann"][1]) / fo["dsigma"][1], 1.0, rtol=1e-4,
        source="(lambda/Delta)[dL(mu-Delta) - dL(mu+Delta)]")
d1, d2, dm = (lin[l]["intrinsic_FL_DL"][1] for l in (1e-3, 2e-3, -1e-3))
r.close("  tau_DL(2 lambda) / tau_DL(lambda)", d2 / d1, 2.0, rtol=1e-2, source="linear")
r.close("  tau_DL(-lambda) / tau_DL(lambda)", dm / d1, -1.0, rtol=1e-2, source="odd: sign of lambda (Go & Lee 2020)")
# continuum: filling-independent orbital Edelstein -> the first order cancels, torques ~ lambda^2
cq = {l: cont(l, 2.0, 1.8) for l in (2e-3, 4e-3)}
for part, c, name in (("boltzmann", 0, "tau_FL/tau"), ("intrinsic", 1, "tau_DL")):
    r.close(f"continuum: {name}(2 lambda) / {name}(lambda)", cq[4e-3][f"{part}_FL_DL"][c] / cq[2e-3][f"{part}_FL_DL"][c],
            4.0, rtol=1e-2, source="first order cancels: ~ lambda^2")

# ---------------------------------------------------------------- 3. doublet limit (continuum)
lams_d = np.array([5.0, 10.0, 20.0, 40.0])
dbl = []
for lam in lams_d:
    cf = OT.doublet_limit(A, D, lam, 2.0 - 2 * lam)
    kF = TQ.rashba_closed_forms(cf["alpha_eff"], cf["Delta_eff"], cf["EF_eff"])["k_minus"]
    R = cont(lam, 2.0 - 2 * lam, kF)
    dbl.append((R["boltzmann_FL_DL"][0] / cf["tau_FL"], R["intrinsic_FL_DL"][1] / cf["tau_DL"],
                R["eta_LS_boltzmann"], R["eta_LS_intrinsic"], cf))
dbl_fl, dbl_dl = np.array([d[0] for d in dbl]), np.array([d[1] for d in dbl])
r.close("lambda = 40, j = 1/2: tau_DL / Rashba FM (alpha' = 2alpha/3, Delta' = -Delta/3)", dbl_dl[-1], 1.0, rtol=1e-3,
        source="Kurebayashi et al. 2014")
r.close("  tau_FL, 2 X(40) - X(20) / Rashba FM closed form", 2 * dbl_fl[-1] - dbl_fl[-2], 1.0, rtol=1e-3,
        source="Manchon & Zhang 2008, Boltzmann")
r.close("  tau_FL: deviation(20) / deviation(40)", (dbl_fl[-2] - 1) / (dbl_fl[-1] - 1), 2.0, rtol=0.05,
        source="1/lambda correction")
cf40 = dbl[-1][4]
tq_eff = TQ.spin_orbit_torque(lambda m: TQ.rashba_ferromagnet(cf40["alpha_eff"], cf40["Delta_eff"], m), Z,
                              TQ.polar_grid(TQ.rashba_closed_forms(cf40["alpha_eff"], cf40["Delta_eff"], cf40["EF_eff"])["k_minus"] + 0.6,
                                           pick(12000, 1500), 16), cf40["EF_eff"], TS, cf40["Delta_eff"])
r.close("  closed form = existing SOT engine on the effective model (tau_DL)",
        TQ.torque_components(tq_eff["intrinsic"], Z)[1], cf40["tau_DL"], rtol=1e-4, source="engines.torques")
r.close("  eta_LS (Boltzmann), 2 X(40) - X(20)", 2 * dbl[-1][2] - dbl[-2][2], OT.lande_conversion(1, 0.5)[0], atol=3e-3,
        rtol=0, source="c_S / c_L = -1/4")
r.close("  eta_LS (intrinsic), lambda = 40", dbl[-1][3], -0.25, atol=1e-3, rtol=0, source="c_S / c_L = -1/4")

# ---------------------------------------------------------------- 4. lattice: sweep in lambda at fixed filling
lams = np.array([0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 4.0, 10.0, 20.0])
# fillings away from the centre of a multiplet (there the lattice Edelstein effect changes sign and eta_LS is
# ill-defined): NA = 0.5 (j = 1/2 doublet a quarter filled at large lambda), NB = 3 (doublet full, j = 3/2 quartet
# a quarter filled: more than half filled shell)
NA, NB = 0.5, 3.0
TL = 0.03
sweep = {}
for n_el in (NA, NB):
    rows = []
    for lam in lams:
        make = lambda m, lam=lam: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m)
        g = TQ.bz_grid(make(Z), pick(200, 32))
        mu = TQ.chemical_potential(make(Z), g, n_el, TL, lo=-80.0, hi=80.0)
        R = OT.orbital_torque(make, Z, g, mu, TL, D)
        rows.append(dict(mu=mu, fl=R["boltzmann_FL_DL"][0], dl=R["intrinsic_FL_DL"][1], etaB=R["eta_LS_boltzmann"],
                         etaI=R["eta_LS_intrinsic"], LS=OT.fermi_surface_LS(make(Z), g, mu, TL),
                         dLy=R["dL_boltzmann"][1], dLx=R["dL_intrinsic"][0]))
    sweep[n_el] = rows
s1, s4 = sweep[NA], sweep[NB]
r.true(f"lattice, lambda = 0: no torque at n = {NA} and n = {NB}",
       max(abs(s[0]["fl"]) + abs(s[0]["dl"]) for s in (s1, s4)) < 1e-12)
for n_el, rows, jj, LSv in ((NA, s1, 0.5, -1.0), (NB, s4, 1.5, 0.5)):
    lande = OT.lande_conversion(1, jj)[0]
    r.close(f"lattice n = {n_el} (j = {jj}): eta_LS (intrinsic), lambda = 20", rows[-1]["etaI"], lande, atol=2e-3, rtol=0,
            source=f"c_S/c_L = {lande:+.2f}")
    r.close("  eta_LS (Boltzmann), 2 X(20) - X(10)", 2 * rows[-1]["etaB"] - rows[-2]["etaB"], lande, atol=0.01, rtol=0,
            source="1/lambda correction removed")
    r.close("  <L.S> at the Fermi level, lambda = 20", rows[-1]["LS"], LSv, atol=2e-3, rtol=0, source=f"j = {jj}")
r.true("strong SOC (lambda >= 2t): sign of eta_LS = sign of <L.S>_FS, both fillings",
       all(np.sign(s["etaB"]) == np.sign(s["LS"]) and np.sign(s["etaI"]) == np.sign(s["LS"])
           for rows in (s1, s4) for s, l in zip(rows, lams) if l >= 2), source="Lee et al. 2021: C_FM ~ R_FM")
lam_w = 1e-3
for n_el, rows in ((NA, s1), (NB, s4)):
    mk_w = lambda lam: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m))
    g_w = TQ.bz_grid(mk_w(0.0)(Z), pick(200, 32))
    fl_pm = [OT.orbital_torque(mk_w(l), Z, g_w, rows[1]["mu"], TL, D)["boltzmann_FL_DL"][0] for l in (lam_w, -lam_w)]
    fo_w = OT.first_order_spin_density(OT.orbital_rashba_lattice(1.0, A), g_w, rows[1]["mu"], TL, D, lam_w)
    scale = lam_w * abs(fo_w["dL_up"][1])                       # one spin sector alone
    r.close(f"weak SOC (lambda = {lam_w}), n = {n_el}: odd part of tau_FL / (lambda |dL_orb|)",
            0.5 * (fl_pm[0] - fl_pm[1]) / scale, TQ.torque_components(fo_w["torque"], Z)[0] / scale, atol=1e-4,
            rtol=1e-3, source="lambda x spin polarization of dL_orb")
weak_opp = all(np.sign(s["etaB"]) == -np.sign(s["LS"]) for rows in (s1, s4) for s, l in zip(rows, lams)
               if 0 < l <= 0.3)
print(f"\nweak SOC (lambda <= 0.3 t): eta_LS and <L.S>_FS have {'opposite' if weak_opp else 'mixed'} signs in this model")
for n_el, rows in ((NA, s1), (NB, s4)):
    print(f"\nlattice p x spin ferromagnet, {n_el} electrons per site (t = 1, alpha = {A}, Delta = {D}, T = {TL}):")
    print("  lambda    mu      tau_FL/tau    tau_DL     eta_LS(B)  eta_LS(I)  <L.S>_FS")
    for l, s in zip(lams, rows):
        print(f"  {l:6.2f} {s['mu']:8.3f} {s['fl']:+11.4e} {s['dl']:+11.4e} {s['etaB']:+9.4f} {s['etaI']:+9.4f} "
              f"{s['LS']:+8.4f}")

# ---------------------------------------------------------------- 5. bilayer with the Go et al. source
go = TQ.go2018_sp_cubic(alpha_so=0.1)
Lop, Sop = TQ.p_orbital_operators(), TQ.spin_operators(4)
Rgo = TQ.response(go, TQ.bz_grid(go, pick(40, 12)), {"OH": ("current", Lop[2], 1), "SH": ("current", Sop[2], 1)}, -1.0, 0.01,
                  (1, 0, 0))
sOH, sSH = Rgo["OH"]["intrinsic"], Rgo["SH"]["intrinsic"]
print(f"\nGo et al. s+p model at E_F = -1.0 eV: SHC/OHC = {sSH / sOH:+.3f} (opposite signs, as for Ta)")
tN, lam_s, lam_L = 4.0, 1.0, 2.0                                      # nm: inputs
prof = OT.orbital_hall_profile(1.0, 1.0, tN, lam_L)
r.close("orbital accumulation profile (solve_stack): injected / bulk orbital Hall current", prof["factor"],
        OT.thickness_factor(tN, lam_L), rtol=1e-9, source="1 - sech(t_N / lambda_L)")
Cstar = OT.conversion_threshold(sSH, sOH, tN, lam_s, lam_L)
r.true("SHC and OHC of opposite sign: torque sign changes at C_FM* > 0", sSH * sOH < 0 and Cstar > 0,
       f"C_FM* = {Cstar:.3f}")
Cs = np.linspace(-0.3, 1.0, 261)
net = np.array([OT.net_torque_conductivity(sSH, sOH, C, tN, lam_s, lam_L)["net"] for C in Cs])
r.true("  sign(sigma_net) = sign(sigma_OH) exactly for C_FM > C_FM*",
       np.all(np.sign(net[Cs > Cstar + 1e-9]) == np.sign(sOH)) and np.all(np.sign(net[Cs < Cstar - 1e-9]) == np.sign(sSH)))
C_large = s4[-1]["etaI"]                                 # damping-like conversion
r.true(f"  strong positive converter (lattice n = {NB}, j = 3/2) gives the orbital sign (Ni/Ta)",
       np.sign(OT.net_torque_conductivity(sSH, sOH, C_large, tN, lam_s, lam_L)["net"]) == np.sign(sOH),
       f"C_FM = {C_large:.3f}", source="Lee et al. 2021")

# ---------------------------------------------------------------- 6. d shell, first-order intrinsic part, Fe/Co/Ni
# intrinsic (damping-like) part at first order in lambda: closed form on the spinless model (p and d shells)
for l in (1, 2):
    mk6 = lambda lam, l=l: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m, l=l))
    g6 = TQ.bz_grid(mk6(0.0)(Z), pick(160, 24))
    lam6 = 1e-4
    odd6 = 0.5 * (OT.orbital_torque(mk6(lam6), Z, g6, 0.5, TL, D)["dsigma_intrinsic"][0]
                  - OT.orbital_torque(mk6(-lam6), Z, g6, 0.5, TL, D)["dsigma_intrinsic"][0])
    fo6 = OT.first_order_intrinsic(OT.orbital_rashba_lattice(1.0, A, l), g6, 0.5, TL, D, lam6)
    r.close(f"{'pd'[l - 1]} shell, mu = 0.5: odd part of intrinsic d<sigma_x> / first-order closed form",
            odd6 / fo6["dsigma"][0], 1.0, rtol=1e-4, source="interband perturbation theory in lambda L.sigma")
# with a cubic crystal field the spin-flip and orbital denominators of the grid come down to ~1e-3: the remainder of
# the closed form is relative (lambda / x_min)^2, so it is checked at lambda = 1e-6 (at 1e-4 it is 5e-4 on 160^2)
mk6c = lambda lam: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m, l=2, crystal_field=0.4))
g6c = TQ.bz_grid(mk6c(0.0)(Z), pick(100, 20))
dev6c = []
for lam6c in (1e-5, 1e-6):
    odd6c = 0.5 * (OT.orbital_torque(mk6c(lam6c), Z, g6c, 0.5, TL, D)["dsigma_intrinsic"][0]
                   - OT.orbital_torque(mk6c(-lam6c), Z, g6c, 0.5, TL, D)["dsigma_intrinsic"][0])
    dev6c.append(odd6c / OT.first_order_intrinsic(OT.orbital_rashba_lattice(1.0, A, 2, 0.4), g6c, 0.5, TL, D,
                                                  lam6c)["dsigma"][0] - 1)
r.close("d shell + crystal field (10Dq = 0.4), lambda = 1e-6: odd part / first-order closed form", 1 + dev6c[1], 1.0,
        rtol=1e-7, source="first order in lambda L.sigma")
r.close("  remainder(1e-5) / remainder(1e-6)", dev6c[0] / dev6c[1], 100.0, rtol=0.05, source="lambda^2 (third order)")
fo_c = OT.first_order_intrinsic(TQ.orbital_rashba(A), TQ.polar_grid(2.3, pick(12000, 1500), 16), 2.0, TS, D, 1e-3)
r.true("  continuum p shell: first-order intrinsic part vanishes", np.max(np.abs(fo_c["dsigma"])) < 1e-14,
       f"|d<sigma>| = {np.max(np.abs(fo_c['dsigma'])):.1e}", source="as the Boltzmann part (lambda^2 start)")
# d shell, strong SOC: Lande limits j = 3/2 (lower for lambda > 0) and j = 5/2
for n_el, jj, LSv in ((1.0, 1.5, -1.5), (5.5, 2.5, 1.0)):
    mk_d = lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, 20.0, m, l=2)
    g_d = TQ.bz_grid(mk_d(Z), pick(120, 24))
    mu_d = TQ.chemical_potential(mk_d(Z), g_d, n_el, TL, lo=-120.0, hi=120.0)
    R_d = OT.orbital_torque(mk_d, Z, g_d, mu_d, TL, D)
    lande_d, _ = OT.lande_conversion(2, jj)
    r.close(f"d shell, lambda = 20, n = {n_el} (j = {jj}): eta_LS (intrinsic)", R_d["eta_LS_intrinsic"], lande_d, atol=2e-3,
            rtol=0, source=f"c_S/c_L = {lande_d:+.4f}")
    r.close("  <L.S> at the Fermi level", OT.fermi_surface_LS(mk_d(Z), g_d, mu_d, TL), LSv, atol=2e-3, rtol=0,
            source=f"j = {jj}")
# Fe / Co / Ni-like d ferromagnets (inputs: t = 0.5 eV, lambda = 70 meV = 0.14 t, exchange splitting 2 Delta =
# 2.2 / 1.6 / 0.6 eV, 7 / 8 / 9 d electrons, cubic 10Dq = 0.2 eV); same orbital texture alpha = 0.3 t
FM3D = (("Fe", 2.2, 7.0), ("Co", 1.6, 8.0), ("Ni", 0.6, 9.0))
lam3 = np.array([0.05, 0.14, 0.5, 2.0, 10.0])
d3 = {}
for name, Dl, n_el in FM3D:
    rows = []
    for lam in lam3:
        mk3 = lambda m, lam=lam, Dl=Dl: OT.orbital_ferromagnet_lattice(1.0, A, Dl, lam, m, l=2, crystal_field=0.4)
        g3 = TQ.bz_grid(mk3(Z), pick(120, 24))
        mu3 = TQ.chemical_potential(mk3(Z), g3, n_el, TL, lo=-60.0, hi=60.0)
        R3 = OT.orbital_torque(mk3, Z, g3, mu3, TL, Dl)
        rows.append(dict(dl=R3["intrinsic_FL_DL"][1], fl=R3["boltzmann_FL_DL"][0], etaI=R3["eta_LS_intrinsic"],
                         LS=OT.fermi_surface_LS(mk3(Z), g3, mu3, TL)))
    d3[name] = rows
i14 = 1
print("\nd-shell ferromagnets at lambda = 0.14 t (70 meV):")
print("  FM   tau_DL       tau_FL/tau   eta_LS(I)  <L.S>_FS")
for name, _, _ in FM3D:
    q = d3[name][i14]
    print(f"  {name:3s} {q['dl']:+.4e} {q['fl']:+.4e} {q['etaI']:+.4f}   {q['LS']:+.4f}")
dls = [d3[nm][i14]["dl"] for nm, _, _ in FM3D]
r.true("Fe, Co, Ni (lambda = 70 meV): damping-like torques of one sign, |tau| Fe < Co < Ni",
       len(set(np.sign(dls))) == 1 and abs(dls[0]) < abs(dls[1]) < abs(dls[2]),
       f"Ni/Fe = {dls[2] / dls[0]:.2f}", source="Lee et al. 2021: largest in Ni (qualitative)")
r.true("  strong SOC (lambda = 10 t): conversion -> +1/4 (j = 5/2, <L.S> > 0) for Co, Ni",
       all(abs(d3[nm][-1]["etaI"] - 0.25) < 0.02 for nm in ("Co", "Ni")),
       f"Fe: j = 5/2 half filled, ratio ill-defined ({d3['Fe'][-1]['etaI']:+.3f})", source="Lande, more than half filled")

# ---------------------------------------------------------------- 7. real d bands: bcc Fe and fcc Ni (Slater-Koster)
# spd two-center tight binding of Shi and Papaconstantopoulos (2004) (spin-polarized fit to APW bands) + xi L.S
# (inputs: xi = 60 meV Fe, 100 meV Ni); spin moments are the check of the parametrization (their Table III)
for el in ("Fe", "Ni"):
    sm = SK.spin_moments(el, 24, T=0.005)
    r.close(f"{el}: spin moment without SOC (mu_B)", sm["moment"], SK.SHI2004[el]["moment"][0], rtol=0.05,
            source=f"Shi & Papaconstantopoulos 2004 TB {SK.SHI2004[el]['moment'][0]} (exp. {SK.SHI2004[el]['moment'][1]})")
TSK, NSK = 0.02, pick(24, 10)
sk = {}
for el in ("Fe", "Ni"):
    for xi in (0.02, 0.05, 0.1, SK.XI_3D[el]):
        if (el, xi) in sk:
            continue
        mod = SK.ferromagnet(el, xi)
        gk = TQ.bz_grid(mod, NSK)
        sk[el, xi] = SK.observables(mod, gk, SK.fermi_level(mod, gk, SK.SHI2004[el]["n_el"], TSK), TSK)
fe, ni = sk["Fe", SK.XI_3D["Fe"]], sk["Ni", SK.XI_3D["Ni"]]
print("\nbcc Fe / fcc Ni (Slater-Koster spd, xi = 60 / 100 meV), m = z, orbital field along x:")
print("       m_spin   m_orb    <L.S>_FS  eta_LS = chi_SxLx / chi_LxLx")
for el, o in (("Fe", fe), ("Ni", ni)):
    print(f"  {el}  {o['spin_moment']:6.3f}  {o['orbital_moment']:6.3f}   {o['LS_FS']:+.3f}    {o['eta_LS']:+.4f}")
r.true("orbital moments parallel to the spin, Fe 0.06-0.09, Ni 0.04-0.06 mu_B",
       0.06 < fe["orbital_moment"] < 0.09 and 0.04 < ni["orbital_moment"] < 0.06,
       f"Fe {fe['orbital_moment']:.3f}, Ni {ni['orbital_moment']:.3f}",
       source="exp. Fe ~0.08 (Chen et al. PRL 75, 152 (1995)), Ni ~0.05 (g' factor)")
r.true("orbital-to-spin conversion positive in Fe and Ni and larger in Ni, also at equal xi = 100 meV",
       0 < fe["eta_LS"] < ni["eta_LS"] and 0 < sk["Fe", 0.1]["eta_LS"] < sk["Ni", 0.1]["eta_LS"]
       and fe["LS_FS"] > 0 and ni["LS_FS"] > 0,
       f"Ni/Fe = {ni['eta_LS'] / fe['eta_LS']:.1f} ({sk['Ni', 0.1]['eta_LS'] / sk['Fe', 0.1]['eta_LS']:.1f} at equal xi)",
       source="Lee et al. 2021: C_FM > 0 for Fe, Co, Ni, largest in Ni (qualitative)")

# ---------------------------------------------------------------- figure
plt, COLOR, INK, MUTED = style()
ORB = "#7b3294"
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
lp = lams[1:]
a = ax[0]
for rows, ls, lab in ((s1, "-", f"n = {NA}"), (s4, "--", f"n = {NB}")):
    a.plot(lp, [abs(s["dl"]) for s in rows[1:]], ls, marker="s", ms=3, color=COLOR["spin"], label=rf"$|\tau_{{DL}}|$, {lab}")
    a.plot(lp, [abs(s["fl"]) for s in rows[1:]], ls, marker="o", ms=3, color=ORB, label=rf"$|\tau_{{FL}}|/\tau$, {lab}")
a.plot(lp[:4], abs(s4[1]["dl"]) * lp[:4] / lp[0], color=MUTED, lw=2.5, alpha=0.5, label=r"$\propto\lambda$")
a.plot(lp[:4], abs(s1[1]["dl"]) * (lp[:4] / lp[0]) ** 2, ":", color=MUTED, lw=2.5, alpha=0.6, label=r"$\propto\lambda^2$")
a.axvspan(2, lp[-1], color="#eeeeee", lw=0)
a.set_xscale("log"); a.set_yscale("log")
a.set_xlabel(r"spin-orbit coupling $\lambda/t$"); a.set_ylabel(r"torque / $eE$")
a.set_title("orbital torque (lattice, m = z)", fontsize=9); a.legend(fontsize=6)
a = ax[1]
a.plot(lp, [s["etaI"] for s in s1[1:]], "o-", color=COLOR["spin"], ms=3, label=rf"$\eta_{{LS}}$, n = {NA}")
a.plot(lp, [s["etaI"] for s in s4[1:]], "o--", color=ORB, ms=3, label=rf"$\eta_{{LS}}$, n = {NB}")
a.plot(lp, [s["LS"] for s in s1[1:]], ":", color=COLOR["spin"], label=rf"$\langle L\cdot S\rangle_{{FS}}$, n = {NA}")
a.plot(lp, [s["LS"] for s in s4[1:]], ":", color=ORB, label=rf"$\langle L\cdot S\rangle_{{FS}}$, n = {NB}")
for v in (-0.25, 0.5):
    a.axhline(v, color=MUTED, lw=2, alpha=0.5)
a.axhline(0, color=MUTED, lw=0.6)
a.set_xscale("log"); a.set_xlabel(r"$\lambda/t$"); a.set_ylabel(r"$\delta\langle S_\perp\rangle/\delta\langle L_\perp\rangle$")
a.set_ylim(-1.1, 1.1)
a.set_title("damping-like conversion (Lande limits)", fontsize=9); a.legend(fontsize=6)
a = ax[2]
a.plot(1 / lams_d, dbl_fl, "o", color=ORB, label=r"$\tau_{FL}$ / closed form")
a.plot(1 / lams_d, dbl_dl, "s", color=COLOR["spin"], mfc="white", label=r"$\tau_{DL}$ / closed form")
a.plot(1 / lams_d[1:], 2 * dbl_fl[1:] - dbl_fl[:-1], "D", color=ORB, mfc="white", ms=4,
       label=r"$\tau_{FL}$: $2X(2\lambda) - X(\lambda)$")
a.axhline(1, color=MUTED, lw=2.5, alpha=0.5)
a.set_xlim(0, None); a.set_xlabel(r"$1/\lambda$"); a.set_ylabel("ratio")
a.set_title(r"j = 1/2 doublet $\to$ spin Rashba FM", fontsize=9); a.legend(fontsize=7)
a = ax[3]
a.plot(Cs, net / abs(sOH), color=INK)
a.axvline(Cstar, color=MUTED, ls="--", lw=1)
a.axhline(0, color=MUTED, lw=0.6)
a.plot([C_large], [OT.net_torque_conductivity(sSH, sOH, C_large, tN, lam_s, lam_L)["net"] / abs(sOH)], "o",
       color=ORB, label=f"j = 3/2 converter, C = {C_large:.2f}")
a.set_xlabel(r"$C_{FM}$ (orbital-to-spin conversion)"); a.set_ylabel(r"$\sigma_{net}/|\sigma_{OH}|$")
a.set_title(f"bilayer, Go et al. source ($C^*$ = {Cstar:.2f})", fontsize=9); a.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_51_orbital_torque", out)

fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
for (name, _, _), ls in zip(FM3D, ("-", "--", ":")):
    ax[0].plot(lam3, [abs(q["dl"]) for q in d3[name]], ls, marker="s", ms=3, color=COLOR["spin"], label=name + "-like")
    ax[1].plot(lam3, [q["etaI"] for q in d3[name]], ls, marker="o", ms=3, color=COLOR["spin"], label=name + "-like")
for v in (-1 / 6, 0.25):
    ax[1].axhline(v, color=MUTED, lw=2, alpha=0.5)
ax[1].axhline(0, color=MUTED, lw=0.6)
for a in ax:
    a.set_xscale("log"); a.axvline(0.14, color=MUTED, ls="--", lw=0.8); a.set_xlabel(r"$\lambda/t$"); a.legend(fontsize=7)
ax[0].set_yscale("log"); ax[0].set_ylabel(r"$|\tau_{DL}|$ / $eE$")
ax[0].set_title("d-shell ferromagnets (minimal model)", fontsize=9)
ax[1].set_ylabel(r"$\eta_{LS}$ (damping-like)"); ax[1].set_title("conversion, Lande limits -1/6, +1/4", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_51_orbital_torque_d", out)
r.finish()
