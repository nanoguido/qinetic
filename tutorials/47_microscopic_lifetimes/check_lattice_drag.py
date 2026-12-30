"""Tutorial 47, phonon drag with lattice phonons (qinetic.engines.electron_phonon.LatticeDrag2D).  Checks:
  * reduction: one linear LA branch with the deformation-potential coupling of PhononDrag2D reproduces the
    continuum coupled electron-phonon solver (l = 1 reduced operator) to rounding;
  * Kelvin-Onsager: L symmetric and Pi_drag = T S_drag from two independent solves (lattice phonons);
  * Herring's low-T law S_drag = pi^2 m D^2 tau_b T^3 / (30 n rho v_F c_L^3) (C. Herring, Phys. Rev. 96, 1163
    (1954); 2D: D. G. Cantrell and P. N. Butcher, J. Phys. C 20, 1985 (1987)) with the LA branch of a force-constant
    triangular lattice (c_L, rho from the lattice), and the deviation at higher T (dispersion, T_BG);
  * the phonon-drag peak on a Brillouin-zone grid with the full three-phonon operator (normal + umklapp) and
    boundary scattering: the peak temperature moves down and the peak grows with the sample size L;
  * flexural (ZA) phonons: no coupling at linear order (flat sheet, z -> -z), so they enter the drag only through
    the phonon collision operator (membrane vertex ZA + ZA <-> LA/TA, Lindsay, Broido and Mingo, PRB 82, 115427
    (2010));
  * graphene (chiral Dirac electrons, LA deformation potential, boundaries): the Bloch-Gruneisen law S ~ T^3
    n^(-1/2) (S. S. Kubakaddi, PRB 79, 075417 (2009); K. S. Bhargavi, S. S. Kubakaddi and C. J. B. Ford,
    arXiv:1704.00210) and the T-independent equipartition value ~ L D^2 E_F^2 (S. V. Koniakhin and E. D. Eidelman,
    arXiv:1508.04098, Eq. (10)).
Conventions: hbar = k_B = 1, charge q = +1 (electrons: S of the opposite sign; |S| quoted), S in k_B/q.
Writes docs/images/tutorial_47_lattice_drag.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import electron_phonon as EP              # noqa: E402
from qinetic.engines import phonon_scattering as PS            # noqa: E402
from qinetic.engines.lifetimes import ConstantRate             # noqa: E402
from qinetic.models.lattice import preset                      # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

out = results_folder("tutorial_47")
t0 = time.time()
r = Report("Tutorial 47: phonon drag with lattice phonons")
SRC_H = "Herring 1954, Cantrell-Butcher 1987"

# ------------------------------------------------------------------ 1. reduction to the continuum solver
M, MU, C, RHO, DP = 0.5, 1.0, 0.02, 1.0, 0.05                 # k_F = 1, v_F = 2, T_BG = 0.04
TBG = 2 * C * np.sqrt(2 * M * MU)
cont = EP.ContinuumPhonons(C, density=RHO)
Ta = np.array([0.02, 0.05, 0.1, 0.2]) * TBG
Sa_old, Sa_new = [], []
for T in Ta:
    pd = EP.PhononDrag2D(M, MU, C, T, gamma_e=1e-4, gamma_b=1e-3, D=DP, density=RHO)
    st = EP.polar_phonon_states(cont, pd.h / C, pd.n_p, n_phi=8)
    ld = EP.LatticeDrag2D(EP.ParabolicBand(M, MU), st, EP.LatticeDeformationPotential(cont, DP), T,
                          phonon_channels={"b": ConstantRate(1e-3)}, gamma_e=1e-4)
    a, b = pd.transport(), ld.transport()
    Sa_old.append(a["S_drag"]); Sa_new.append(b["S_drag"])
    if T == Ta[1]:
        # the operator itself: projected on the l = 1 sector (cos theta, cos phi on every ring) it is PhononDrag2D's
        P = np.zeros((ld.ne + ld.n_p, pd.n_e + pd.n_p))
        P[np.arange(pd.n_e) * ld.H, np.arange(pd.n_e)] = 1.0
        ring = np.arange(ld.n_p) // 8
        P[ld.ne + np.arange(ld.n_p), pd.n_e + ring] = np.cos(np.arctan2(st.k[:, 1], st.k[:, 0]))
        Cp = P.T @ ld.operator() @ P
        r.close("continuum LA: max |P^T C P - C_reduced| / max |C_reduced|",
                float(np.max(np.abs(Cp - pd.operator())) / np.max(np.abs(pd.operator()))), 0.0, atol=1e-12,
                source="PhononDrag2D (l = 1 reduced)")
        r.close("continuum LA: S_drag(LatticeDrag2D) / S_drag(PhononDrag2D)", b["S_drag"] / a["S_drag"], 1.0, 1e-9,
                source="PhononDrag2D (l = 1 reduced)")
        r.close("continuum LA: sigma ratio", b["sigma"] / a["sigma"], 1.0, 1e-9, source="PhononDrag2D")
        r.close("continuum LA: kappa ratio", b["kappa"] / a["kappa"], 1.0, 1e-9, source="PhononDrag2D")
# solve rounding: both systems carry thermal weights spanning e^(-30) (Jacobi-scaled dense solves of different size)
r.close("continuum LA: max |S_new / S_old - 1| over T", float(np.max(np.abs(np.array(Sa_new) / Sa_old - 1))), 0.0,
        atol=1e-7, source="PhononDrag2D")

# ------------------------------------------------------------------ 2. triangular force-constant lattice: T^3
lat = preset("triangular")
tri = PS.Dynamics(build_phonons(lat, [1.0], [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in
                                             lat.shell(1)], directions="xy"))
om0 = tri.modes(np.array([[1e-4, 0.0]]))[0][0] / 1e-4
cL, cT = om0[-1], om0[0]
r.close("triangular lattice: c_L^2 / c_T^2 (Cauchy, central springs)", cL ** 2 / cT ** 2, 3.0, 1e-6,
        source="2D elasticity, lambda = mu")
me, kF, Dl, Lb = 0.01, 0.5, 0.1, 1000.0
band = EP.ParabolicBand(me, kF ** 2 / (2 * me))
TBGl = 2 * cL * kF
rho_l = 1.0 / lat.cell_area


def lattice_drag(T, gamma_e=1e2, n_q=pick(100, 24), n_phi=pick(12, 6)):
    qmax = min(25 * T / cL, 1.15 * 2 * kF)
    st = EP.polar_phonon_states(tri, qmax / n_q, n_q, n_phi=n_phi)
    return EP.LatticeDrag2D(band, st, EP.LatticeDeformationPotential(tri, Dl), T,
                            phonon_channels={"b": PS.BoundaryScattering(Lb)}, gamma_e=gamma_e)


Tb = TBGl * np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4])
Sb, Sb_ref = [], []
for T in Tb:
    ld = lattice_drag(T)
    tr = ld.transport()
    Sb.append(tr["S_drag"]); Sb_ref.append(EP.drag_thermopower_low_T(T, band, Dl, rho_l, cL, Lb / cL))
    if T == Tb[1]:
        r.close("lattice LA: S_drag(T = 0.01 T_BG) / Herring T^3 law", Sb[-1] / Sb_ref[-1], 1.0, 1e-2, source=SRC_H)
        r.close("lattice LA: S_drag (fast electrons) / herring()", tr["S_drag"] / ld.herring(), 1.0, 1e-5,
                source="Herring 1954")
        L6 = tr["L6"]
        r.close("lattice: Onsager max |L - L^T| / max |L|", float(np.max(np.abs(L6 - L6.T)) / np.max(np.abs(L6))),
                0.0, atol=1e-9, source="Onsager")
Sb, Sb_ref = np.array(Sb), np.array(Sb_ref)
r.close("lattice LA: log2 S(0.01 T_BG) / S(0.005 T_BG)", np.log2(Sb[1] / Sb[0]), 3.0, 1e-2, source="T^3 law (2D)")
ld = lattice_drag(0.02 * TBGl, gamma_e=1e-3)
r.close("lattice: Pi_drag / (T S_drag), separate solves", ld.peltier_drag() / (ld.T * ld.seebeck_drag()), 1.0, 1e-8,
        source="Kelvin-Onsager")
Sc_cont = np.array([EP.herring_drag_2d(T, me, band.mu, cL, Dl, rho_l, cL / Lb)[0] for T in Tb])

# ------------------------------------------------------------------ 3. drag peak vs sample size (zone grid, 3ph)
sq = preset("square")
blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in sq.shell(1)] + \
         [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in sq.shell(2)]
dsq = PS.Dynamics(build_phonons(sq, [1.0], blocks, directions="xy"))
NG, SIG = pick(21, 9), 0.2
gst = PS.grid_states(dsq, NG, sigma=SIG)
tri3 = PS.ThreePhononTriples(gst, dsq, PS.cubic_bonds(sq, {1: 6.0, 2: 3.0}))
ch3 = {"normal": PS.ThreePhononChannel(tri3, processes="normal", name="normal"),
       "umklapp": PS.ThreePhononChannel(tri3, processes="umklapp", name="umklapp")}
band_g = EP.ParabolicBand(0.05, 1.2 ** 2 / 0.1)
cp_g = EP.LatticeDeformationPotential(dsq, 0.5)
Tc = np.array([0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.1, 1.3, 1.6, 2.0, 2.5])
Ls = [5.0, 20.0, 80.0]
Sc = {}
for Lc in Ls:
    Sc[Lc] = np.array([EP.LatticeDrag2D(band_g, gst, cp_g, T, phonon_channels=dict(ch3, b=PS.BoundaryScattering(Lc)),
                                        gamma_e=0.05, window=20.0).transport()["S_drag"] for T in Tc])
peaks = {}
for Lc in Ls:
    i = int(np.argmax(Sc[Lc]))
    if 0 < i < len(Tc) - 1:                                     # parabola through the three points around the max
        x, y = np.log(Tc[i - 1:i + 2]), Sc[Lc][i - 1:i + 2]
        p = np.polyfit(x, y, 2)
        peaks[Lc] = (float(np.exp(-p[1] / (2 * p[0]))), float(np.polyval(p, -p[1] / (2 * p[0]))))
    else:
        peaks[Lc] = (float(Tc[i]), float(Sc[Lc][i]))
    print(f"L = {Lc:g}: S_drag(T) = {np.array2string(Sc[Lc], precision=4)}; peak T = {peaks[Lc][0]:.3f}")
Tp = [peaks[Lc][0] for Lc in Ls]
Sp = [peaks[Lc][1] for Lc in Ls]
r.true("zone grid + 3ph: an interior drag peak for every L", all(0 < int(np.argmax(Sc[Lc])) < len(Tc) - 1 for Lc in Ls),
       ", ".join(f"T_peak(L={Lc:g}) = {t:.2f}" for Lc, t in zip(Ls, Tp)), source="umklapp vs boundary")
r.true("peak moves to lower T for larger L", Tp[0] > Tp[1] > Tp[2], f"{Tp[0]:.2f} > {Tp[1]:.2f} > {Tp[2]:.2f}",
       source="Ziman Ch. 11 (phonon-drag peak)")
r.true("peak grows with L", Sp[0] < Sp[1] < Sp[2], f"{Sp[0]:.3g} < {Sp[1]:.3g} < {Sp[2]:.3g}", source="Herring 1954")
# umklapp switched off: no peak in the window (boundary-limited drag keeps rising)
S_norm = np.array([EP.LatticeDrag2D(band_g, gst, cp_g, T, phonon_channels={"normal": ch3["normal"],
                                    "b": PS.BoundaryScattering(20.0)}, gamma_e=0.05, window=20.0).transport()["S_drag"]
                   for T in Tc[::2]])
r.true("normal processes only (L = 20): S_drag above the full one", np.all(S_norm > Sc[20.0][::2]),
       f"S_N / S_full at T = {Tc[-1]:g}: {S_norm[-1] / Sc[20.0][-1]:.3g}", source="normal processes conserve momentum")

# ------------------------------------------------------------------ 4. flexural phonons
blocks_z = blocks + PS.flexural_blocks(sq, 0.3)
dz = PS.Dynamics(build_phonons(sq, [1.0], blocks_z, directions="xyz"))
gz = PS.grid_states(dz, NG, sigma=SIG)
cpz = EP.LatticeDeformationPotential(dz, 0.5)
zw = np.sum(np.abs(cpz.source.unflatten(gz.u)[..., 2]) ** 2, axis=-1)
g2z = cpz.g2(gz)
r.close("ZA (z weight > 0.999): max A|g|^2 / max over all modes", float(np.max(g2z[zw > 0.999]) / np.max(g2z)), 0.0,
        atol=1e-14, source="z -> -z, linear order")
Tz, Lz = 1.0, 20.0
trz = PS.ThreePhononTriples(gz, dz, PS.cubic_bonds(sq, {1: 6.0, 2: 3.0}),
                            flexural=PS.membrane_bonds(sq, {1: 2.0, 2: 1.0}))
chz = {"normal": PS.ThreePhononChannel(trz, processes="normal", name="normal"),
       "umklapp": PS.ThreePhononChannel(trz, processes="umklapp", name="umklapp"), "b": PS.BoundaryScattering(Lz)}
S_z = EP.LatticeDrag2D(band_g, gz, cpz, Tz, phonon_channels=chz, gamma_e=0.05, window=20.0).transport()["S_drag"]
S_xy = EP.LatticeDrag2D(band_g, gst, cp_g, Tz, phonon_channels=dict(ch3, b=PS.BoundaryScattering(Lz)), gamma_e=0.05,
                        window=20.0).transport()["S_drag"]
r.true("ZA + membrane anharmonicity: S_drag(xyz) vs S_drag(xy), T = 1, L = 20", S_z > 0,
       f"ratio {S_z / S_xy:.3f}", source="Lindsay-Broido-Mingo 2010 selection rule")

# ------------------------------------------------------------------ 5. graphene (SI): Kubakaddi / Koniakhin
HBAR, EV, KB = 1.054571817e-34, 1.602176634e-19, 1.380649e-23
U_T = HBAR / (1e-3 * EV)                                       # time unit hbar/meV (s); lengths in nm
U_V = 1e-9 / U_T                                               # velocity unit (m/s)
U_RHO = HBAR ** 2 / (1e-3 * EV * 1e-18) / 1e-18                # mass per area unit (kg/m^2)
K_MEV = KB / (1e-3 * EV)                                       # k_B in meV/K
UV_K = KB / EV * 1e6                                           # k_B/e in microV/K
Dg, cg, rhog, vFg = 19e3, 2.1e4 / U_V, 7.6e-7 / U_RHO, 1e6 / U_V        # Hwang-Das Sarma 2008 parameters
Lg = 1e4                                                       # 10 micron
ng = 1e-2                                                      # 1e12 cm^-2 in nm^-2
kFg = np.sqrt(np.pi * ng)                                      # g = 4
cont_g = EP.ContinuumPhonons(cg, density=rhog)


def graphene(T_K, n=ng, D=Dg, L=Lg, gamma_e=None, n_q=pick(150, 30)):
    T = T_K * K_MEV
    kf = np.sqrt(np.pi * n)
    bandg = EP.DiracBand(vFg, vFg * kf)
    qmax = min(25 * T / cg, 1.1 * 2 * kf)
    st = EP.polar_phonon_states(cont_g, qmax / n_q, n_q, n_phi=8)
    if gamma_e is None:                                         # impurity mobility 2e4 cm^2/Vs
        tau = 2.0 * (vFg * kf * 1e-3) / (1e6) ** 2              # mu E_F / (e v_F^2), s
        gamma_e = U_T / tau
    return EP.LatticeDrag2D(bandg, st, EP.LatticeDeformationPotential(cont_g, D), T,
                            phonon_channels={"b": ConstantRate(cg / L)}, gamma_e=gamma_e, degeneracy=4), bandg


TgK = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0])
S_weak, S_herr, S_full, S_kub = [], [], [], []
for TK in TgK:
    ldw, bg = graphene(TK, D=Dg / 100)
    S_weak.append(ldw.herring() * 1e4 * UV_K)                   # weak coupling (tau_p = tau_b), exact rescaling
    ld, bg = graphene(TK)
    S_herr.append(ld.herring() * UV_K)
    S_full.append(ld.transport()["S_drag"] * UV_K)
    S_kub.append(EP.drag_thermopower_low_T(TK * K_MEV, bg, Dg, rhog, cg, Lg / cg, degeneracy=4) * UV_K)
S_weak, S_herr, S_full, S_kub = map(np.array, (S_weak, S_herr, S_full, S_kub))
i10 = int(np.flatnonzero(TgK == 10.0)[0])
r.close("graphene n = 1e12 cm^-2, L = 10 um, 1 K: S_weak / T^3 closed form", S_weak[0] / S_kub[0], 1.0, 1e-2,
        source="Kubakaddi 2009 (BG regime, T^3)")
r.close("graphene: log2 S_weak(2 K) / S_weak(1 K)", np.log2(S_weak[1] / S_weak[0]), 3.0, 2e-2,
        source="Kubakaddi 2009 / Bhargavi et al. 2017: T^3")
Sn = [graphene(1.0, n=nn, D=Dg / 100)[0].herring() for nn in (0.5e-2, 2e-2)]      # T << T_BG(0.5e12) = 40 K
r.close("graphene 1 K: S(n = 0.5e12) / S(n = 2e12)", Sn[0] / Sn[1], 2.0, 3e-2,
        source="Bhargavi-Kubakaddi-Ford 2017: n^(-1/2)")
r.true("graphene 10 K, weak coupling: |S_g| (microV/K)", 5 < S_weak[i10] < 80,
       f"{S_weak[i10]:.1f} (full coupled {S_full[i10]:.1f}; ~20 quoted for L > 10 um)",
       source="Bhargavi-Kubakaddi-Ford 2017 (order of magnitude)")
# Koniakhin-Eidelman equipartition, their parameters: D = 16 eV, rho = 6.5e-7 kg/m^2, v_s = 2e4 m/s, L = 2 um
EF, Lk, Dk, rhok, ck = 200.0, 2e3, 16e3, 6.5e-7 / U_RHO, 2e4 / U_V
kfk = EF / vFg
bandk = EP.DiracBand(vFg, EF)
Tk = 300 * K_MEV
NQK = pick(150, 30)
stk = EP.polar_phonon_states(EP.ContinuumPhonons(ck, density=rhok), 1.05 * 2 * kfk / NQK, NQK, n_phi=8)
ldk = EP.LatticeDrag2D(bandk, stk, EP.LatticeDeformationPotential(EP.ContinuumPhonons(ck, density=rhok), Dk / 100),
                       Tk, phonon_channels={"b": ConstantRate(ck / Lk)}, gamma_e=1.0, degeneracy=4)
S_eq = ldk.herring() * 1e4
S_eq_cf = EP.drag_thermopower_equipartition_dirac(Dk, rhok, vFg, kfk, Lk / ck)
# the closed form assumes C_q = 1 (here 1 - x^2/12, <x^2> = 0.05: -0.4 %) and T << E_F (here T/E_F = 0.13:
# Sommerfeld-type corrections of order (pi T / E_F)^2 / 6 ~ 3 %); graphene's v_F / 2c = 25 does not allow both better
r.close("graphene 300 K, E_F = 0.2 eV, L = 2 um: S / tau_b D^2 k_F^2 / (4 rho v_F^2)", S_eq / S_eq_cf, 1.0, 4e-2,
        source="equipartition closed form (C_q -> 1)")
M_C, a0 = 12.011 * 1.66053907e-27, 0.246                       # carbon mass (kg), a0 (nm)
S_ke = (Lk / ck) * Dk ** 2 * kfk ** 2 * a0 ** 2 / (2 * (M_C / (U_RHO * 1e-18)) * vFg ** 2)   # their Eq. (10)
r.true("graphene 300 K: Koniakhin-Eidelman Eq. (10) / Qinetic (same L D^2 E_F^2 T^0 law)", 1 < S_ke / S_eq < 10,
       f"{S_ke / S_eq:.2f} (their estimate: M/a0^2 for rho, (1 + cos)^2/4 angular factor)",
       source="Koniakhin-Eidelman 2015")
print(f"graphene: S_weak(T) = {np.array2string(S_weak, precision=3)} microV/K; S_full = "
      f"{np.array2string(S_full, precision=3)}; S_eq(300 K) = {S_eq * UV_K:.2f} microV/K, "
      f"Koniakhin-Eidelman {S_ke * UV_K:.2f}")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
ax = axs[0]
ax.loglog(Ta / TBG, Sa_old, "-", color=MUTED, lw=1.1, label="PhononDrag2D (continuum)")
ax.loglog(Ta / TBG, Sa_new, "o", color=COLOR["heat"], ms=4, label="LatticeDrag2D, LA only")
ax.set_xlabel(r"$T/T_{BG}$"); ax.set_ylabel(r"$S_{drag}$ ($k_B/q$)")
ax.set_title("(a) reduction to the continuum", fontsize=9); ax.legend(fontsize=6)
ax = axs[1]
ax.loglog(Tb / TBGl, Sb_ref, "--", color=MUTED, lw=1, label=r"Herring $T^3$ law ($c_L$ of the lattice)")
ax.loglog(Tb / TBGl, Sc_cont, ":", color=MUTED, lw=1.2, label="Herring, linear LA continuum")
ax.loglog(Tb / TBGl, Sb, "o", color=COLOR["heat"], ms=4, label="Qinetic, lattice phonons (all branches)")
ax.set_xlabel(r"$T/T_{BG}$"); ax.set_ylabel(r"$S_{drag}$ ($k_B/q$)")
ax.set_title("(b) triangular lattice, boundaries", fontsize=9); ax.legend(fontsize=6)
ax = axs[2]
for Lc, a in zip(Ls, (0.45, 0.7, 1.0)):
    ax.semilogx(Tc, Sc[Lc], "o-", color=COLOR["heat"], alpha=a, ms=3, lw=1, label=f"L = {Lc:g}")
    ax.plot(*peaks[Lc], "v", color=INK, ms=5)
ax.semilogx(Tc[::2], S_norm, "s--", color=MUTED, ms=3, lw=1, label="L = 20, normal only")
ax.set_xlabel(rf"$k_BT$ ($\omega_{{max}} = {dsq.omega_max():.2f}$)"); ax.set_ylabel(r"$S_{drag}$ ($k_B/q$)")
ax.set_title("(c) drag peak: umklapp vs boundaries", fontsize=9); ax.legend(fontsize=6)
ax = axs[3]
low = TgK <= 20
ax.loglog(TgK[low], S_kub[low], "--", color=MUTED, lw=1, label=r"$T^3$ closed form (Kubakaddi-type)")
ax.loglog(TgK, S_weak, "o", color=COLOR["heat"], ms=4, label=r"Qinetic, $\tau_p = \tau_b$")
ax.loglog(TgK, S_full, "-", color=COLOR["heat"], lw=1.3, label="Qinetic, coupled (e-ph damping, impurities)")
ax.set_xlabel("T (K)"); ax.set_ylabel(r"$|S_g|$ ($\mu$V/K)")
ax.set_title(r"(d) graphene, $n = 10^{12}$ cm$^{-2}$, L = 10 $\mu$m", fontsize=9); ax.legend(fontsize=6)
from matplotlib.ticker import NullFormatter
for ax in axs:
    ax.xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout()
save_figure(fig, "tutorial_47_lattice_drag", out)
print(f"({time.time() - t0:.0f} s)")
r.finish()
