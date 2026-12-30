"""Tutorial 47, more electron-phonon and drag couplings against publications.
  * two flexural phonons (Mariani-von Oppen vertex) in suspended graphene: resistivity rho ~ T^2 of a free membrane,
    T^4 under tension, and the mobility coefficient 1/mu = gamma T^2 against E. V. Castro et al., PRL 105, 266601
    (2010); the two-ZA Herring drag against the LA drag (engines.flexural_two_phonon);
  * optical deformation potentials and Frohlich coupling of MoS2: rates and RTA mobility of K. Kaasbjerg,
    K. S. Thygesen and K. W. Jacobsen, PRB 85, 115317 (2012);
  * static screening of the deformation potential: the low-T Herring drag of graphene goes from T^3 to T^5 (K. S.
    Bhargavi, S. S. Kubakaddi and C. J. B. Ford, arXiv:1704.00210), with LatticeDrag2D;
  * magnon drag: the hydrodynamic formula of S. J. Watzman et al., PRB 94, 144407 (2016) for Fe and Co.
Conventions: hbar = k_B = e = 1 inside, SI or practical units in the table.  Writes
docs/images/tutorial_47_drag_couplings.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import electron_phonon as EP              # noqa: E402
from qinetic.engines import flexural_two_phonon as F2          # noqa: E402
from qinetic.engines.lifetimes import ConstantRate             # noqa: E402
from qinetic.models import mos2_kaasbjerg as MO               # noqa: E402

out = results_folder("tutorial_47")
t0 = time.time()
r = Report("Tutorial 47: flexural, optical, screened and magnon drag couplings")
QE, KB = 1.602176634e-19, 8.617333262e-5
UVK = 86.17333262                                          # k_B / e in uV/K

# ------------------------------------------------------------------ 1. two-ZA scattering in suspended graphene
P = F2.graphene_castro_parameters()
D2 = P["g"] ** 2 / 2 + P["g2"] ** 2
KW = dict(n_q1=pick(160, 32), n_chi=pick(256, 48), n_t=pick(48, 12))


def membrane(n_cm2, q_c, tension=0.0):
    kF = np.sqrt(np.pi * n_cm2 * 1e-16)
    return F2.FlexuralTwoPhonon(P["kappa"], P["density"], P["v_F"], kF, g=P["g"], g2=P["g2"], tension=tension,
                                v_L=P["v_L"], q_c=q_c)


def gamma_si(mb, TK):
    """1/mu / T^2 in V s / (m^2 K^2)."""
    T = KB * TK
    rho = mb.resistivity(T, **KW) * F2.HBAR_OVER_E2
    return mb.density_e * 1e20 * QE * rho / TK ** 2


r.close("one LA phonon, same measure: rho / (pi D^2 T / 4 rho c^2 v_F^2), T = 50 T_BG",
        F2.one_phonon_dirac_resistivity(1.0, 1.0, 1.0, 0.01, 1.0, 1.0) / (np.pi * 1.0 / (4 * 1e-4)), 1.0, 2e-3,
        source="Hwang-Das Sarma 2008")
TK = np.array([10, 20, 40, 70, 100, 150, 200, 300.0])
n0 = 1e12
rho_free = np.array([membrane(n0, 1e-3).resistivity(KB * T, **KW) for T in TK]) * F2.HBAR_OVER_E2
rho_str = np.array([membrane(n0, 1e-3, tension=1e-2).resistivity(KB * T, **KW) for T in TK]) * F2.HBAR_OVER_E2
sl = np.log(rho_free[-1] / rho_free[-4]) / np.log(TK[-1] / TK[-4])
r.close("free membrane: d ln rho / d ln T (100-300 K)", sl, 2.0, 0.05, source="Castro et al. 2010: T^2")
# strain 1e-2: c = sqrt(ubar) v_L, T^4 window c 2 k_F << T << c^2 / alpha (6 - 70 K at n = 1e12)
sl_lo = np.log(rho_str[1] / rho_str[0]) / np.log(TK[1] / TK[0])
r.true("strain 1e-2: d ln rho / d ln T at 10-20 K above 3 (T^4 regime)", sl_lo > 3, f"{sl_lo:.2f}",
       source="Castro et al. 2010, Fig. 2b")
# mobility coefficient gamma = 1 / (mu T^2) and its dependence on the infrared cutoff
gam_castro = 2.96e-6                                     # Castro et al. estimate without the logarithm
gams = {}
for qc in (1e-4, 1e-3, 1e-2):
    for n in (1e11, 1e12):
        gams[qc, n] = gamma_si(membrane(n, qc), 200.0)
print("gamma (V s / m^2 K^2) at 200 K: " + ", ".join(f"q_c = {k[0]:g}/A, n = {k[1]:g}: {v:.3g}"
                                                     for k, v in gams.items()))
print(f"gamma / Castro estimate {gam_castro:g} (experiment 3.3e-6, 6.2e-6): "
      + ", ".join(f"{v / gam_castro:.2f}" for v in gams.values()))
# Castro et al. Eq. (5) evaluated numerically: equal to our process (a) (absorb one, emit one); process (b) (absorb
# or emit both, Mariani-von Oppen Eq. (26)) doubles it at T >> T_BG.  Eq. (7) is not the asymptote of Eq. (5).
kF0 = np.sqrt(np.pi * n0 * 1e-16)
for qc in (1e-3, 1e-4):
    mb = membrane(n0, qc)
    T = KB * 200
    ra, rb = mb.scattering_rate(T, types=("a",), **KW), mb.scattering_rate(T, types=("b",), **KW)
    r5 = mb.castro_eq5_rate(T)
    r.close(f"two-ZA, q_c = {qc:g}/A, 200 K: process (a) / Castro Eq. (5)", ra / r5, 1.0, 2e-3,
            source="Castro et al. 2010, Eq. (5)")
    r.close(f"two-ZA, q_c = {qc:g}/A, 200 K: process (b) / process (a)", rb / ra, 1.0, 2e-3,
            source="Mariani-von Oppen 2010, Eq. (26): all four processes")
    r7 = F2.castro_rate(T, D2, P["kappa"], P["v_F"], kF0, mb.omega(qc))
    print(f"q_c = {qc:g}/A: Eq. (5) / Eq. (7) = {r5 / r7:.3f} (the two slips of Eq. (7) partly compensate)")
unit = D2 * (KB * 200) ** 2 / (np.pi * P["kappa"] ** 2 * P["v_F"] * kF0)
e5 = {qc: membrane(n0, qc).castro_eq5_rate(KB * 200) for qc in (1e-4, 1e-5)}
r.close("Castro Eq. (5): d(1/tau)/d ln(1/q_c) in D^2 T^2 / (pi kappa^2 v_F k_F)",
        (e5[1e-5] - e5[1e-4]) / np.log(10) / unit, 1 / 16, 2e-3, source="asymptote of Eq. (5) (ours: 1/8)")
mb = membrane(n0, 1e-4)
r.close("Castro Eq. (5): [1/tau(300 K) / 1/tau(100 K)] / 9 (no ln T)",
        mb.castro_eq5_rate(KB * 300) / mb.castro_eq5_rate(KB * 100) / 9, 1.0, 2e-3, source="Castro et al. 2010, Eq. (5)")
# two-ZA Herring drag vs the LA drag at 300 K, L = 10 um (tau_p = L / v)
Lb = 1e5                                                    # A
mb = membrane(n0, 1e-3)
S_za = mb.drag_thermopower(KB * 300, lambda q: Lb / np.maximum(mb.velocity(q), 1e-30), **KW) * UVK
cLA = MO.nat_velocity(2.1e4)
S_la = EP.drag_thermopower_equipartition_dirac(20.0, P["density"], P["v_F"], mb.k_F, Lb / cLA) * UVK
print(f"graphene 300 K, n = 1e12, L = 10 um: two-ZA drag {S_za:.3g} uV/K, LA drag (D = 20 eV) {S_la:.3g} uV/K")

# ------------------------------------------------------------------ 2. MoS2: optical deformation potentials
n_mos2 = 1e11 * 1e-16
Tm = np.array([100, 150, 200, 250, 300, 350, 400.0])
mob = {}
for parts in (("ac",), ("ac", "odp0", "odp1"), ("ac", "odp0", "odp1", "fr")):
    vals = []
    for T in Tm:
        rate, mass, Tn = MO.mos2_rate(T, parts)
        mu = EP.chemical_potential_2d(n_mos2, mass, Tn, degeneracy=4)
        vals.append(EP.rta_mobility_2d(Tn, mass, rate, mu=mu, n_E=3000, top=40.0) * MO.MU_CM2)
    mob[parts] = np.array(vals)
full = mob[("ac", "odp0", "odp1", "fr")]
SRC_K = "Kaasbjerg et al. 2012"
r.close("MoS2 mobility at 300 K (cm^2/Vs)", full[Tm == 300][0], 410, 0.1, source=SRC_K)
r.close("MoS2 mobility at 100 K (cm^2/Vs)", full[Tm == 100][0], 2450, 0.1, source=SRC_K)
gam = -np.log(full[Tm == 350][0] / full[Tm == 250][0]) / np.log(350 / 250)
r.close("MoS2: mu ~ T^-gamma near room temperature", gam, 1.69, 0.05, source=SRC_K)
rate, mass, Tn = MO.mos2_rate(300, ("odp0",))
r.close("MoS2 zeroth-order ODP rate above threshold, 300 K (1e12/s)",
        rate(np.array([0.1]))[0] / MO.HBAR_EVS / 1e12, 7.0, 0.1, source=SRC_K + ", Fig. 6")

# ------------------------------------------------------------------ 3. screening: T^3 -> T^5 (dimensionless)
c, rho, D, vF, Lc, ag = 0.02, 1.0, 0.002, 1.0, 200.0, 10.0
cont = EP.ContinuumPhonons(c, density=rho)
band = EP.DiracBand(vF, 1.0)
qTF = 4 * ag
Tsc = np.array([1e-4, 2e-4, 4e-4, 8e-4])
Sb, Ss = [], []
for T in Tsc:
    st = EP.polar_phonon_states(cont, T / (4 * c), pick(100, 24), n_phi=8)
    kw = dict(phonon_channels={"b": ConstantRate(c / Lc)}, gamma_e=1.0, degeneracy=4)
    Sb.append(EP.LatticeDrag2D(band, st, EP.LatticeDeformationPotential(cont, D), T, **kw).herring())
    Ss.append(EP.LatticeDrag2D(band, st, EP.LatticeDeformationPotential(cont, D, screening=EP.thomas_fermi_2d(qTF)),
                               T, **kw).herring())
Sb, Ss = np.abs(Sb), np.abs(Ss)
r.close("screened Herring drag: d ln S / d ln T", np.log(Ss[-1] / Ss[0]) / np.log(Tsc[-1] / Tsc[0]), 5.0, 0.02,
        source="Bhargavi-Kubakaddi-Ford 2017: T^5")
r.close("screened / bare drag at T = 2e-4 vs (20 pi^2/7)(T/c q_TF)^2", Ss[1] / Sb[1],
        EP.screened_drag_ratio_low_T(Tsc[1], c, qTF), 0.02, source="closed form")
# graphene on SiO2 (kappa = 2.45), n = 1e12: the closed-form suppression at 0.1 and 1 K
kF_g = np.sqrt(np.pi * 1e12 * 1e-16)
qTF_g = 4 * 14.40 / (2.45 * P["v_F"]) * kF_g                       # e^2 = 14.40 eV A
for T in (0.1, 1.0):
    print(f"graphene n = 1e12, T = {T} K: S_screened / S_bare = {EP.screened_drag_ratio_low_T(KB * T, cLA, qTF_g):.2e}")

# ------------------------------------------------------------------ 4. magnon drag (Watzman et al. 2016)
TT = np.linspace(2, 300, pick(150, 8))
fe = EP.magnon_drag_thermopower_3d(KB * TT, 2.7e-21, 2.36e27) * UVK
co = EP.magnon_drag_thermopower_3d(KB * TT, 4.3e-21, 8.1e27) * UVK
r.close("Fe: alpha_md(10 K) (uV/K), D = 2.7e-21 eV m^2", float(np.interp(10, TT, fe)), 0.5, 0.05,
        source="Watzman et al. 2016, Fig. 3 (dashed)")
r.close("Co: alpha_md(100 K) (uV/K), D = 4.3e-21 eV m^2", float(np.interp(100, TT, co)), 2.3, 0.05,
        source="Watzman et al. 2016, Fig. 3 (dashed)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
ax = axs[0]
ax.loglog(TK, rho_free, "o-", color=COLOR["heat"], ms=3, lw=1.2, label="two-ZA, free membrane")
ax.loglog(TK, rho_str, "s--", color=COLOR["heat"], alpha=0.6, ms=3, lw=1, label=r"strain $\bar u = 10^{-2}$")
ax.loglog(TK, rho_free[-1] * (TK / TK[-1]) ** 2, ":", color=MUTED, lw=1, label=r"$T^2$")
ax.set_xlabel("T (K)"); ax.set_ylabel(r"$\rho$ ($\Omega$)")
ax.set_title(r"(a) graphene, $n = 10^{12}$ cm$^{-2}$, $q_c = 10^{-3}$/Å", fontsize=9); ax.legend(fontsize=6)
ax = axs[1]
lab = {("ac",): "acoustic", ("ac", "odp0", "odp1"): "+ optical DP", ("ac", "odp0", "odp1", "fr"): "+ Fröhlich"}
for (k, v), a in zip(mob.items(), (0.4, 0.7, 1.0)):
    ax.loglog(Tm, v, "o-", color=COLOR["heat"], alpha=a, ms=3, lw=1.2, label=lab[k])
ax.loglog([100, 300], [2450, 410], "s", color=MUTED, ms=6, label="Kaasbjerg et al. 2012")
ax.set_xlabel("T (K)"); ax.set_ylabel(r"$\mu$ (cm$^2$/Vs)")
ax.set_title(r"(b) MoS$_2$, $n = 10^{11}$ cm$^{-2}$", fontsize=9); ax.legend(fontsize=6)
ax = axs[2]
ax.loglog(Tsc / c, Sb, "o-", color=COLOR["heat"], ms=3, lw=1, label="bare")
ax.loglog(Tsc / c, Ss, "s-", color=COLOR["heat"], alpha=0.6, ms=3, lw=1, label="Thomas-Fermi screened")
ax.loglog(Tsc / c, Sb * EP.screened_drag_ratio_low_T(Tsc, c, qTF), ":", color=MUTED, lw=1,
          label=r"bare $\times\,(20\pi^2/7)(T/cq_{TF})^2$")
ax.set_xlabel(r"$T / c$ (thermal $q$)"); ax.set_ylabel(r"$S_{drag}$ ($k_B/e$)")
ax.set_title(r"(c) screening: $T^3 \to T^5$", fontsize=9); ax.legend(fontsize=6)
ax = axs[3]
ax.plot(TT, fe, "-", color=COLOR["spin"], lw=1.3, label="Fe (Watzman Eq. 2)")
ax.plot(TT, co, "--", color=COLOR["spin"], lw=1.3, label="Co")
ax.plot([10, 100], [0.5, 2.3], "s", color=MUTED, ms=5, label="their Fig. 3 (dashed)")
ax.set_xlabel("T (K)"); ax.set_ylabel(r"$\alpha_{md}$ ($\mu$V/K)")
ax.set_title("(d) magnon drag", fontsize=9); ax.legend(fontsize=6)
fig.tight_layout()
save_figure(fig, "tutorial_47_drag_couplings", out)
print(f"({time.time() - t0:.0f} s)")
r.finish()
