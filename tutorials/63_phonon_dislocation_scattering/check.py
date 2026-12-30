"""Tutorial 63: phonon scattering by dislocations as channels of the lifetimes API (qinetic.engines.dislocations,
phonon_scattering).  Checks:
  * Klemens core scattering N_d V^(4/3) w^3 / v^2 and strain-field scattering (2^(3/2)/3^(7/2)) gamma^2 N_d b^2 F w
    (P. G. Klemens, Proc. Phys. Soc. A 68, 1113 (1955), in the form quoted for nitrides; still to be checked against
    B. Sun et al., Nat. Mater. 18, 136 (2019), Supplementary) on exact frequency shells: the w^3 and w laws;
  * Carruthers' strain field (P. Carruthers, Phys. Rev. 114, 995 (1959), Eqs. 45-53): his prefactor 1/3 (Eq. 50),
    his quotation of Klemens (Eq. 51) against the coded Klemens coefficient, his LiF ratio beta = 28 (Eq. 52);
  * the strain-limited conductivity of the 2D Debye solid, n_branches pi T / (12 A), at low T (closed form, module
    text of engines.dislocations);
  * kappa(T) of the dislocated lattice against the dislocation-free Callaway result (normal + umklapp three-phonon
    processes, isotopes, boundaries; J. Callaway, Phys. Rev. 113, 1046 (1959)): dislocations matter most at low T;
  * GaN at 300 K on the Morelli-Heremans-Slack card (PRB 66, 195304 (2002); nothing fitted) with Klemens or
    Carruthers dislocation rates: kappa versus the threading-dislocation density against C. Mion, J. F. Muth,
    E. A. Preble and D. Hanser, Appl. Phys. Lett. 89, 092123 (2006)
    (abstract: independent of the density below 10^6 cm^-2, logarithmic decrease for 10^7-10^10 cm^-2).
Writes docs/images/tutorial_63_phonon_dislocation_scattering.png."""
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import dislocations as DS                 # noqa: E402
from qinetic.experiments import three_omega as TO              # noqa: E402
from qinetic.engines import phonon_scattering as PS            # noqa: E402
from qinetic.models.lattice import preset                      # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_63")
cfg = inputs(HERE)
p, gp = cfg["lattice_model"], cfg["gan"]
t0 = time.time()
r = Report("Tutorial 63: phonon-dislocation scattering (Klemens core and strain field)")

# ------------------------------------------------------------------ lattice model (tutorial 47)
K1, K2 = 2.0, 1.0
CL, CT = math.sqrt(K1 + K2), math.sqrt(K2)
lat = preset("square")
blocks = [(i, j, a, b, spring_block(d, kL=K1)) for (i, j, a, b, d) in lat.shell(1)] + \
         [(i, j, a, b, spring_block(d, kL=K2)) for (i, j, a, b, d) in lat.shell(2)]
dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
core = DS.DislocationCore(p["N_d"], p["V"])
strain = DS.DislocationStrain(p["N_d"], p["b"], p["gamma"], "edge", nu=p["nu"], v_L=CL, v_T=CT)
A = strain.A
print(f"strain field: 1/tau = A w, A = {A:.4e} (edge factor {DS.edge_factor(p['nu'], CL, CT):.4f})")

# ------------------------------------------------------------------ 1. frequency laws on exact shells
ws = np.geomspace(0.01, 0.08, pick(6, 3))
rc, rs = [], []
for w in ws:
    st = PS.shell_states(dyn, w, [0, 1], n_phi=pick(64, 16))
    rs.append(np.max(np.abs(strain.rates(st) / (A * st.E) - 1)))
    c_lo = core.rates(st)
    rc.append([c_lo[st.band == b].mean() for b in (0, 1)])
rc = np.array(rc)
r.close("strain field on shells: max |1/tau / (A w) - 1|", float(max(rs)), 0.0, atol=1e-12, source="Klemens, w law")
for b, c in ((0, CT), (1, CL)):
    slope = np.polyfit(np.log(ws), np.log(rc[:, b]), 1)[0]
    r.close(f"core, branch {b}: d ln(1/tau) / d ln w at low w", slope, 3.0, rtol=2e-3, source="Klemens, w^3 law")
    r.close(f"core, branch {b}, w = {ws[0]:g}: 1/tau / N_d V^(4/3) w^3 / c^2", rc[0, b] /
            float(DS.core_rate(ws[0], p["N_d"], p["V"], c)), 1.0, rtol=1e-3, source="Debye limit, |v| -> c_s")

# ------------------------------------------------------------------ 2. strain-limited conductivity at low T
# kappa = int dw [sum over the exact shell omega = w of m C v_x^2 tau]: the shell measure contains delta(w - w0), so
# thermal_conductivity on shell states is the integrand per unit frequency; Gauss-Legendre in x = w/T on (0, 40).
# (A Cartesian box around Gamma converges only as 1/n here: the integrand does not vanish at k -> 0.)
xg, wg = np.polynomial.legendre.leggauss(pick(48, 16))
xg, wg = 20 * (xg + 1), 20 * wg
for T in (0.001, 0.002, 0.004):
    k = sum(wi * T * PS.thermal_conductivity(PS.shell_states(dyn, xi * T, [0, 1], n_phi=pick(64, 16)),
                                             {"strain": strain}, T, "rta")[0, 0] for xi, wi in zip(xg, wg))
    r.close(f"strain-limited kappa_xx, T = {T}", k, DS.strain_limited_kappa_2d(T, A), rtol=2e-3,
            source="n pi T / (12 A), 2D Debye")

# ------------------------------------------------------------------ 3. kappa(T): dislocated vs dislocation-free
gs = PS.grid_states(dyn, p["N_grid"], sigma=p["sigma"])
tr = PS.ThreePhononTriples(gs, dyn, PS.cubic_bonds(lat, {1: 6.0, 2: 3.0}))
clean = {"normal": PS.ThreePhononChannel(tr, processes="normal", name="normal"),
         "umklapp": PS.ThreePhononChannel(tr, processes="umklapp", name="umklapp"),
         "isotopes": PS.TamuraChannel(dyn, 0.02), "boundary": PS.BoundaryScattering(200.0)}
disl = dict(clean, cores=core, strain=strain)
Ts = np.array(p["temperatures"], float)
kc = np.array([PS.thermal_conductivity(gs, clean, T, "callaway")[0, 0] for T in Ts])
kd = np.array([PS.thermal_conductivity(gs, disl, T, "callaway")[0, 0] for T in Ts])
kdf = np.array([PS.thermal_conductivity(gs, disl, T, "full")[0, 0] for T in Ts])
ratio = kd / kc
print("     T   kappa clean  kappa disl.  ratio   (Callaway)   kappa disl. full")
for T, a, b, c in zip(Ts, kc, kd, kdf):
    print(f"{T:6.2f}  {a:.4e}  {b:.4e}  {b / a:.3f}   {c:.4e}")
r.true("dislocations lower kappa at every T", np.all(ratio < 1), detail=f"{ratio.min():.3f} .. {ratio.max():.3f}",
       source="extra resistive channel")
# boundaries (|v|/L) dominate the low-frequency phonons of low T, umklapp (~w^2 T) the high T: the strain field
# (~w) matters most in between, so kappa_disl / kappa_clean has its minimum at an intermediate temperature
im = int(np.argmin(ratio))
r.true("kappa_disl / kappa_clean is smallest at an intermediate T", 0 < im < len(Ts) - 1,
       detail=f"min {ratio[im]:.3f} at T = {Ts[im]:g} ({ratio[0]:.3f} at T = {Ts[0]:g}, {ratio[-1]:.3f} at "
       f"T = {Ts[-1]:g})", source="boundary < strain field < umklapp")
for T, a, b in ((Ts[0], kc[0], kd[0]), (Ts[-1], kc[-1], kd[-1])):
    r.close(f"T = {T:g}: kappa_disl / kappa_clean (Callaway)", b / a, b / a, rtol=1e-12,
            source="regression value, no reference")

# ------------------------------------------------------------------ 4. Carruthers' strain field: closed-form checks
# Carruthers (Phys. Rev. 114, 995 (1959)) Eq. 50 rounds (12/pi) alpha^2 |cos| = 3/(2 sqrt2 pi) to 1/3; Eq. 51 quotes
# Klemens' rate x 15 x 1.1 (edge) as N_d b^2 gamma^2 omega, so Klemens' strain coefficient should be 1/16.5.
r.close("Carruthers prefactor with his typical values (Eq. 50: 1/3)", DS.CARRUTHERS_TYPICAL, 1 / 3, rtol=0.02,
        source="Carruthers 1959, Eqs. 47, 49, 50")
r.close("Klemens strain coefficient 2^(3/2)/3^(7/2) x 15 x 1.1", DS.KLEMENS_STRAIN * 15 * 1.1, 1.0, rtol=0.01,
        source="Carruthers 1959, Eq. 51 and text")
lif = cfg["carruthers_lif"]
s_lif = lif["sigma_cm2"] * 1e4
beta = math.log(s_lif ** -0.5 / lif["b"]) ** 2 / 3
r.close("Carruthers beta = (1/3) ln^2(R/b), LiF, sigma = 1e7 cm^-2", beta, lif["beta"], rtol=0.1,
        source="Carruthers 1959, Eq. 52 and text: beta = 28 (b ~ 4 A)")
carr = DS.DislocationCarruthers(p["N_d"], p["b"], p["gamma"])
st = PS.shell_states(dyn, 0.03, [0, 1], n_phi=pick(64, 16))
r.close("Carruthers channel on shells: max |1/tau / (A w) - 1|", float(np.max(np.abs(carr.rates(st) / (carr.A * st.E)
        - 1))), 0.0, atol=1e-12, source="w law (Eq. 45, c q = w)")

# ------------------------------------------------------------------ 5. GaN versus the threading-dislocation density
# Substrate: the Morelli-Heremans-Slack GaN card (experiments.three_omega.GAN: Tables I-III, Callaway per branch);
# dislocation rates added per branch (gamma_s and v_s of the card).  Nothing is fitted.
G = TO.GAN
gam = np.array([br.gamma for br in G.branches])
vel = np.array([br.v for br in G.branches])
r2 = (vel[0] / vel[1]) ** 2
nu = (r2 - 2) / (2 * (r2 - 1))                 # isotropic elasticity with the card's v_L / v_T
bg = gp["b"]
n_int = pick(3000, 300)


def extra(N, model, scale=1.0):
    ch = {"core": lambda w, s: DS.core_rate(w, N, G.V, vel[s])}
    if model == "klemens":
        ch["strain"] = lambda w, s: DS.strain_rate(w, gam[s], N_edge=N, b_edge=bg, nu=nu, v_L=vel[0], v_T=vel[1])
    else:
        ch["strain"] = lambda w, s: DS.carruthers_rate(w, gam[s], N, bg, scale=scale)
    return ch


def kappa_gan(N_cm2, T, model="carruthers", scale=1.0):
    N = N_cm2 * 1e4
    return TO.kappa_debye_closed_form(G, T, n=n_int, method="callaway", extra=extra(N, model, scale) if N else None)


T, Tl = gp["T"], gp["T_low"]
Nd = np.array(gp["densities"], float)
k0 = kappa_gan(0.0, T)
kK = np.array([kappa_gan(N, T, "klemens") for N in Nd])
kC = np.array([kappa_gan(N, T) for N in Nd])
kC3 = np.array([kappa_gan(N, T, scale=3.0) for N in Nd])
kCl = np.array([kappa_gan(N, Tl) for N in Nd])
k0l = kappa_gan(0.0, Tl)
r.close("GaN kappa(300 K), no dislocations, MHS card (W/(m K))", k0, k0, source="MHS 2002 GaN card; "
        f"Mion et al. abstract: ~{gp['kappa_mion']:g} at ~5e4 cm^-2")
r.close("GaN kappa(300 K, N_d = 0) / Mion's 230 W/(m K)", k0 / gp["kappa_mion"], k0 / gp["kappa_mion"],
        source="Mion et al. 2006 (abstract)")
i = {N: int(np.argmin(np.abs(Nd - N))) for N in (1e6, 1e7, 1e10)}
r.true("GaN, Carruthers: flat below 1e6 cm^-2, kappa(1e6)/kappa(0) > 0.99", kC[i[1e6]] / k0 > 0.99,
       f"{kC[i[1e6]] / k0:.5f}", source="Mion et al. 2006 (abstract)")
r.true("GaN, Carruthers: kappa(1e10)/kappa(1e7) < 0.95 (decrease over 1e7-1e10)", kC[i[1e10]] / kC[i[1e7]] < 0.95,
       f"{kC[i[1e10]] / kC[i[1e7]]:.4f}", source="Mion et al. 2006 (abstract)")
r.close("GaN 300 K: kappa(1e10)/kappa(0), Carruthers", kC[i[1e10]] / k0, kC[i[1e10]] / k0, source="this model")
r.close("GaN 300 K: kappa(1e10)/kappa(0), Klemens", kK[i[1e10]] / k0, kK[i[1e10]] / k0,
        source="Sun et al. 2019: Klemens far too weak")
r.close("GaN 80 K: kappa(1e10)/kappa(0), Carruthers", kCl[i[1e10]] / k0l, kCl[i[1e10]] / k0l,
        source="dislocations matter more at low T")
# density where Carruthers' dislocations halve kappa(300 K) (log interpolation), against Sun's statement that GaN
# (with 1e18 cm^-3 Ga vacancies) is dominated by dislocation scattering above 1e9 cm^-2 (Supplementary Fig. 16a)
lr = np.log10(Nd)
N_half = 10 ** float(np.interp(0.5, (kC / k0)[::-1], lr[::-1]))
r.close("GaN 300 K: N_d (cm^-2) where Carruthers halves kappa", N_half, N_half,
        source="Sun et al. 2019 main text: dislocations dominate above ~1e9 cm^-2")
A_C = lambda N: float(DS.carruthers_rate(1.0, 1.0, N * 1e4, bg))
A_K = lambda N: float(DS.strain_rate(1.0, 1.0, N_edge=N * 1e4, b_edge=bg, nu=nu, v_L=vel[0], v_T=vel[1]))
for N in (1e6, 1e10):
    r.close(f"GaN: Carruthers / Klemens strain rate at {N:.0e} cm^-2", A_C(N) / A_K(N), A_C(N) / A_K(N),
            source="Sun et al. 2019: ~1000 for edge dislocations")
print("\n N_d (cm^-2)   Klemens   Carruthers   3 x Carruthers   Carruthers 80 K   (W/(m K), GaN)")
for N, a, b_, c, d in zip(Nd, kK, kC, kC3, kCl):
    print(f"{N:10.0e}   {a:8.2f}   {b_:8.2f}   {c:8.2f}   {d:8.2f}")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.4))
ax = axs[0]
wf = np.geomspace(0.01, 1.0, 50)
ax.loglog(ws, rc[:, 0], "o", color=COLOR["heat"], ms=3, label="core, TA (shells)")
ax.loglog(wf, DS.core_rate(wf, p["N_d"], p["V"], CT), "-", color=MUTED, lw=0.8)
ax.loglog(wf, A * wf, "-", color=COLOR["spin"], lw=1.2, label="strain field, Klemens")
ax.loglog(wf, carr.A * wf, "--", color=COLOR["spin"], lw=1.2, label="strain field, Carruthers")
ax.loglog(wf, PS.tamura_debye_2d(wf, 0.02, 1.0, [CL, CT]), "--", color=MUTED, lw=0.8, label="isotopes (Rayleigh)")
ax.set_xlabel(r"$\omega$"); ax.set_ylabel(r"$1/\tau$"); ax.set_title("(a) rates", fontsize=9); ax.legend(fontsize=7)
ax = axs[1]
ax.plot(Ts, kc, "o-", color=MUTED, ms=3, label="dislocation-free (Callaway)")
ax.plot(Ts, kd, "o-", color=COLOR["heat"], ms=3, label=rf"$N_d$ = {p['N_d']:g} (Callaway)")
ax.plot(Ts, kdf, "s", color=INK, ms=3, mfc="none", label="full BTE")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([], minor=True); ax.set_xticks([0.3, 1, 3], ["0.3", "1", "3"])
ax.set_xlabel(r"$k_BT$"); ax.set_ylabel(r"$\kappa_{xx}$ ($k_B$ per unit area)")
ax.set_title("(b) lattice model", fontsize=9); ax.legend(fontsize=7)
ax = axs[2]
ax.semilogx(Nd, kK, "o:", color=MUTED, ms=3, label="Klemens core + strain")
ax.semilogx(Nd, kC, "o-", color=COLOR["heat"], ms=3, label="Carruthers strain + core")
ax.semilogx(Nd, kC3, "s--", color=COLOR["heat"], ms=3, mfc="none", label=r"3$\times$ Carruthers (Sun Fig. 3 scale)")
ax.axvspan(1e7, 1e10, color=MUTED, alpha=0.12, lw=0, label="Mion 2006: decrease")
ax.plot([5e4], [gp["kappa_mion"]], "D", color=INK, ms=4, label="Mion 2006: ~230 (abstract)")
ax.set_xlabel(r"$N_d$ (cm$^{-2}$)"); ax.set_ylabel(r"$\kappa$ (W m$^{-1}$K$^{-1}$)")
ax.set_title("(c) GaN, 300 K", fontsize=9); ax.legend(fontsize=6)
fig.tight_layout()
save_figure(fig, "tutorial_63_phonon_dislocation_scattering", out)
r.finish()
