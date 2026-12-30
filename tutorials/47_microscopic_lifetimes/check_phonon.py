"""Tutorial 47, phonon part: phonon lifetimes as channels of engines.lifetimes and the lattice thermal conductivity
(qinetic.engines.phonon_scattering).  Model: in-plane phonons of the square lattice, central springs k1 = 2 (nearest)
and k2 = 1 (next nearest), m = 1: isotropic sound, c_L = sqrt 3, c_T = 1; cubic bond stretching (FPU-alpha bonds)
lambda1 = 6, lambda2 = 3.  Checks:
  * Tamura mass disorder (PRB 27, 858 (1983)) on exact frequency shells: 1/tau = (pi/4) g w^2 DOS(w) (C4) and the
    Rayleigh law (g A_c/8) w^3 (1/c_L^2 + 1/c_T^2) at low frequency (w^{d+1}, d = 2);
  * Casimir boundary scattering: kappa = (3 zeta(3)/2 pi) L T^2 sum_s 1/c_s at low T (the T^d law), and its
    specularity factor (1 + p)/(1 - p);
  * three-phonon normal and umklapp processes (golden rule, Togo et al. PRB 91, 094306 (2015)): crystal momentum
    conservation of the normal processes, symmetry and positivity of the collision operator (Chaput, PRL 110, 265506
    (2013)), the classical high-T law kappa ~ 1/T, the freezing out of umklapp processes ~ exp(-theta/bT);
  * kappa(T) from the RTA, the Callaway model (Phys. Rev. 113, 1046 (1959)) and the full linearized Boltzmann
    equation: normal processes are resistive in the RTA only, so it underestimates kappa where they dominate;
    Callaway and full agree in the drift limit.
Conventions: hbar = k_B = 1, lattice constant 1, kappa per unit area (2D), frequencies in sqrt(k1/m) / sqrt 2.
Writes docs/images/tutorial_47_phonon.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import phonon_scattering as PS            # noqa: E402
from qinetic.models.lattice import preset                      # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

out = results_folder("tutorial_47")
t0 = time.time()
r = Report("Tutorial 47 (phonons): Tamura, Casimir and three-phonon lifetimes, kappa from RTA, Callaway and full BTE")

# ------------------------------------------------------------------ model and parameters
K1, K2, LAM1, LAM2 = 2.0, 1.0, 6.0, 3.0
G_ISO, L_B = 0.02, 200.0                 # mass variance (Tamura g) and sample size (lattice constants)
N_GRID, SIGMA = pick(45, 9), 0.1                 # three-phonon grid (odd: no k point on the zone boundary), delta width
CL, CT = np.sqrt(K1 + K2), np.sqrt(K2)
lat = preset("square")
blocks = [(i, j, a, b, spring_block(d, kL=K1)) for (i, j, a, b, d) in lat.shell(1)] + \
         [(i, j, a, b, spring_block(d, kL=K2)) for (i, j, a, b, d) in lat.shell(2)]
dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
wmax = dyn.omega_max()

# ------------------------------------------------------------------ 1. Tamura: exact shells
tam = PS.TamuraChannel(dyn, G_ISO)
w_shell = np.geomspace(0.01, 1.2, pick(14, 7))          # (indices 0, 6, -1 and :4 used below)
tau_shell = []
for w in w_shell:
    st = PS.shell_states(dyn, w, [0, 1], n_phi=pick(128, 24))
    rt = tam.rates(st)
    dos = st.cell_area * st.m.sum()
    tau_shell.append([rt[st.band == 0].mean(), rt[st.band == 1].mean()])
    if w in (w_shell[0], w_shell[6], w_shell[-1]):
        r.close(f"Tamura, w = {w:.3g}: 1/tau (both branches) / (pi/4) g w^2 DOS",
                np.max(np.abs(rt / (0.25 * np.pi * G_ISO * w ** 2 * dos) - 1)), 0.0, atol=1e-9,
                source="Tamura 1983, C4 average")
tau_shell = np.array(tau_shell)
r.close("Tamura, w = 0.01: 1/tau", tau_shell[0, 0], PS.tamura_debye_2d(0.01, G_ISO, 1.0, [CL, CT]), rtol=1e-4,
        source="Rayleigh, (g A_c/8) w^3 sum 1/c^2")
slope = np.polyfit(np.log(w_shell[:4]), np.log(tau_shell[:4, 0]), 1)[0]
r.close("Tamura: d ln(1/tau) / d ln w at low w", slope, 3.0, rtol=2e-3, source="w^{d+1}, d = 2")

# ------------------------------------------------------------------ 2. Casimir boundary scattering
bnd = PS.BoundaryScattering(L_B)
T_box = [0.005, 0.01, 0.02]
for T in T_box:
    st = PS.box_states(dyn, K=20 * T / CT, n=pick(240, 40))
    k = PS.thermal_conductivity(st, {"boundary": bnd}, T, "rta")[0, 0]
    r.close(f"Casimir, T = {T}: kappa_xx", k, PS.casimir_kappa_2d(T, L_B, [CL, CT]), rtol=2e-3,
            source="(3 zeta(3)/2 pi) L T^2 sum 1/c")
st = PS.box_states(dyn, K=20 * 0.01 / CT, n=pick(240, 40))
kp = PS.thermal_conductivity(st, {"b": PS.BoundaryScattering(L_B, 0.5)}, 0.01, "rta")[0, 0]
r.close("Casimir, specularity p = 0.5: kappa / kappa(p = 0)", kp / PS.thermal_conductivity(
    st, {"b": bnd}, 0.01, "rta")[0, 0], 3.0, rtol=1e-12, source="(1 + p)/(1 - p)")

# ------------------------------------------------------------------ 3. three-phonon scattering on the grid
gs = PS.grid_states(dyn, N_GRID, sigma=SIGMA)
bonds = PS.cubic_bonds(lat, {1: LAM1, 2: LAM2})
tr = PS.ThreePhononTriples(gs, dyn, bonds)
print(f"grid {N_GRID}^2: {gs.P} modes, {len(tr.A)} decay triples ({tr.umklapp.mean():.0%} umklapp), "
      f"{time.time() - t0:.0f} s")
chN = PS.ThreePhononChannel(tr, processes="normal", name="normal")
chU = PS.ThreePhononChannel(tr, processes="umklapp", name="umklapp")
T = 1.0
CN, CU = tr.matrix(T, "normal"), tr.matrix(T, "umklapp")
q = gs.q[:, 0]
r.close("normal processes: |C_N q_x| / |C_N| |q_x|", np.linalg.norm(CN @ q) / (np.linalg.norm(CN) * np.linalg.norm(q)),
        0.0, atol=1e-13, source="crystal momentum conserved")
r.true("umklapp processes: |C_U q_x| / |C_U| |q_x|", np.linalg.norm(CU @ q) / (np.linalg.norm(CU) * np.linalg.norm(q))
       > 1e-3, f"{np.linalg.norm(CU @ q) / (np.linalg.norm(CU) * np.linalg.norm(q)):.3g}", source="> 0, not conserved")
Om = tr.matrix(T, "all", symmetric=True)
ev = np.linalg.eigvalsh(Om)
r.close("Omega~ antisymmetric part / |Omega~|", np.abs(Om - Om.T).max() / np.abs(Om).max(), 0.0, atol=1e-14,
        source="detailed balance")
r.true("Omega~ positive semi-definite: min eigenvalue / max", ev.min() > -1e-12 * ev.max(), f"{ev.min() / ev.max():.2g}",
       source=">= 0 (entropy production)")
del CN, CU, Om
iso_grid = tam.rates(gs)

# classical limit: kappa ~ 1/T
ch3 = {"normal": chN, "umklapp": chU}
for method in ("rta", "full"):
    kT = [PS.thermal_conductivity(gs, ch3, Tc, method)[0, 0] * Tc for Tc in (40.0, 80.0)]
    r.close(f"kappa T at T = 80 / at T = 40 ({method}, three-phonon only)", kT[1] / kT[0], 1.0, rtol=2e-3,
            source="classical limit, kappa ~ 1/T")

# freezing out of umklapp processes: <1/tau_U> ~ exp(-Theta_U / T)
T_low = np.array([0.3, 0.35, 0.4, 0.5, 0.6])
cv = lambda Tc: gs.m * gs.E ** 2 * PS.minus_df0("bose", gs.E, Tc) / Tc
avg = lambda rate, Tc: np.sum(cv(Tc) * rate) / np.sum(cv(Tc))
GU = np.array([avg(tr.rates(Tc, "umklapp"), Tc) for Tc in T_low])
GN = np.array([avg(tr.rates(Tc, "normal"), Tc) for Tc in T_low])
fit = np.polyfit(1 / T_low, np.log(GU / T_low), 1)
theta_U = -fit[0]
r.true("umklapp: Theta_U from <1/tau_U> / T ~ exp(-Theta_U/T), b = w_max / Theta_U", 1.5 < wmax / theta_U < 4,
       f"Theta_U = {theta_U:.3g}, b = {wmax / theta_U:.3g}", source="Ziman: b ~ 2-3")
r.true("normal / umklapp average rate grows as T falls", np.all(np.diff(GN / GU) < 0),
       f"{GN[0] / GU[0]:.3g} at T = 0.3, {GN[-1] / GU[-1]:.3g} at T = 0.6", source="N dominate at low T")

# ------------------------------------------------------------------ 4. kappa(T): RTA, Callaway, full
chs = {"normal": chN, "umklapp": chU, "isotopes": tam, "boundary": bnd}
Ts = np.array([0.3, 0.4, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0])
kap = {m: np.array([PS.thermal_conductivity(gs, chs, Tc, m)[0, 0] for Tc in Ts]) for m in ("rta", "callaway", "full")}
print("     T     RTA        Callaway   full       full/RTA")
for i, Tc in enumerate(Ts):
    print(f"{Tc:6.2f}  {kap['rta'][i]:.4e} {kap['callaway'][i]:.4e} {kap['full'][i]:.4e} "
          f"{kap['full'][i] / kap['rta'][i]:.3f}")
r.true("full >= RTA at every T", np.all(kap["full"] >= kap["rta"] * (1 - 1e-10)),
       f"full/RTA = {kap['full'][0] / kap['rta'][0]:.3g} at T = {Ts[0]}, {kap['full'][-1] / kap['rta'][-1]:.3g} "
       f"at T = {Ts[-1]}", source="N processes resistive in RTA")
# drift limit: normal rates x 10^6 (1/s corrections)
R = {n: c for n, c in chs.items() if n != "normal"}
big = dict(chs, normal=PS.ThreePhononChannel(tr, processes="normal", scale=1e6))
kf, kc = (PS.thermal_conductivity(gs, big, 1.0, m)[0, 0] for m in ("full", "callaway"))
kd_full, kd_cal = PS.drift_conductivity(gs, R, 1.0)[0, 0], PS.drift_conductivity(gs, R, 1.0, False)[0, 0]
r.close("normal x 10^6, T = 1: full", kf, kd_full, rtol=1e-4, source="drift, q.Omega_R.q (exact limit)")
r.close("normal x 10^6, T = 1: Callaway", kc, kd_cal, rtol=1e-4, source="drift, sum q q Gamma_R (Callaway)")
print(f"drift limit at T = 1: Callaway / full = {kd_cal / kd_full:.3f} (resistive processes relax to equilibrium "
      f"in Callaway's model)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(2, 2, figsize=(8.2, 6.4))
ax = axs[0, 0]
ax.loglog(gs.E[gs.band == 0], iso_grid[gs.band == 0], ".", color=COLOR["heat"], ms=2, alpha=0.4,
          label="grid (TA), Gaussian δ")
ax.loglog(w_shell, tau_shell[:, 0], "-", color=INK, lw=1.2, label="TA (exact shell)")
ax.loglog(w_shell, tau_shell[:, 1], "--", color=INK, lw=1.2, label="LA (exact shell)")
ax.loglog(w_shell, PS.tamura_debye_2d(w_shell, G_ISO, 1.0, [CL, CT]), ":", color=MUTED, lw=1.5,
          label=r"$(gA_c/8)\,\omega^3\sum_s c_s^{-2}$")
ax.set_xlabel(r"$\omega$"); ax.set_ylabel(r"$1/\tau_{\rm iso}$"); ax.set_title("(a) Tamura mass disorder", fontsize=9)
ax.legend(fontsize=7, frameon=False)

ax = axs[0, 1]
Tb = np.geomspace(0.003, 20, pick(30, 4))
kb = []
fine = PS.grid_states(dyn, pick(150, 24), sigma=SIGMA)
for Tc in Tb:
    stb = PS.box_states(dyn, K=20 * Tc / CT, n=pick(160, 32)) if Tc < 0.15 else fine         # box inside the zone
    kb.append(PS.thermal_conductivity(stb, {"b": bnd}, Tc, "rta")[0, 0] / L_B)
ax.loglog(Tb, kb, "-", color=COLOR["heat"], lw=1.4, label="Qinetic")
ax.loglog(Tb, PS.casimir_kappa_2d(Tb, 1.0, [CL, CT]), ":", color=MUTED, lw=1.5,
          label=r"$(3\zeta(3)/2\pi)\,T^2\sum_s c_s^{-1}$")
ax.set_ylim(min(kb) / 2, max(kb) * 3)
ax.set_xlabel(r"$k_BT$"); ax.set_ylabel(r"$\kappa_{\rm boundary}/L$"); ax.set_title("(b) Casimir: $T^d$ law", fontsize=9)
ax.legend(fontsize=7, frameon=False)

ax = axs[1, 0]
T_arr = np.geomspace(0.3, 3.0, pick(12, 4))
for proc, c, lab in (("normal", INK, "normal"), ("umklapp", COLOR["heat"], "umklapp")):
    ax.semilogy(1 / T_arr, [avg(tr.rates(Tc, proc), Tc) / Tc for Tc in T_arr], "o-", color=c, ms=3, lw=1, label=lab)
ax.semilogy(1 / T_low, np.exp(np.polyval(fit, 1 / T_low)), ":", color=MUTED, lw=1.5,
            label=rf"$\propto e^{{-\Theta_U/T}}$, $\Theta_U = \omega_{{\max}}/{wmax / theta_U:.1f}$")
ax.set_xlabel(r"$1/k_BT$"); ax.set_ylabel(r"$\langle 1/\tau\rangle_{C} \,/\, T$")
ax.set_title("(c) three-phonon rates: umklapp freeze out", fontsize=9)
ax.legend(fontsize=7, frameon=False)

ax = axs[1, 1]
ax.loglog(Ts, kap["full"], "-", color=COLOR["heat"], lw=1.6, label="full Boltzmann")
ax.loglog(Ts, kap["callaway"], "--", color=COLOR["heat"], lw=1.2, label="Callaway")
ax.loglog(Ts, kap["rta"], ":", color=INK, lw=1.4, label="RTA")
ax.loglog(Ts[Ts >= 3], kap["full"][-1] * Ts[-1] / Ts[Ts >= 3], "-", color=MUTED, lw=0.8, label=r"$\propto 1/T$")
ax.set_xlabel(r"$k_BT$"); ax.set_ylabel(r"$\kappa_{xx}$"); ax.set_title("(d) lattice thermal conductivity", fontsize=9)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_47_phonon", out)
print(f"{time.time() - t0:.0f} s")
r.finish()
