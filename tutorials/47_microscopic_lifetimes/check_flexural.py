"""Tutorial 47, flexural section: out-of-plane (ZA) phonons in the three-phonon scattering of a flat square crystal
(engines.phonon_scattering: flexural_blocks, membrane_bonds).  Checks:
  * the bending force constants give the quadratic flexural branch, m omega_ZA^2 = kappa (4 - 2 cos kx - 2 cos ky)^2,
    omega_ZA -> sqrt(kappa/m) k^2 (membrane; Lindsay, Broido and Mingo, PRB 82, 115427 (2010), LBM);
  * reflection symmetry z -> -z: every three-phonon vertex with an odd number of flexural phonons vanishes (LBM's
    selection rule), the membrane term (k_L/2r) s dz^2 gives the allowed ZA + ZA <-> in-plane processes;
  * without the membrane term the ZA phonons are never scattered by three-phonon processes; with it they are, and the
    collision operator stays symmetric and positive semidefinite;
  * kappa (RTA and full BTE, boundary scattering L = 200 a): the ZA share of kappa, large because the selection rule
    leaves the ZA phonons long-lived and the quadratic branch gives them a large density of states (LBM: ZA phonons
    carry most of the heat in graphene).
Units: hbar = k_B = 1, lattice constant 1, mass 1.  Writes docs/images/tutorial_47_flexural.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import phonon_scattering as PS            # noqa: E402
from qinetic.engines.lifetimes import minus_df0               # noqa: E402
from qinetic.models.lattice import preset                      # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

out = results_folder("tutorial_47")
t0 = time.time()
r = Report("Tutorial 47 (flexural phonons): ZA branch, reflection selection rule, ZA share of kappa")
say = lambda *a: print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)

K1, K2, KAPPA, LAM = 2.0, 1.0, 0.1, 6.0         # in-plane springs (shells 1, 2), bending stiffness, cubic stretching
N_GRID, SIGMA, L_B = pick(35, 9), 0.08, 200.0               # the 1/sinh weights need SIGMA < T/3: T >= 0.25 below
lat = preset("square")
blocks = [(i, j, a, b, spring_block(d, kL=K1)) for (i, j, a, b, d) in lat.shell(1)] + \
         [(i, j, a, b, spring_block(d, kL=K2)) for (i, j, a, b, d) in lat.shell(2)] + PS.flexural_blocks(lat, KAPPA)
dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xyz"))
bonds = PS.cubic_bonds(lat, {1: LAM})
flex = PS.membrane_bonds(lat, {1: K1, 2: K2})                 # k_L / 2r of the same central springs

# ------------------------------------------------------------------ 1. ZA branch
k = np.random.default_rng(0).uniform(-np.pi, np.pi, (200, 2))
om, e, _ = dyn.modes(k)
zw = np.abs(e[:, 2, :]) ** 2
za = np.argmax(zw, axis=1)
w_za = om[np.arange(len(k)), za]
r.close("ZA: max |m w^2 / kappa (4 - 2 cos kx - 2 cos ky)^2 - 1| (200 random k)",
        float(np.max(np.abs(w_za ** 2 / (KAPPA * (4 - 2 * np.cos(k[:, 0]) - 2 * np.cos(k[:, 1])) ** 2) - 1))), 0.0,
        atol=1e-9, source="bending force constants (lattice Laplacian squared)")
# k = 0.01 along (1, 0.6): omega^2 ~ kappa k^4 ~ 1e-9 well above the round-off of D (~1e-15); lattice
# correction ~ k^2/12
q = 1e-2
wq = float(np.min(dyn.modes(np.array([[q, 0.6 * q]]))[0]))
r.close("ZA: omega / k^2 at k = 0.0117 (sqrt(kappa / m))", wq / (1.36 * q * q), np.sqrt(KAPPA), rtol=1e-4,
        source="membrane, omega = sqrt(kappa/m) k^2")

# ------------------------------------------------------------------ 2. selection rule
k1, k2 = np.array([0.7, 0.3]), np.array([-0.4, 0.9])
k3 = -(k1 + k2)


def pol(kk):
    o, ee, _ = dyn.modes(np.atleast_2d(kk))
    z = int(np.argmax(np.abs(ee[0, 2, :]) ** 2))
    return z, [s for s in range(3) if s != z]


(z1, p1), (z2, p2), (z3, p3) = pol(k1), pol(k2), pol(k3)
V = lambda s: abs(PS.cubic_vertex(dyn, bonds, (k1, k2, k3), s, flexural=flex))
ref = V((p1[0], p2[0], p3[0]))
odd = max(V((z1, p2[0], p3[1])), V((p1[1], z2, p3[0])), V((p1[0], p2[1], z3)), V((z1, z2, z3)))
r.close("|vertex| with one or three ZA phonons / |in-plane vertex|", odd / ref, 0.0, atol=1e-12,
        source="LBM 2010: reflection symmetry")
r.true("ZA + ZA + in-plane: allowed (membrane term)", V((z1, z2, p3[0])) > 1e-3 * ref,
       f"{V((z1, z2, p3[0])) / ref:.3f} of the in-plane vertex")

# ------------------------------------------------------------------ 3. rates and kappa
st = PS.grid_states(dyn, N_GRID, sigma=SIGMA)
is_za = np.abs(st.u[:, 2]) ** 2 > 0.5
tr0 = PS.ThreePhononTriples(st, dyn, bonds)
tr1 = PS.ThreePhononTriples(st, dyn, bonds, flexural=flex)
say(f"{st.P} states, {len(tr0.A)} triples without, {len(tr1.A)} with the membrane term")
T_R = 1.0
r.close("without the membrane term: max three-phonon rate of ZA phonons", float(np.max(tr0.rates(T_R)[is_za])), 0.0,
        atol=0.0, source="stretching alone: no ZA processes")
rz = tr1.rates(T_R)[is_za]
r.true("with it: ZA phonons scattered (fraction of ZA states with a finite rate)", np.mean(rz > 0) > 0.9,
       f"{np.mean(rz > 0):.3f}")
Om = tr1.matrix(T_R, symmetric=True)
sc = np.abs(Om).max()
r.true("membrane operator symmetric and positive semidefinite", np.abs(Om - Om.T).max() < 1e-10 * sc
       and np.linalg.eigvalsh(0.5 * (Om + Om.T)).min() > -1e-10 * sc, "detailed balance")

Ts = np.array([0.25, 0.35, 0.5, 0.7, 1.0, 1.4])
bnd = PS.BoundaryScattering(L_B)
share, kfull, krta = [], [], []
for T in Ts:
    chs = {"three-phonon": PS.ThreePhononChannel(tr1, T), "boundary": bnd}
    rate = sum(c.rates(st) for c in chs.values())
    c_l = st.m * minus_df0("bose", st.E, T) * st.E ** 2 * st.v[:, 0] ** 2 / (T * rate)
    share.append(float(c_l[is_za].sum() / c_l.sum()))
    krta.append(float(c_l.sum()))
    kfull.append(PS.thermal_conductivity(st, chs, T, "full")[0, 0])
share, kfull, krta = map(np.array, (share, kfull, krta))
r.close("kappa: Boltzmann sum vs thermal_conductivity (RTA), T = 0.5", krta[2],
        PS.thermal_conductivity(st, {"three-phonon": PS.ThreePhononChannel(tr1, 0.5), "boundary": bnd}, 0.5,
                                "rta")[0, 0], rtol=1e-8, source="same sum")
r.true("ZA share of kappa (RTA) largest at the lowest temperature and above one half there",
       share[0] > 0.5 and share[0] == share.max(),
       ", ".join(f"T = {T:g}: {s:.2f}" for T, s in zip(Ts, share)), source="LBM 2010 (graphene: ZA dominant)")
say("ZA share (RTA)", np.round(share, 3))
say("kappa full / RTA", np.round(kfull / krta, 3))

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
path = np.r_[np.c_[np.linspace(0, np.pi, 60), np.zeros(60)], np.c_[np.full(60, np.pi), np.linspace(0, np.pi, 60)],
             np.c_[np.linspace(np.pi, 0, 85), np.linspace(np.pi, 0, 85)]]
op, ep, _ = dyn.modes(path)
for s in range(3):
    zs = np.abs(ep[:, 2, s]) ** 2 > 0.5
    ax[0].plot(np.where(zs, np.arange(len(path)), np.nan), np.where(zs, op[:, s], np.nan), ".", ms=2,
               color=COLOR["heat"])
    ax[0].plot(np.where(~zs, np.arange(len(path)), np.nan), np.where(~zs, op[:, s], np.nan), ".", ms=2,
               color=MUTED)
ax[0].plot([], [], ".", color=COLOR["heat"], label="ZA (flexural)"); ax[0].plot([], [], ".", color=MUTED, label="LA, TA")
ax[0].set_xticks([0, 59, 119, len(path) - 1], ["Γ", "X", "M", "Γ"])
ax[0].set(ylabel="ω", title="(a) phonons with bending stiffness"); ax[0].legend(fontsize=7)
rates = tr1.rates(T_R)
ax[1].loglog(st.E[~is_za], rates[~is_za], ".", ms=3, color=MUTED, label="in-plane")
ax[1].loglog(st.E[is_za], np.maximum(rates[is_za], 1e-12), ".", ms=3, color=COLOR["heat"], label="ZA (membrane term)")
ax[1].set(xlabel="ω", ylabel="1/τ (three-phonon)", title=f"(b) lifetimes, T = {T_R:g}"); ax[1].legend(fontsize=7)
ax[2].semilogx(Ts, share, "o-", color=COLOR["heat"], label="ZA share of κ (RTA)")
ax[2].set_ylim(0, 1)
ax[2].set(xlabel="T", title="(c) heat carried by ZA phonons"); ax[2].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_47_flexural", out)
say("figure written")
r.finish()
