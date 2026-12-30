"""Tutorial 40: magnons of non-collinear orders.  Checks:
  * 120-degree triangular antiferromagnet (input.toml, three-site cell, laboratory frame) against
    omega_k = 3JS sqrt((1 - g_k)(1 + 2 g_k)) (Chernyshev and Zhitomirsky, PRB 79, 144416 (2009)), folded;
  * the same order as a single-q spiral on the one-site cell (rotating frame, Toth and Lake, J. Phys.: Condens.
    Matter 27, 166002 (2015)): optimal Q, omega(k), and the laboratory branches omega(k), omega(k +- Q) = bands of
    the three-site cell;
  * J1-J2 chain helix: cos Q = -J1/4J2 and omega_k = S sqrt((J_k - J_Q)((J_{Q+k} + J_{Q-k})/2 - J_Q));
  * canted antiferromagnet in a tilted field (relaxed from random directions):
    sin th = B/2zJS, omega_+- = zJS sqrt((1 -+ g cos 2th)(1 +- g)) (Zhitomirsky and Chernyshev, PRL 82, 4536
    (1999)), Larmor mode omega(0) = B;
  * skyrmion crystal of A. Roldan-Molina, A. S. Nunez and J. Fernandez-Rossier, New J. Phys. 18, 045015 (2016):
    J = D = 1, K = 0.5, h = 0.36 D^2/J on the triangular lattice, skyrmion number, Chern numbers of the lowest bands
    (their sequence 0, 0, +1, 0, +1, -2, 3, 1), magnon thermal Hall conductivity.
Writes docs/images/tutorial_40_noncollinear_magnons.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.inputs import config as C                        # noqa: E402
from qinetic.models.lattice import Lattice, preset            # noqa: E402
from qinetic.models.spins import noncollinear as NC           # noqa: E402
from qinetic.models.spins import spiral as SP                 # noqa: E402
from qinetic.models.spins import textures as TX               # noqa: E402
from qinetic.engines.kinetic import QKTGrid                   # noqa: E402
from qinetic.engines import responses as R                    # noqa: E402
from qinetic.cli.main import topology                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_40")
cfg = inputs(HERE)
t0 = time.time()
rng = np.random.default_rng(40)
r = Report("Tutorial 40: non-collinear magnons (120-degree state, spirals, canted AFM, skyrmion crystal)")
S3 = np.sqrt(3.0)
z = np.array([0.0, 0.0, 1.0])


def iso_bonds(lat, J, shell=1):
    return [NC.Bond(i, j, (n1, n2), J * np.eye(3)) for (i, j, n1, n2, _) in lat.shell(shell)]


# ------------------------------------------------------------------ 1. 120-degree state, laboratory frame
J, S = cfg["interaction"][0]["J"], cfg["model"]["S"]
m3 = C.model_from_config(cfg)
gam = lambda k: (np.cos(k[..., 0]) + 2 * np.cos(k[..., 0] / 2) * np.cos(S3 * k[..., 1] / 2)) / 3
w120 = lambda k: 3 * J * S * np.sqrt(np.clip((1 - gam(k)) * (1 + 2 * gam(k)), 0, None))
KQ = np.array([4 * np.pi / 3, 0.0])
k = rng.uniform(-4, 4, (400, 2))
fold = np.sort(np.stack([w120(k), w120(k + KQ), w120(k - KQ)], -1), -1)
r.close("120 deg, 3-site cell: max |omega^2 - closed form^2|", np.max(np.abs(SP.bdg_energies(m3, k) ** 2 - fold ** 2)),
        0.0, atol=1e-9, source="Chernyshev-Zhitomirsky 2009")

# ------------------------------------------------------------------ 2. the same order as a spiral (one site)
tri = preset("triangular")
btri = iso_bonds(tri, J)
Qopt, _, Eq = SP.optimal_q(tri, btri, S, z, ngrid=pick(24, 8))
r.close("optimal Q: cos(Q.a1), cos(Q.a2)", float(np.max(np.abs(np.cos([Qopt @ tri.a1, Qopt @ tri.a2]) + 0.5))), 0.0,
        atol=1e-8, source="K point, 120 deg")
r.close("classical energy per spin", Eq, -1.5 * J * S ** 2, rtol=1e-10, source="3JS^2 cos 120")
m1 = SP.build_spiral_model(tri, [[1.0, 0.0, 0.0]], KQ, z, S, btri)
r.close("rotating frame: max |omega^2 - closed form^2|", np.max(np.abs(SP.bdg_energies(m1, k)[:, 0] ** 2
                                                                     - w120(k) ** 2)), 0.0, atol=1e-9,
        source="Toth-Lake 2015")
r.close("lab branches w(k), w(k+-Q) vs 3-site bands", np.max(np.abs(SP.lab_branches(m1, k) ** 2
                                                                    - SP.bdg_energies(m3, k) ** 2)), 0.0, atol=1e-9,
        source="Toth-Lake Eq. (40)")

# ------------------------------------------------------------------ 3. J1-J2 chain helix
J1, J2 = 1.0, 0.6
ch = Lattice([1.0, 0.0], [0.0, 40.0], [[0.0, 0.0]])
bch = [NC.Bond(0, 0, (s * d, 0), Jx * np.eye(3)) for d, Jx in ((1, J1), (2, J2)) for s in (1, -1)]
Qh, dh, _ = SP.optimal_q(ch, bch, S, z, ngrid=pick(24, 8))
r.close("J1-J2 helix: cos Q", np.cos(Qh[0]), -J1 / (4 * J2), rtol=1e-8, source="Yoshimori 1959; cos Q = -J1/4J2")
mh = SP.build_spiral_model(ch, dh, Qh, z, S, bch)
kc = np.column_stack([np.linspace(-np.pi, np.pi, 401), np.zeros(401)])
deltas, Js = [[1, 0], [-1, 0], [2, 0], [-2, 0]], [J1, J1, J2, J2]
wh = SP.bdg_energies(mh, kc)[:, 0]
wh_ref = SP.helix_dispersion(kc, Qh, S, deltas, Js)
r.close("J1-J2 helix: max |omega^2 - closed form^2|", np.max(np.abs(wh ** 2 - wh_ref ** 2)), 0.0, atol=1e-9,
        source="Rastelli et al. 1979")

# ------------------------------------------------------------------ 4. canted antiferromagnet, tilted field
Jc, Sc, Bc = 1.0, 1.0, 2.3
sq = preset("square_neel")
bsq = iso_bonds(sq, Jc)
bdir = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
dc, _ = NC.relax_directions(sq, rng.standard_normal((2, 3)), bsq, Sc, B=Bc * bdir)
mc = NC.build_model(sq, dc, Sc, bsq, B=Bc * bdir)
s_th = Bc / (2 * 4 * Jc * Sc)
r.close("canting sin(theta) along the tilted field", float(dc[0] @ bdir), s_th, rtol=1e-8, source="B / 2zJS")
kq = rng.uniform(-4, 4, (300, 2))
gq = 0.5 * (np.cos(kq[:, 0]) + np.cos(kq[:, 1])); c2 = 1 - 2 * s_th ** 2
wc_ref = np.sort(np.column_stack([4 * Jc * Sc * np.sqrt((1 - gq * c2) * (1 + gq)),
                                  4 * Jc * Sc * np.sqrt((1 + gq * c2) * (1 - gq))]), -1)
r.close("canted AFM: max |omega - closed form|", np.max(np.abs(SP.bdg_energies(mc, kq) - wc_ref)), 0.0, atol=1e-8,
        source="Zhitomirsky-Chernyshev 1999")
r.close("Larmor mode omega(k = 0)", float(SP.bdg_energies(mc, np.zeros((1, 2)))[0, 1]), Bc, rtol=1e-8,
        source="Larmor theorem")

# ------------------------------------------------------------------ 5. skyrmion crystal
L = pick(8, 6)                                     # magnetic cell 8 x 8 (64 spins); see README (quick: 6 x 6)
E_L = {}
for Lx in pick((7, 8, 9), (L,)):
    E_L[Lx] = TX.skyrmion_crystal(Lx)["E_per_spin"]
sk = TX.skyrmion_crystal(L)
r.close("skyrmion number per magnetic cell", abs(sk["Q_sk"]), 1.0, atol=1e-8, source="Berg-Luscher")
r.true("skyrmion crystal below the saturated state", sk["E_per_spin"] < TX.ferromagnet_energy_per_spin(),
       f"{sk['E_per_spin']:.5f} < {TX.ferromagnet_energy_per_spin():.5f}", source="RNF Fig. 1")
msk = TX.skyrmion_model(sk)
gsk = QKTGrid(msk, N=pick(24, 8), shift=0.37)
top = topology(msk, gsk)
nb = gsk.d // 2
chern = top["chern"][:nb][::-1]                     # ascending energy
paper = [0, 0, 1, 0, 1, -2, 3, 1]
r.equal("Chern numbers, bands 1-3", chern[:3], paper[:3], source="RNF 2016")
r.equal("Chern numbers, bands 7-8", chern[6:8], paper[6:8], source="RNF 2016")
r.equal("total Chern number of bands 4-6", sum(chern[3:6]) if None not in chern[3:6] else None, sum(paper[3:6]),
        source="RNF 2016")
Esk = gsk.L[..., :nb][..., ::-1]
gap45 = float(np.min(Esk[..., 4] - Esk[..., 3]))
T_list = pick([0.05, 0.1, 0.2], [0.1])
# R.linear gives the coefficient per magnetic cell; divided by the cell area: the sheet conductance (k_B = hbar = 1)
kxy = [R.linear(gsk, T, "heat")["hall"] / sk["lattice"].cell_area for T in T_list]

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 2, figsize=(9.2, 7.4))


def path(P, n=pick(120, 20)):
    seg = [np.linspace(P[i], P[i + 1], n, endpoint=False) for i in range(len(P) - 1)] + [np.array([P[-1]])]
    kp = np.vstack(seg)
    x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(kp, axis=0), axis=1))]
    return kp, x, [x[i * n] for i in range(len(P))]


G, Kp, Mp = np.zeros(2), np.array([4 * np.pi / 3, 0]), np.array([np.pi, np.pi / S3])
kp, x, ticks = path([G, Mp, Kp, G])
a = ax[0, 0]
lab = SP.lab_branches(m1, kp)
a.plot(x, lab, color=COLOR["spin"], lw=1.2)
a.plot(x, w120(kp), "--", color=MUTED, lw=1.0)
a.set_xticks(ticks, [r"$\Gamma$", "M", "K", r"$\Gamma$"]); a.set_ylabel(r"$\omega/JS$")
a.set_title(r"(a) 120$^\circ$ state: $\omega(k)$, $\omega(k\pm Q)$", fontsize=10)

a = ax[0, 1]
a.plot(kc[:, 0], wh, color=COLOR["spin"], lw=1.4, label="rotating frame")
a.plot(kc[:, 0], wh_ref, "--", color=MUTED, lw=1.0, label="closed form")
for q in (-Qh[0], 0.0, Qh[0]):
    a.axvline(q, color=MUTED, lw=0.5, ls=":")
a.set_xlabel(r"$k a$"); a.set_ylabel(r"$\omega/S$"); a.legend(frameon=False, fontsize=8)
a.set_title(rf"(b) $J_1$-$J_2$ helix, $J_2 = {J2}J_1$", fontsize=10)

a = ax[1, 0]
lat = sk["lattice"]; d = sk["dirs"]
pts = np.vstack([lat.sites + i * lat.a1 + j * lat.a2 for i in (0, 1) for j in (0, 1)])
dd = np.vstack([d] * 4)
sc = a.scatter(pts[:, 0], pts[:, 1], c=dd[:, 2], cmap="coolwarm_r", vmin=-1, vmax=1, s=14)
a.quiver(pts[:, 0], pts[:, 1], dd[:, 0], dd[:, 1], color=INK, scale=22, width=0.004)
a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
fig.colorbar(sc, ax=a, fraction=0.04, label=r"$m_z$")
a.set_title(rf"(c) skyrmion crystal, ${L}\times{L}$ cell, $Q_{{sk}} = {sk['Q_sk']:+.0f}$", fontsize=10)

a = ax[1, 1]
kpm, xm, tm = path([G, Mp / L, Kp / L, G], n=pick(60, 10))
Em = SP.bdg_energies(msk, kpm)
ylab = Em[-1, :10].copy()                           # Chern labels at Gamma, pushed apart where bands nearly touch
for b in range(1, 10):
    ylab[b] = max(ylab[b], ylab[b - 1] + 0.12)
for b in range(10):
    a.plot(xm, Em[:, b], color=COLOR["spin"], lw=1.1)
    a.text(xm[-1] * 1.02, ylab[b], f"{chern[b]:+d}" if chern[b] is not None else "-", fontsize=7, va="center",
           color=INK)
a.set_xticks(tm, [r"$\Gamma$", "M", "K", r"$\Gamma$"]); a.set_ylabel(r"$\omega/J$")
a.set_xlim(0, xm[-1] * 1.12)
a.set_title("(d) skyrmion-crystal magnons, Chern numbers", fontsize=10)
ins = ax[1, 0].inset_axes([0.02, 0.66, 0.3, 0.3])   # thermal Hall of the crystal, in the empty corner of (c)
ins.plot(T_list, np.array(kxy) * 1e3, "o-", color=COLOR["heat"], ms=3)
ins.axhline(0, color=MUTED, lw=0.5)
ins.set_xlabel(r"$k_BT/J$", fontsize=7); ins.set_ylabel(r"$\kappa_{xy}\,(10^{-3})$", fontsize=7)
ins.tick_params(labelsize=6)
fig.tight_layout()
save_figure(fig, "tutorial_40_noncollinear_magnons", out)

print(f"\nclassical energy per spin of the skyrmion crystal vs cell: "
      + ", ".join(f"L={Lx}: {E:.6f}" for Lx, E in E_L.items()) + f"  (saturated {TX.ferromagnet_energy_per_spin():.4f})")
print(f"Chern numbers (L = {L}, bands 1-10): {chern[:10]};  RNF 2016: {paper}")
print(f"smallest direct gap between bands 4 and 5: {gap45:.4f} J")
print("kappa_xy, sheet value (k_B = hbar = 1, J = 1): " + ", ".join(f"T={T}: {v:.4e}" for T, v in zip(T_list, kxy)))
print(f"time {time.time() - t0:.0f} s")
r.finish()
