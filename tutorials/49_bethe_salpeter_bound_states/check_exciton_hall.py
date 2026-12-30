"""Tutorial 49, exciton Hall section: Berry curvature of excitons at finite centre-of-mass momentum Q and the exciton
(valley) Hall effect, with qinetic.engines.bethe_salpeter.FiniteMomentumExcitons (massive Dirac valleys, Coulomb,
alpha = e^2/eps v = 0.5, the excitons of check.py).  Checks:
  * the polar-grid BSE at Q = 0 against the radial solver (1s, 2p-, 2p+; the 2p splitting of Zhou et al.);
  * the conduction-band curvature from a plaquette against Omega_c = -tau v^2 Delta / (4 d^3) (sign convention);
  * Omega_X(Q = 0) equals the band term of Yao and Niu, PRL 101, 106401 (2008), Eq. (1) (the envelope terms vanish
    at Q = 0), with the hole curvature Omega_h = -Omega_v (Zhou, Shan, Yao, Xiao, PRL 115, 166803 (2015));
  * gauge invariance (random phases of every Bloch state at every corner), isotropy, valley-odd sign
    Omega_{-tau}(Q) = -Omega_tau(Q) (time reversal), convergence in the k grid;
  * the band term with a Q-independent envelope carries the flux -2 pi tau (two half-quantized Dirac fluxes);
  * exciton Hall coefficient sigma_tau = int d^2Q/(2pi)^2 f Omega_tau (YN, J = C x (1/hbar) int f Omega): a cold gas
    gives n_X Omega_X(0); the valley Hall coefficient sigma_+ - sigma_- against temperature.
Units: Delta = v = hbar = 1 (lengths hbar v / Delta, curvature (hbar v / Delta)^2).
Writes docs/images/tutorial_49_exciton_hall.png."""
import os
import sys
import time
from math import pi

import numpy as np
from qinetic import parallel

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import bethe_salpeter as BS                # noqa: E402

out = results_folder("tutorial_49")
t0 = time.time()
r = Report("Tutorial 49 (exciton Hall): exciton Berry curvature at finite Q and the exciton valley Hall effect")
say = lambda *a: print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)

AL = 0.5                                                          # e^2 / (eps hbar v)
X = {tau: BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=1 / AL, valley=tau) for tau in (1, -1)}
F = {tau: BS.FiniteMomentumExcitons(X[tau], N=pick(40, 16), n_phi=pick(24, 10)) for tau in (1, -1)}
Xp, Fp = X[1], F[1]

# ------------------------------------------------------------------ 1. Q = 0 against the radial solver
E0, *_ = Fp.solve([0.0, 0.0], 4)                                # 1s, 2p(-1), 2s, 2p(+1) in valley K
NR = pick(240, 60)
s_ = Xp.solve(0, NR)[0]
ref = (s_[0], Xp.solve(-1, NR)[0][0], s_[1], Xp.solve(1, NR)[0][0])
for lab, E, R in zip(("1s", "2p(-1)", "2s", "2p(+1)"), E0, ref):
    r.close(f"Q = 0, valley K: {lab} energy (Delta)", E, R, rtol=2e-5, source="radial BSE (check.py)")

# ------------------------------------------------------------------ 2. band curvature sign
k0, d = np.array([0.3, 0.2]), 1e-3
cs = [k0 + 0.5 * d * np.array(s) for s in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
u = [np.linalg.eigh(Xp.bloch(c[0], c[1]))[1][:, 1] for c in cs]
loop = np.prod([np.vdot(u[a], u[(a + 1) % 4]) for a in range(4)])
r.close("conduction band: plaquette curvature at k = (0.3, 0.2)", -np.angle(loop) / d ** 2,
        Xp.band_berry_curvature(*k0), rtol=1e-5, source="-tau v^2 Delta / 4 d^3")

# ------------------------------------------------------------------ 3. exciton curvature: Q = 0, gauge, symmetry
Om0, _ = Fp.berry_curvature([0.0, 0.0])
r.close("Omega_X(Q = 0), valley K", Om0, Fp.band_term([0.0, 0.0]), rtol=1e-3,
        source="Yao-Niu Eq. (1), band term (envelope terms vanish at Q = 0)")
Qt = 0.2
Om_t, _ = Fp.berry_curvature([Qt, 0.0])
Om_g, _ = Fp.berry_curvature([Qt, 0.0], rng=np.random.default_rng(7))
r.close("gauge invariance: random Bloch phases at every corner, rel. dev.", abs(Om_g / Om_t - 1), 0.0, atol=1e-9,
        source="Wilson loop")
Om_r, _ = Fp.berry_curvature([Qt / np.sqrt(2), Qt / np.sqrt(2)])
r.close("isotropy: Omega_X(Q along 45 deg) / Omega_X(Q along x) - 1", Om_r / Om_t - 1, 0.0, atol=1e-6,
        source="rotation symmetry")
Om_m, _ = F[-1].berry_curvature([Qt, 0.0])
r.close("valley-odd: Omega_X(K') / Omega_X(K)", Om_m / Om_t, -1.0, rtol=1e-8, source="time reversal")
Om_fine, _ = BS.FiniteMomentumExcitons(Xp, N=pick(60, 20), n_phi=pick(32, 12)).berry_curvature([Qt, 0.0])
r.close("convergence: Omega_X(0.2), k grid 40 x 24 vs 60 x 32", Om_t, Om_fine, rtol=1e-3, source="finer grid")

# ------------------------------------------------------------------ 4. flux of the band term (rigid envelope)
_, b0, _, _ = Fp.solve([0.0, 0.0], 1)
w0 = np.abs(b0[:, 0]) ** 2
w0 /= w0.sum()
tq, wq = np.polynomial.legendre.leggauss(pick(400, 100))
tq, wq = 0.5 * (tq + 1), 0.5 * wq
Qn = np.tan(0.5 * pi * tq)
wQ = wq * 0.5 * pi / np.cos(0.5 * pi * tq) ** 2
band0 = np.array([np.sum(w0 * (Fp.alpha ** 2 * Xp.band_berry_curvature(Fp.kx + Fp.alpha * Q, Fp.ky)
                               + Fp.beta ** 2 * Xp.band_berry_curvature(Fp.kx - Fp.beta * Q, Fp.ky))) for Q in Qn])
flux = 2 * pi * np.sum(wQ * Qn * band0)
r.close("band term with the Q = 0 envelope: flux / 2 pi", flux / (2 * pi), -1.0, rtol=2e-3,
        source="two half-quantized Dirac fluxes, -tau")

# ------------------------------------------------------------------ 5. Omega_X(Q), E(Q) and the Hall coefficient
Qs = np.r_[np.linspace(0.0, 0.2, pick(11, 6)), np.linspace(0.25, 1.2, pick(20, 5))]
OmQ, EQ = map(np.asarray, Fp.berry_curvatures(np.c_[Qs, np.zeros_like(Qs)]))
BtQ = np.array(parallel.pmap(lambda Q: Fp.band_term([Q, 0.0]), list(Qs)))
say("Omega_X(Q):", np.round(OmQ, 4))
say("band term :", np.round(BtQ, 4))
M_X = 1.0 / np.polyfit(Qs[:6] ** 2, EQ[:6] - EQ[0], 1)[0] / 2
say(f"exciton mass from E(Q): {M_X:.4f} (free pair m_e + m_h = {2 * Xp.Delta / (2 * Xp.v ** 2):.4f})")


def density(T, zeta):
    mu = EQ[0] + T * np.log(zeta)
    y = Qs / np.expm1((EQ - mu) / T)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(Qs))) / (2 * pi)


T_cold, ZETA = 0.002, 0.1
s_cold = BS.exciton_hall_coefficient(Qs, OmQ, EQ, T_cold, density_zeta=ZETA)
r.close(f"cold gas (T = {T_cold} Delta): sigma_K / (n_X Omega_X(0))", s_cold / (density(T_cold, ZETA) * OmQ[0]), 1.0,
        rtol=1e-2, source="Yao-Niu: J = C x (1/hbar) int f Omega, Omega ~ Omega(0)")
Ts = np.geomspace(0.002, 0.05, pick(12, 4))
sig_full = np.array([BS.exciton_hall_coefficient(Qs, OmQ, EQ, T, density_zeta=ZETA) for T in Ts])
sig_band = np.array([BS.exciton_hall_coefficient(Qs, BtQ, EQ, T, density_zeta=ZETA) for T in Ts])
nX = np.array([density(T, ZETA) for T in Ts])
r.true("valley Hall coefficient per exciton, sigma_K / n_X, decreases in magnitude with T (curvature at Q = 0)",
       np.all(np.diff(np.abs(sig_full / nX)) < 0), f"{sig_full[0] / nX[0]:.3f} -> {sig_full[-1] / nX[-1]:.3f}",
       source="Omega_X(Q) peaked at Q = 0")
say("T", np.round(Ts, 4))
say("sigma_K / n_X (full)", np.round(sig_full / nX, 4))
say("sigma_K / n_X (YN band term)", np.round(sig_band / nX, 4))

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
ax[0].plot(Qs, OmQ, "-", color=COLOR["light"], label="K, exact (Wilson loop)")
ax[0].plot(Qs, BtQ, "--", color=MUTED, label="K, Yao-Niu band term")
ax[0].plot(Qs, -OmQ, "-", color=COLOR["spin"], label="K', exact")
ax[0].axhline(0, color=MUTED, lw=0.5)
ax[0].set(xlabel=r"$Q\ (\Delta/\hbar v)$", ylabel=r"$\Omega_X(Q)\ ((\hbar v/\Delta)^2)$",
          title="(a) exciton Berry curvature, 1s")
ax[0].legend(fontsize=7)
ax[1].plot(Qs, EQ - EQ[0], "-", color=COLOR["light"], label="BSE, 1s")
ax[1].plot(Qs, Qs ** 2 / (2 * 2 * Xp.Delta / (2 * Xp.v ** 2)), ":", color=MUTED, label=r"$Q^2/2(m_e+m_h)$")
ax[1].set(xlabel=r"$Q\ (\Delta/\hbar v)$", ylabel=r"$E(Q) - E(0)\ (\Delta)$", title="(b) exciton dispersion")
ax[1].legend(fontsize=7)
ax[2].semilogx(Ts, 2 * sig_full / nX, "-", color=COLOR["light"], label="exact")
ax[2].semilogx(Ts, 2 * sig_band / nX, "--", color=MUTED, label="Yao-Niu band term")
ax[2].set(xlabel=r"$k_BT\ (\Delta)$", ylabel=r"$(\sigma_K - \sigma_{K'}) / n_X$",
          title=r"(c) exciton valley Hall, $\zeta$ = 0.1")
ax[2].legend(fontsize=7)
from matplotlib.ticker import NullFormatter  # noqa: E402
ax[2].xaxis.set_minor_formatter(NullFormatter())
fig.tight_layout()
save_figure(fig, "tutorial_49_exciton_hall", out)
say("figure written")
r.finish()
