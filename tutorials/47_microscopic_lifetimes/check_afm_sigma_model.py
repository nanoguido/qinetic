"""Tutorial 47, four-magnon section (absolute prefactor): low-temperature Born rate of the gapless Heisenberg
antiferromagnet on the square (2D) and simple cubic (3D) lattices against the long-wavelength theory.

Closed form (derived here; written out so that it is independent of magnon_interactions).  At low T only magnons
with c k ~ T matter; they are the Goldstone modes of the O(3) nonlinear sigma model
    L = (chi_perp/2) (d_t n)^2 - (rho_s/2) (grad n)^2,   rho_s = J S^2 a^{2-d},  chi_perp = 1/(2 z J),  c^2 = rho_s/chi_perp
(classical values: the order of the Born rate, 1/S).  With x0 = c t it is relativistic with F^2 = rho_s/c, and the
tree amplitude of the circular magnons alpha = (pi_1 + i pi_2)/sqrt2, beta = conj is Weinberg's pi-pi amplitude
(S. Weinberg, PRL 17, 616 (1966)): A(alpha alpha -> alpha alpha) = -s/F^2, A(alpha beta -> alpha beta) = -u/F^2
(s = (p1 + p2)^2, u = (p1 - p4)^2, massless four-vectors).  The relaxation rate of the occupation of mode 1 (the rate
of magnon_interactions, with its 1/2 for identical final magnons) is the Lorentz-invariant golden rule
    1/tau_1 = c (1 - e^{-E1/T}) / (2 E1) int d^dp2 / ((2pi)^d 2E2) n2 int dPhi_2 [ (1/2) |A_aa|^2 + |A_ab|^2 ]
              x (1 + n3)(1 + n4),
    dPhi_2 = d theta* / (8 pi sqrt(s))  (d = 2),   d Omega* / (32 pi^2)  (d = 3)       (centre-of-mass angles),
energies in units of c (E = |p|), the final momenta from the boost of the centre-of-mass ones (E3 = (E + P cos
theta*)/2).  Scaling out T and F:
    1/tau_k = T^{2d-1} / (c^{2d-4} rho_s^2) f_d(c k / T)       (d = 2: T^3/rho_s^2; d = 3: T^5/(c^2 rho_s^2)),
f_d the dimensionless integral above at T = c = F = 1 (sigma_model_f, three- and four-dimensional quadrature).

Checks: (i) the Born rates of AntiferromagnetQuartic (Holstein-Primakoff vertex, S = 1/2) on the square and simple
cubic lattices over the units above equal f_2(ck/T) and f_3(ck/T) at T = 0.05 J, with the on-shell quadrature of
engines.afm_born_shell (the energy shell of k3 integrated exactly in generalized polar coordinates, the vertex
evaluated on the shell; k2 on polar / spherical grids refined towards collinear kinematics).  The linear triangle
(tetrahedron) method of relaxation_rate interpolates |M|^2 between off-shell grid corners and converges slowly and
irregularly near collinear kinematics (s -> 0), where the shell is thinner than the k3 cells (2D: 0.98 ... 2.15 of
f_2 at n_kp = 200; 3D: 0.75, 0.89 of f_3 at n_kp = 28, 40).  At T = 0.1 and 0.15 J the lattice corrections
(order (T/J)^2) are visible at the percent level.  (ii) The small-x laws of the closed form: f_3(x) = x^2 [a ln(1/x)
+ b], i.e. 1/tau_k ~ k^2 T^3 [a ln(T/ck) + b]/rho_s^2, and (iii) their absolute value against regime B of Harris,
Kumar, Halperin and Hohenberg, PRB 3, 961 (1971) [HKHH] (lowest Born approximation, Dyson-Maleev, bcc lattice,
tau^3 << eps_k << tau), their Eq. (3.50): Gamma_k = (8 omega_E / 3 S^2)(2 pi)^-3 eps_k^2 tau^3 [b ln(tau/k) + b'],
b = 4 zeta(2), b' = (16/3) zeta(2) - 5 zeta(3) (3.49).  Their units: H = 2J sum S_i.S_j, hbar omega_E = 2JzS,
eps_k = E_k / hbar omega_E ~ k/2 (k in inverse sublattice spacings), tau = kT / JzS = 2kT / hbar omega_E, and Gamma_k
= Sigma''/hbar (Eq. 2.38, golden rule with pi), the decay rate of the amplitude: our occupation rate is 2 Gamma_k.
With c = omega_E/2, rho_s = omega_E S/4 (bcc, lattice spacing 1) and tau/k = T/ck = 1/x this is
    f_3(x) -> x^2 [ln(1/x)/(18 pi) + 2 b'/(3 (2 pi)^3)] = x^2 [0.017684 ln(1/x) + 0.0074251],
lattice independent (it is the sigma-model limit), which the closed form here must reach as x -> 0.  HKHH's regime A
(eps_k << tau^3, abstract formula 2 omega_E S^-2 eps_k^2 tau^3 (2 pi)^-3 (a|ln tau| + a'), a = 16 pi^2/9, a' = 16.1,
Eq. 3.31) has the collinear logarithm cut off by the lattice curvature of the bcc dispersion instead of by k:
f_3 -> x^2 [ln(1/tau)/(9 pi) + a'/(2 (2 pi)^3)] (our units, x << tau^2); it depends on the lattice and is not
checked here.  The 2D prefactor of Tyc and Halperin, PRB 42, 2096 (1990), was not accessible: the 2D reference is the
closed form.
Writes docs/images/tutorial_47_afm_sigma_model.png.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import afm_born_shell as AB               # noqa: E402
from qinetic.engines import magnon_interactions as MI          # noqa: E402

out = results_folder("tutorial_47")
WORKERS = int(os.environ.get("QKT_WORKERS") or os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
t0 = time.time()
r = Report("Tutorial 47 (four-magnon): low-temperature Born rate of the Heisenberg AFM vs the sigma model")


def stamp(msg):
    print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)


# ====================================================================== closed form f_d(x)
def bose(E):
    return 1.0 / np.expm1(np.clip(E, 1e-300, 700.0))


def _gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def sigma_model_f(x, d, n_e=pick(120, 30), n_a=pick(96, 24), n_s=pick(1024, 128), n_phi=pick(48, 12), e_max=45.0):
    """f_d(x) (module text) at T = c = F = 1: E1 = x along the first axis; E2 by Gauss-Legendre on [0, e_max] in
    two pieces, the angle of p2 (d = 2: uniform, periodic; d = 3: Gauss-Legendre in cos, azimuth 2 pi), the
    centre-of-mass angle(s) of the final pair (d = 2: uniform theta*, periodic, n_s points; d = 3: Gauss-Legendre
    in cos theta* and uniform phi*)."""
    e1, w1 = _gl(n_e // 2, 0.0, 4.0)
    e2, w2 = _gl(n_e // 2, 4.0, e_max)
    E2, wE = np.r_[e1, e2], np.r_[w1, w2]
    p1 = np.zeros(d); p1[0] = x
    tot = 0.0
    if d == 2:
        th = 2 * np.pi * (np.arange(n_a) + 0.5) / n_a
        wth = np.full(n_a, 2 * np.pi / n_a)
        ts = 2 * np.pi * (np.arange(n_s) + 0.5) / n_s
        cs, sn = np.cos(ts), np.sin(ts)
        for E, we in zip(E2, wE):
            p2 = E * np.stack([np.cos(th), np.sin(th)], -1)                           # (n_a, 2)
            P = p1 + p2; Pn = np.linalg.norm(P, axis=-1); Et = x + E
            s = Et ** 2 - Pn ** 2
            ok = s > 1e-14 * Et ** 2
            e = P / Pn[:, None]; ep = np.stack([-e[:, 1], e[:, 0]], -1)
            rs = np.sqrt(np.maximum(s, 0.0))
            par = 0.5 * (Pn[:, None] + Et * cs[None]); perp = 0.5 * rs[:, None] * sn[None]
            k3 = par[..., None] * e[:, None] + perp[..., None] * ep[:, None]          # (n_a, n_s, 2)
            E3 = 0.5 * (Et + Pn[:, None] * cs[None]); E4 = Et - E3
            k4 = P[:, None] - k3
            u = (x - E4) ** 2 - np.sum((p1 - k4) ** 2, -1)
            amp = 0.5 * s[:, None] ** 2 + u ** 2
            inner = np.sum(amp * (1 + bose(E3)) * (1 + bose(E4)), -1) * (2 * np.pi / n_s) / (8 * np.pi)
            inner = np.where(ok, inner / np.where(ok, rs, 1.0), 0.0)
            tot += we * bose(E) * np.sum(wth * inner) * E / ((2 * np.pi) ** 2 * 2 * E)
    else:
        ct, wct = _gl(n_a, -1.0, 1.0)
        cst, wcs = _gl(n_s // 16, -1.0, 1.0)
        ph = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
        sst = np.sqrt(1 - cst ** 2)
        for E, we in zip(E2, wE):
            p2 = E * np.stack([ct, np.sqrt(1 - ct ** 2), np.zeros_like(ct)], -1)       # (n_a, 3), azimuth by symmetry
            P = p1 + p2; Pn = np.linalg.norm(P, axis=-1); Et = x + E
            s = Et ** 2 - Pn ** 2
            ok = s > 1e-14 * Et ** 2
            e = P / Pn[:, None]
            e1v = np.stack([-e[:, 1], e[:, 0], np.zeros_like(Pn)], -1); e1v /= np.linalg.norm(e1v, axis=-1)[:, None]
            e2v = np.cross(e, e1v)
            rs = np.sqrt(np.maximum(s, 0.0))
            par = 0.5 * (Pn[:, None] + Et * cst[None])                                  # (n_a, n_c)
            perp = 0.5 * rs[:, None] * sst[None]
            dirp = np.cos(ph)[None, None, :, None] * e1v[:, None, None] + np.sin(ph)[None, None, :, None] * e2v[:, None, None]
            k3 = par[:, :, None, None] * e[:, None, None] + perp[:, :, None, None] * dirp   # (n_a, n_c, n_phi, 3)
            E3 = 0.5 * (Et + Pn[:, None] * cst[None])[:, :, None]; E4 = Et - E3
            k4 = P[:, None, None] - k3
            u = (x - E4) ** 2 - np.sum((p1 - k4) ** 2, -1)
            amp = 0.5 * s[:, None, None] ** 2 + u ** 2
            inner = np.einsum("acp,c->a", amp * (1 + bose(E3)) * (1 + bose(E4)), wcs) * (2 * np.pi / n_phi)
            inner = np.where(ok, inner, 0.0) / (32 * np.pi ** 2)
            tot += we * bose(E) * np.sum(wct * inner) * 2 * np.pi * E ** 2 / ((2 * np.pi) ** 3 * 2 * E)
    return float(-np.expm1(-x) / (2 * x) * tot)


X_LAW = np.array([0.1, 0.2, 0.4, 0.8])                            # c k / T
f2 = np.array([sigma_model_f(x, 2) for x in X_LAW])
f2f = np.array([sigma_model_f(x, 2, n_e=pick(180, 45), n_a=pick(144, 36), n_s=pick(2048, 256)) for x in X_LAW[[0, 2]]])
f3 = np.array([sigma_model_f(x, 3) for x in X_LAW])
f3f = np.array([sigma_model_f(x, 3, n_e=pick(160, 40), n_a=pick(128, 32), n_s=pick(2048, 256), n_phi=pick(64, 16)) for x in X_LAW[[0, 2]]])
print("f_2:", f2, " finer:", f2f)
print("f_3:", f3, " finer:", f3f)
r.close("closed form f_2: finer quadrature / default (x = 0.1, 0.4), max dev", float(np.max(np.abs(f2f / f2[[0, 2]] - 1))),
        0.0, atol=2e-3, source="quadrature convergence")
r.close("closed form f_3: finer quadrature / default (x = 0.1, 0.4), max dev", float(np.max(np.abs(f3f / f3[[0, 2]] - 1))),
        0.0, atol=2e-3, source="quadrature convergence")
stamp("closed forms")

# small-x laws of the closed form
XS = np.geomspace(0.01, 0.16, 5)
f2s = np.array([sigma_model_f(x, 2) for x in XS])
f3s = np.array([sigma_model_f(x, 3) for x in XS])
slope2 = np.polyfit(np.log(XS), np.log(f2s), 1)[0]
a3, b3 = np.polyfit(np.log(1 / XS), f3s / XS ** 2, 1)
res3 = float(np.max(np.abs(np.polyval([a3, b3], np.log(1 / XS)) - f3s / XS ** 2) / (f3s / XS ** 2)))
print(f"small x: f_2 ~ x^{slope2:.3f}; f_3/x^2 = {a3:.5f} ln(1/x) + {b3:.5f} (max rel. residual {res3:.1e})")
r.close("closed form: f_3(x)/x^2 linear in ln(1/x) for x = 0.01 ... 0.16 (max rel. residual)", res3, 0.0, atol=1e-2,
        source="HKHH structure eps_k^2 tau^3 (a ln + a'), Born regime")
r.true("closed form: f_3 logarithm coefficient a > 0", a3 > 0, f"a = {a3:.4g}, b = {b3:.4g}", source="HKHH")
# HKHH regime B, Eqs. (3.49)-(3.50), in our units (module text): f_3 -> x^2 [ln(1/x)/(18 pi) + 2 b'/(3 (2 pi)^3)]
ZETA2, ZETA3 = np.pi ** 2 / 6, 1.2020569031595942
A_HKHH, B_HKHH = 1 / (18 * np.pi), 2 * (16 / 3 * ZETA2 - 5 * ZETA3) / (3 * (2 * np.pi) ** 3)
X_HK = np.array([0.003, 0.01])
HK_TOL = 3e-3        # the leading-order HKHH law; the closed form approaches it with O(x) corrections (1.0002, 1.0005, 1.0010, 1.0024 at x = 0.002, 0.005, 0.01, 0.02)
f3hk = np.array([sigma_model_f(x, 3, n_e=pick(200, 50), n_a=pick(160, 40), n_s=pick(4096, 512), n_phi=pick(64, 16)) for x in X_HK])
hk = X_HK ** 2 * (A_HKHH * np.log(1 / X_HK) + B_HKHH)
print(f"HKHH regime B: f_3/x^2 -> {A_HKHH:.6f} ln(1/x) + {B_HKHH:.6f};  closed form / HKHH at x = {X_HK}: {f3hk / hk}")
for x, a_, b_ in zip(X_HK, f3hk, hk):
    r.close(f"closed form f_3 / HKHH regime B (3.50) x 2 at ck/T = {x}", float(a_ / b_), 1.0, rtol=HK_TOL,
            source="Harris, Kumar, Halperin, Hohenberg, PRB 3, 961 (1971), Eqs. (3.49)-(3.50)")
stamp("small-x laws")

# ====================================================================== lattice Born rates (on-shell quadrature)
S = 0.5
RHO = S ** 2                                                        # J S^2 (J = 1, a = 1)
SQ = MI.AntiferromagnetQuartic.square(S=S)
CU = MI.AntiferromagnetQuartic.cubic(S=S)
D2 = np.array([np.cos(0.3), np.sin(0.3)])
D3 = np.array([0.6, 0.7, 0.3]) / np.linalg.norm([0.6, 0.7, 0.3])
T_LOW = 0.05


def lattice_f(model, x, T, fine=False):
    """Born 2-2 rate of mode (alpha, k), c k / T = x, over the unit of f_d (afm_born_shell.sigma_model_scale).
    Quick mode: one node per panel (the on-shell root finding costs ~0.2 s per k2 node)."""
    unit, c = AB.sigma_model_scale(model, T)
    if model.dim == 2:
        k = x * T / c * D2
        g = AB.polar_q_grid(k, T, c, n_r=pick(18, 1) if fine else pick(12, 1), n_chi=pick(12, 1) if fine else pick(8, 1))
        sr = AB.ShellRate(model, n_theta=pick(128, 16) if fine else pick(64, 12))
    else:
        k = x * T / c * D3
        g = AB.spherical_q_grid(k, T, c, n_r=pick(8, 1) if fine else pick(6, 1), n_chi=pick(6, 1) if fine else pick(5, 1),
                                n_psi=pick(4, 1))
        sr = AB.ShellRate(model, n_theta=pick(24, 8) if fine else pick(16, 6), n_psi=pick(12, 4) if fine else pick(8, 4))
    return sr.rate(k, 0, T, g, workers=WORKERS) / unit


# lattice rates at these c k / T (quick mode: x = 0.4 only) and, at x = 0.4, these higher temperatures
X_LAT = pick(X_LAW, X_LAW[2:3])
I04 = int(np.flatnonzero(X_LAT == 0.4)[0])
F_LAT = [int(np.flatnonzero(X_LAW == x)[0]) for x in X_LAT]                # their places in X_LAW (f2, f3)
T_HI = pick((0.1, 0.15), (0.1,))
g2 = np.array([lattice_f(SQ, x, T_LOW) for x in X_LAT])
g2T = np.array([lattice_f(SQ, 0.4, T) for T in T_HI])
conv2 = lattice_f(SQ, 0.4, T_LOW, fine=True) / g2[I04]
stamp("2D lattice rates")
print("2D, T = 0.05: Gamma rho^2/T^3 / f_2 =", g2 / f2[F_LAT], f"; x = 0.4, T = {T_HI}:", g2T / f2[2],
      "; fine/default", conv2)
r.close("2D Born rate: finer on-shell quadrature / default (x = 0.4, T = 0.05)", conv2, 1.0, rtol=2e-3,
        source="quadrature convergence")
for x, a, b in zip(X_LAT, g2, f2[F_LAT]):
    r.close(f"square AFM S = 1/2, T = 0.05 J: Gamma rho_s^2/T^3 at ck/T = {x:g}", a, b, rtol=0.02,
            source="sigma model f_2 (closed form here)")
for T, a in zip(T_HI, g2T):
    r.close(f"square AFM, T = {T:g} J: Gamma rho_s^2/T^3 / f_2 at ck/T = 0.4 (lattice corrections ~ (T/J)^2)",
            a / f2[2], 1.0, rtol=0.03, source="sigma model")
g3 = np.array([lattice_f(CU, x, T_LOW) for x in X_LAT])
conv3 = lattice_f(CU, 0.4, T_LOW, fine=True) / g3[I04]
stamp("3D lattice rates")
print("3D, T = 0.05: Gamma c^2 rho^2/T^5 / f_3 =", g3 / f3[F_LAT], "; fine/default", conv3)
r.close("3D Born rate: finer on-shell quadrature / default (x = 0.4, T = 0.05)", conv3, 1.0, rtol=5e-3,
        source="quadrature convergence")
for x, a, b in zip(X_LAT, g3, f3[F_LAT]):
    r.close(f"simple cubic AFM S = 1/2, T = 0.05 J: Gamma c^2 rho_s^2/T^5 at ck/T = {x:g}", a, b, rtol=0.02,
            source="sigma model f_3 (closed form here)")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
xc = np.geomspace(0.05, 1.0, pick(14, 3))
f2c = [sigma_model_f(x, 2) for x in xc]
f3c = [sigma_model_f(x, 3) for x in xc]
a = ax[0]
a.loglog(xc, f2c, color=MUTED, lw=1.2, label="σ model f₂ (closed form)")
a.loglog(X_LAT, g2, "o", color=COLOR["heat"], ms=5, label="square lattice, T = 0.05J")
a.loglog([0.4] * len(g2T), g2T, "s", color=COLOR["heat"], ms=4, mfc="none", label="T = 0.1, 0.15J")
a.set_xlabel("ck/T"); a.set_ylabel("Γ ρ_s² / T³"); a.set_title("(a) 2D Néel AFM, Born rate")
a.legend(fontsize=7, frameon=False)
a = ax[1]
a.loglog(xc, f3c, color=MUTED, lw=1.2, label="σ model f₃ (closed form)")
a.loglog(xc, xc ** 2 * (a3 * np.log(1 / xc) + b3), color=INK, lw=0.8, ls=":", label="x²(a ln(1/x) + b)")
a.loglog(X_LAT, g3, "o", color=COLOR["heat"], ms=5, label="simple cubic lattice, T = 0.05J")
a.set_xlabel("ck/T"); a.set_ylabel("Γ c² ρ_s² / T⁵"); a.set_title("(b) 3D Néel AFM, Born rate")
a.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_47_afm_sigma_model", out)
stamp("figure")
r.finish()
