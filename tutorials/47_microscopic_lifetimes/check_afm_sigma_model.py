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
    1/tau_k = T^{d+1} / (c^{d-1} rho_s^2) f_d(c k / T),
f_d the dimensionless integral above at T = c = F = 1 (sigma_model_f, three- and four-dimensional quadrature).

Checks: (i) the square-lattice Born rate of AntiferromagnetQuartic (Holstein-Primakoff vertex, S = 1/2) over
T^3/rho_s^2 equals f_2(ck/T) at T = 0.1 ... 0.2 J (q quadrature refined towards q = 0, nested_square); (ii) the
small-x laws of the closed form: f_3(x) = x^2 [a ln(1/x) + b], i.e. 1/tau_k ~ k^2 T^3 [a ln(T/ck) + b]/rho_s^2, the
Born-regime counterpart of the quantum low-temperature result of Harris, Kumar, Halperin and Hohenberg, PRB 3, 961
(1971), Gamma_k = 2 omega_E S^-2 eps_k^2 tau^3 (2pi)^-3 (a|ln tau| + a') (abstract; derived there for
eps_k << tau^3, where the logarithm is cut off by the damping of the thermal magnons instead of by k; their
constants a, a' were not accessible to us), and the 2D law of f_2.  The three-dimensional lattice rate
(AntiferromagnetQuartic.cubic, linear tetrahedron method) shares the golden-rule code of (i); its vertex equals the
sigma-model amplitude (tests/test_afm_quartic.py), and its Born rate approaches f_3 as the k3 grid is refined
(0.75, 0.89 of f_3 at x = 0.4 for n_kp = 28, 40; cluster job 807921), too slowly for a check here.  The 2D
prefactor of Tyc and Halperin, PRB 42, 2096 (1990) could not be accessed: the 2D reference is this closed form.
Writes docs/images/tutorial_47_afm_sigma_model.png.
"""
import os
import sys
import time
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import magnon_interactions as MI          # noqa: E402

out = results_folder("tutorial_47")
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))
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


def sigma_model_f(x, d, n_e=120, n_a=96, n_s=1024, n_phi=48, e_max=45.0):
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
f2f = np.array([sigma_model_f(x, 2, n_e=180, n_a=144, n_s=2048) for x in X_LAW[[0, 2]]])
f3 = np.array([sigma_model_f(x, 3) for x in X_LAW])
f3f = np.array([sigma_model_f(x, 3, n_e=160, n_a=128, n_s=2048, n_phi=64) for x in X_LAW[[0, 2]]])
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
stamp("small-x laws")

# ====================================================================== lattice Born rates
S = 0.5
RHO = S ** 2                                                        # J S^2 (J = 1, a = 1)
SQ = MI.AntiferromagnetQuartic.square(S=S)
C2 = 2 * np.sqrt(2) * S
D2 = np.array([np.cos(0.3), np.sin(0.3)])


def nested_square(h, m, depth):
    """Patches covering the square [-h, h]^2, refined geometrically towards q = 0: the 12 outer blocks (side h/2, m x m
    cells) of a 4 x 4 split, then the same for the inner square [-h/2, h/2]^2, depth times; the innermost square
    has 4m x 4m cells.  The soft region q <~ k (all four magnons soft, (1 + n3)(1 + n4) ~ T^2/E3 E4) needs a q
    spacing below k: a uniform midpoint grid converges slowly there (n_q = 16, 32, 48, 64 at ck/T = 0.4 give
    0.72, 0.85, 0.91, 0.99 of the closed form, cluster job 807921), the nested one does not."""
    out = []
    for _ in range(depth):
        b = h / 2
        for i in range(4):
            for j in range(4):
                if i in (1, 2) and j in (1, 2):
                    continue
                out.append(MI.Patch(np.array([-h + i * b, -h + j * b]), np.array([b, 0.0]), np.array([0.0, b]), m))
        h = b
    out.append(MI.Patch.square((0.0, 0.0), h, 4 * m))
    return out


def _job_patches(job):
    x, T, m, depth, nkp = job
    h = 10 * T / C2
    k = x * T / C2 * D2
    return k, nested_square(h, m, depth), MI.Patch.square((0, 0), h + 2 * np.linalg.norm(k), nkp)


def _part(task):
    j, i = task
    x, T, m, depth, nkp = jobs[j]
    k, qs, kP = _job_patches(jobs[j])
    return j, SQ.relaxation_rate(k, 0, T, processes=("2-2",), q_patch=qs[i], kp_patch=kP)


jobs = ([(x, 0.15, 8, 4, 200) for x in X_LAW] + [(0.4, T, 8, 4, 200) for T in (0.1, 0.2)]
        + [(0.4, 0.15, 12, 6, 280)])                                 # last: finer quadrature
tasks = [(j, i) for j in range(len(jobs)) for i in range(len(_job_patches(jobs[j])[1]))]
rates = np.zeros(len(jobs))
with mp.get_context("fork").Pool(WORKERS) as pool:
    for n_done, (j, v) in enumerate(pool.imap_unordered(_part, tasks), 1):
        rates[j] += v
        if n_done % 24 == 0:
            stamp(f"{n_done}/{len(tasks)} rate parts")
stamp("lattice rates")
g2 = rates[:4] / (0.15 ** 3 / RHO ** 2)
g2T = rates[4:6] / (np.array([0.1, 0.2]) ** 3 / RHO ** 2)
conv2 = rates[6] / rates[2]
print("2D, T = 0.15: Gamma rho^2/T^3 =", g2, " f_2 =", f2, " ratio", g2 / f2)
print("2D, x = 0.4, T = 0.1, 0.2:", g2T / f2[2], "; quadrature (m 12, depth 6, n_kp 280)/(8, 4, 200):", conv2)
r.close("2D Born rate quadrature, nested q (m, depth, n_kp) = (12, 6, 280) / (8, 4, 200), x = 0.4", conv2, 1.0,
        rtol=0.02, source="convergence")
for x, a, b in zip(X_LAW, g2, f2):
    r.close(f"square AFM S = 1/2, T = 0.15 J: Gamma rho_s^2/T^3 at ck/T = {x:g}", a, b, rtol=0.05,
            source="sigma model f_2 (closed form here)")
for T, a in zip((0.1, 0.2), g2T):
    r.close(f"square AFM, T = {T:g} J: Gamma rho_s^2/T^3 / f_2 at ck/T = 0.4", a / f2[2], 1.0, rtol=0.05,
            source="sigma model (lattice corrections ~ (T/J)^2)")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
xc = np.geomspace(0.05, 1.0, 14)
f2c = [sigma_model_f(x, 2) for x in xc]
f3c = [sigma_model_f(x, 3) for x in xc]
a = ax[0]
a.loglog(xc, f2c, color=MUTED, lw=1.2, label="σ model f₂ (closed form)")
a.loglog(X_LAW, g2, "o", color=COLOR["heat"], ms=5, label="square lattice, T = 0.15J")
a.loglog([0.4, 0.4], g2T, "s", color=COLOR["heat"], ms=4, mfc="none", label="T = 0.1, 0.2J")
a.set_xlabel("ck/T"); a.set_ylabel("Γ ρ_s² / T³"); a.set_title("(a) 2D Néel AFM, Born rate")
a.legend(fontsize=7, frameon=False)
a = ax[1]
a.loglog(xc, f3c, color=MUTED, lw=1.2, label="σ model f₃ (closed form)")
a.loglog(xc, xc ** 2 * (a3 * np.log(1 / xc) + b3), color=INK, lw=0.8, ls=":", label="x²(a ln(1/x) + b)")
a.set_xlabel("ck/T"); a.set_ylabel("Γ c² ρ_s² / T⁵"); a.set_title("(b) 3D Néel AFM, Born rate")
a.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_47_afm_sigma_model", out)
stamp("figure")
r.finish()
