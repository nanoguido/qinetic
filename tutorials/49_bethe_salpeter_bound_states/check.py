"""Tutorial 49: two-particle problems with qinetic.engines.bethe_salpeter.  Checks:
  1. Two-magnon bound states of the Heisenberg ferromagnet (exact two-magnon sector, T-matrix with the four-magnon
     vertex):
     * spin-1/2 chain, XXZ:  E_b(K) = J (Delta^2 - cos^2 K/2) / Delta  (Bethe, Z. Phys. 71, 205 (1931); Delta = 1:
       E_b = J S (1 - cos K));
     * general S and single-ion anisotropy D: the relative-coordinate equations of Wortis [Phys. Rev. 132, 85 (1963)]
       give a cubic for y = 1/x (wave function x^r), derived below; with D the single-ion bound state of Silberglitt
       and Torrance [PRB 2, 772 (1970)] appears;
     * exact diagonalization of the spin Hamiltonian in the two-deviation sector (chain and 4 x 4 lattice);
     * square lattice (input.toml): two degenerate bound states (s and d) at K = (pi, pi), E = 2 z J S - J.
  2. B1g two-magnon Raman scattering of the square-lattice Neel AFM with final-state interactions (ladder):
     the bare pair density against the closed form of Chubukov and Frenkel [CF, PRB 52, 9760 (1995), Eq. (46)], and
     the peak positions against Canali and Girvin [PRB 45, 7127 (1992)] and CF.
  3. Excitons (Bethe-Salpeter, radial channels): 2D hydrogen E_n = -Ry*/(n - 1/2)^2 and |psi_ns(0)|^2 ~ (n - 1/2)^-3
     (Shinada and Sugano, J. Phys. Soc. Jpn. 21, 1936 (1966)); massive Dirac excitons -> hydrogen as alpha -> 0;
     Rytova-Keldysh potential against an independent real-space solution with V(r) = -(pi/2 eps r0)[H_0 - Y_0](r/r0);
     valley selection rules and eta(k) = 2 tau cos(theta)/(1 + cos^2 theta) (Yao, Xiao and Niu, PRB 77, 235406
     (2008)).
  4. RPA: Stoner and Neel criteria of the square-lattice Hubbard model against the exact DOS and against the
     linearized self-consistent mean field of tutorial 31; the 2D plasmon against Stern's closed form [PRL 18, 546
     (1967)] and its sqrt(q) law.
Writes docs/images/tutorial_49_bethe_salpeter.png.

Derivation of the Wortis cubic (chain, nearest neighbours, energies E' = E - A_0, A_0 = 2[2 J S Delta + D(2S-1) + h],
c = cos K/2, s = sqrt(S(2S - 1))).  Orthonormal pair states |r> (deviations r apart, r >= 1) and |0> (double
deviation) with total momentum K:  hopping -2JSc between r and r+1 (r >= 1), -2Jsc between 0 and 1, extra energy -J Delta
at r = 1 and -2D at r = 0.  With psi_r = x^r (r >= 1), E' = -2JSc (x + 1/x); the r = 1 and r = 0 equations give
    (2JSc (y + 1/y) - 2D)(2JSc y - J Delta) = 4 J^2 S (2S - 1) c^2,     y = 1/x,
bound (|x| < 1) roots y real with |y| > 1.  For S = 1/2 there is no |0> and y = Delta/c (Bethe).
"""
import itertools
import os
import sys
import time
from math import pi, sqrt

import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ellipe, ellipk, struve, y0

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick, run_subscripts  # noqa: E402

NR = pick(240, 60)                       # radial grid of the exciton solver (quick mode: coarse)
LAD = pick((600, 1601), (60, 201))       # Raman ladder: cells per side, energies

from qinetic.engines import bethe_salpeter as BS                # noqa: E402
from qinetic.engines import magnon_interactions as MI           # noqa: E402
from qinetic.inputs import config as C                          # noqa: E402
from qinetic.models import meanfield as MF                      # noqa: E402
from qinetic.models.spins import spiral as SP                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_49")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 49: Bethe-Salpeter bound states (two magnons, Raman, excitons) and RPA")


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


# ====================================================================== 1. two-magnon bound states
fm2 = BS.FerromagnetTwoMagnon.from_config(cfg, d=2)
S2, J = fm2.S, fm2.J
model = C.model_from_config(cfg)
kk = np.random.default_rng(49).uniform(-pi, pi, (200, 2))
r.close("input.toml LSWT band vs eps(k) = J S (4 - gamma_k)",
        float(np.max(np.abs(SP.bdg_energies(model, kk)[:, 0] - fm2.eps(kk)))), 0.0, atol=1e-10, source="LSWT")

hp = BS.FerromagnetTwoMagnon(d=2, S=1.0, vertex="hp")
k1, k2, k3 = np.random.default_rng(1).uniform(-pi, pi, (3, 100, 2))
r.close("HP quartic vertex vs tutorial 39 (FerromagnetQuartic)",
        float(np.max(np.abs(hp.vertex(k1, k2, k3, k1 + k2 - k3)
                            - MI.FerromagnetQuartic.square(1.0, 1.0).vertex(k1, k2, k3, k1 + k2 - k3)))), 0.0,
        atol=1e-14, source="Dyson / HP, tutorial 39")


def ed_two_deviations(L, d, S, J=1.0, Delta=1.0, D=0.0, h=0.0):
    """Exact diagonalization in the two-deviation sector from the standard spin matrix elements."""
    sites = list(itertools.product(range(L), repeat=d))
    index = {s: i for i, s in enumerate(sites)}
    Ns = len(sites)
    bonds = [(index[s], index[tuple((s[a] + (a == b)) % L for a in range(d))]) for s in sites for b in range(d)]
    nmax = int(round(2 * S))
    basis = []
    for i in range(Ns):
        for j in range(i, Ns):
            n = [0] * Ns
            n[i] += 1
            n[j] += 1
            if max(n) <= nmax:
                basis.append(tuple(n))
    pos = {b: i for i, b in enumerate(basis)}
    H = np.zeros((len(basis), len(basis)))
    up = lambda m: sqrt(S * (S + 1) - m * (m + 1))
    dn = lambda m: sqrt(S * (S + 1) - m * (m - 1))
    for a, n in enumerate(basis):
        m = [S - x for x in n]
        H[a, a] += sum(-J * Delta * m[i] * m[j] for i, j in bonds) - D * sum(x * x for x in m) - h * sum(m)
        for i, j in bonds:
            for p, q in ((i, j), (j, i)):
                if n[p] >= 1 and n[q] < nmax:
                    nn = list(n)
                    nn[p] -= 1
                    nn[q] += 1
                    H[pos[tuple(nn)], a] += -0.5 * J * up(m[p]) * dn(m[q])
    EF = -J * Delta * S * S * len(bonds) - D * S * S * Ns - h * S * Ns
    return np.sort(np.linalg.eigvalsh(H) - EF)


for (L, d, S, Dl, D) in ((12, 1, 0.5, 1.0, 0.0), (8, 1, 1.0, 1.0, 0.5), (4, 2, 0.5, 1.0, 0.0)):
    f = BS.FerromagnetTwoMagnon(d=d, S=S, Delta=Dl, D=D)
    E = np.sort(np.concatenate([f.mesh_spectrum(nK, L) for nK in itertools.product(range(L), repeat=d)]))
    ref = ed_two_deviations(L, d, S, 1.0, Dl, D)
    r.close(f"two-magnon spectrum vs exact diagonalization, {'x'.join([str(L)] * d)}, S = {S:g}, D = {D:g}: max dev",
            float(np.max(np.abs(E - ref))) if len(E) == len(ref) else 1.0, 0.0, atol=1e-10, source="spin ED")

chain = BS.FerromagnetTwoMagnon(d=1, S=0.5)
for K in (pi / 2, 2 * pi / 3, pi):
    Eb = chain.bound_states(K)
    r.close(f"chain S = 1/2, E_b(K = {K / pi:.3g} pi)", float(Eb[0]) if len(Eb) == 1 else np.nan,
            0.5 * (1 - np.cos(K)), rtol=1e-10, source="Bethe 1931: J S (1 - cos K)")
xxz = BS.FerromagnetTwoMagnon(d=1, S=0.5, Delta=1.5)
Eb = xxz.bound_states(pi / 2)
r.close("chain S = 1/2, XXZ Delta = 1.5, E_b(pi/2)", float(Eb[0]), (1.5 ** 2 - np.cos(pi / 4) ** 2) / 1.5,
        rtol=1e-10, source="Bethe / Orbach: J (Delta^2 - cos^2 K/2)/Delta")


def wortis_cubic(S, K, J=1.0, Delta=1.0, D=0.0, h=0.0):
    """Bound and antibound energies of the chain from the relative-coordinate cubic (docstring)."""
    c = np.cos(K / 2)
    a = 2 * J * S * c
    A0 = 2 * (2 * J * S * Delta + D * (2 * S - 1) + h)
    coef = [a * a, -a * J * Delta - 2 * D * a, a * a + 2 * D * J * Delta - 4 * J * J * S * (2 * S - 1) * c * c,
            -a * J * Delta]
    y = np.roots(coef)
    y = np.real(y[(np.abs(y.imag) < 1e-10) & (np.abs(y.real) > 1 + 1e-12)])
    return np.sort(A0 - a * (y + 1 / y))


bound_rows = []
for (S, D, Ks) in ((1.0, 0.0, (1.0, 2.0, 2.8)), (1.0, 0.5, (0.8, 1.5, 2.5)), (1.5, 0.3, (1.5, 2.5))):
    f = BS.FerromagnetTwoMagnon(d=1, S=S, D=D)
    for K in Ks:
        Eb, ref = f.bound_states(K), wortis_cubic(S, K, D=D)
        good = len(Eb) == len(ref)
        dev = float(np.max(np.abs(Eb - ref))) if good and len(ref) else (0.0 if good else 1.0)
        bound_rows.append((S, D, K, Eb))
        r.close(f"chain S = {S:g}, D = {D:g}, K = {K:g}: {len(Eb)} bound state(s), max |T-matrix - cubic|", dev, 0.0,
                atol=1e-9, source="Wortis 1963; Silberglitt-Torrance 1970" if D else "Wortis 1963")

Ecorner = fm2.bound_states((pi, pi))
r.close("square lattice (input.toml), K = (pi, pi): two bound states at 2zJS - J",
        float(np.max(np.abs(Ecorner - (2 * 4 * J * S2 - J)))) if len(Ecorner) == 2 else 1.0, 0.0, atol=1e-10,
        source="s and d bond pairs, Wortis 1963")
N2, n2 = 32, 12
K2 = 2 * pi * n2 / N2
Eb2 = fm2.bound_states((K2, K2))
lo2, _ = fm2.continuum((K2, K2))
Em2 = np.sort(fm2.mesh_spectrum((n2, n2), N2))
Eb2 = Eb2[Eb2 < lo2 - 0.05]
r.close(f"square lattice, K = ({n2}/{N2}) 2pi (1, 1): T-matrix vs 32 x 32 lattice", float(np.max(np.abs(Em2[:len(Eb2)] - Eb2))),
        0.0, atol=1e-6, source="finite lattice (exponentially localized)")

# the square-lattice bound states along Gamma-X-M-Gamma (figure, threshold)
path = []
NP = pick(41, 6)
for s in np.linspace(0, 1, NP)[1:]:
    path.append((s * pi, 0.0))
for s in np.linspace(0, 1, NP)[1:]:
    path.append((pi, s * pi))
for s in np.linspace(1, 0, NP)[1:-1]:
    path.append((s * pi, s * pi))
path = np.array(path)
sq_lo, sq_hi, sq_b = [], [], []
for K in path:
    lo, hi = fm2.continuum(K)
    sq_lo.append(lo)
    sq_hi.append(hi)
    sq_b.append(fm2.bound_states(K, n=pick(1024, 128), n_scan=pick(120, 30)))
diag = [(i, K[0]) for i, K in enumerate(path) if abs(K[0] - K[1]) < 1e-12 and len(sq_b[i]) and np.min(sq_b[i]) < sq_lo[i]]
say("square lattice: bound states along Gamma-M down to K =", min(x for _, x in diag) / pi, "pi")

# ====================================================================== 2. Raman (B1g)
R = BS.SquareAFMRaman(0.5, 1.0, "cf")
lad = R.ladder(n=LAD[0], n_nu=LAD[1])
nu = lad.nu_mid
ref = 8 * nu / pi ** 2 * ((2 - nu ** 2) * ellipk(nu ** 2) - 2 * ellipe(nu ** 2)) / np.sqrt(np.clip(1 - nu ** 2, 1e-300,
                                                                                                         None))
sel = (nu > 0.2) & (nu < 0.99)
r.close("B1g pair density vs CF Eq. (46), 0.2 < wbar < 0.99: max rel. dev.",
        float(np.max(np.abs(lad.rho[0, 0, sel] / ref[sel] - 1))), 0.0, atol=1e-3,
        source="Chubukov-Frenkel 1995 (triangle-method error ~ 1/n^2)")
w = np.linspace(0.5, 4.2, pick(1500, 150))
I_bare = R.intensity(w, False)
I_cf = R.intensity(w, True)
Rl = BS.SquareAFMRaman(0.5, 1.0, "lswt")
Rl.ladder(n=LAD[0], n_nu=LAD[1])                               # (the default mesh in full mode)
I_lswt = Rl.intensity(w, True)
# the interacting peak is sharp and asymmetric: refine on a fine window (the ladders are cached)
w_cf, w_lswt = R.peak(), Rl.peak()
say("Raman peaks (J): CF vertex", w_cf, " LSWT vertex", w_lswt)


def cf_g(x):
    return x * ((2 - x * x) * ellipk(x * x) - 2 * ellipe(x * x)) / np.sqrt(1 - x * x)


def cf_I(wb):
    """I(wbar + i0) from the one-dimensional dispersion integral of CF Eq. (47) (independent of the 2D mesh):
    P int g/(wbar - nu) = -int [g(nu) - g(wbar)]/(nu - wbar) - g(wbar) ln((1 - wbar)/wbar)."""
    pv = quad(lambda x: (cf_g(x) - cf_g(wb)) / (x - wb), 0, 1, points=[wb], limit=400, epsabs=1e-13)[0] \
        + cf_g(wb) * np.log((1 - wb) / wb)
    return (8 / pi ** 2) * (-pv - 1j * pi * cf_g(wb))


res = minimize_scalar(lambda wb: np.imag(cf_I(wb) / (1 + cf_I(wb) / (4 * 0.5))), bounds=(0.55, 0.85),
                      method="bounded", options={"xatol": 1e-9})
# The pair density diverges as (1 - wbar)^-1/2 at the zone-boundary edge; the ladder keeps the exact cumulative
# weight of the linear-triangle mesh (histogram), so the edge weight is not lost.  The histogram leaves a ~1e-3
# ripple in the spectrum; R.peak() therefore fits a cubic to the top of the peak.  Remaining: mesh error ~ 1/n^2
# (2.7e-5 at n = 200).
R300 = BS.SquareAFMRaman(0.5, 1.0, "cf")
R300.ladder(n=pick(300, 40), n_nu=LAD[1])
w_cf300 = R300.peak()
say("Raman peak / 4J, mesh n = 300 / 600, dispersion integral:", w_cf300 / 4, w_cf / 4, res.x)
r.close("B1g peak, S = 1/2, ladder: 2D triangle mesh (n = 600) vs CF Eq. (47) dispersion integral", w_cf / 4, res.x,
        rtol=1e-4, source="same ladder, independent quadrature")
r.close("B1g bare spectrum: divergence at the zone-boundary energy 8JS", BS.peak(w, I_bare)[0], 4.0, rtol=1e-3,
        source="CF Eq. (40): 4J")
r.true("B1g peak with final-state interactions, S = 1/2 (CF vertex / LSWT vertex)", 2.7 < w_cf < 2.95 and
       2.7 < w_lswt < 2.95, f"{w_cf:.3f} J / {w_lswt:.3f} J",
       source="2.7 J Parkinson; 2.78 J CF Eq. (49); 2.92 J Canali-Girvin")

# ====================================================================== 3. excitons
H = BS.IsotropicExcitons("parabolic", Eg=0.0, mu=0.5, eps=1.0)
E0s, a0, kr, wr = H.solve(0, NR)
E1p, *_ = H.solve(1, NR)
E2d, *_ = H.solve(2, NR)
for n, E in ((1, E0s[0]), (2, E0s[1]), (3, E0s[2])):
    r.close(f"2D hydrogen, {n}s: E / Ry*", E / H.rydberg, -1 / (n - 0.5) ** 2, rtol=1e-4,
            source="-1/(n - 1/2)^2")
r.close("2D hydrogen, 2p: E / Ry*", E1p[0] / H.rydberg, -4 / 9, rtol=1e-4, source="n = 2")
r.close("2D hydrogen, 3d: E / Ry*", E2d[0] / H.rydberg, -4 / 25, rtol=1e-4, source="n = 3")
psi0 = np.sum((wr * kr)[:, None] * a0[:, :3], 0) / (2 * pi)
r.close("2D hydrogen, |psi_1s(0)|^2 pi a*^2", psi0[0] ** 2 * pi * H.bohr ** 2, 8.0, rtol=1e-3,
        source="Shinada-Sugano 1966")
r.close("oscillator strengths 2s/1s", psi0[1] ** 2 / psi0[0] ** 2, 1 / 27, rtol=2e-3, source="(n - 1/2)^-3")

alphas = np.array([0.4, 0.2, 0.1, 0.05, 0.025, 0.0125])
ratio = []
for al in alphas:
    X = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=1 / al)
    E, *_ = X.solve(0, NR)
    ratio.append((E[0] - X.Eg) / (-4 * X.rydberg))
ratio = np.array(ratio)
dev = np.abs(ratio - 1)
say("Dirac 1s / hydrogen:", ratio)
r.true("massive Dirac 1s binding / 4 Ry* -> 1 as alpha = e^2/eps v -> 0 (alpha = 0.4 ... 0.0125)",
       np.all(np.diff(dev[1:]) < 0) and dev[-1] < 2e-3, ", ".join(f"{x:.4f}" for x in ratio),
       source="parabolic limit: 2D hydrogen")

al = 0.5
Xp = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=1 / al, valley=1)
Xm = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=1 / al, valley=-1)
Ep1, *_ = Xp.solve(1, NR)
Em1, *_ = Xp.solve(-1, NR)
Ep1m, *_ = Xm.solve(-1, NR)
r.close("valley symmetry E_{m=+1}(K) - E_{m=-1}(K')", float(Ep1[0] - Ep1m[0]), 0.0, atol=1e-12,
        source="time reversal")
r.true("2p(+1) - 2p(-1) splitting in valley K (Berry phase)", abs(Ep1[0] - Em1[0]) > 1e-3,
       f"{(Ep1[0] - Em1[0]) / Xp.rydberg:+.4f} Ry*", source="Zhou et al. PRL 115, 166803 (2015)")
kx = np.linspace(0.0, 3.0, 13)
for X, tau in ((Xp, 1), (Xm, -1)):
    _, _, eta = X.interband_circular(kx, 0.4 * kx)
    ct = X.cos_theta(np.hypot(kx, 0.4 * kx))
    r.close(f"interband circular polarization eta(k), valley {tau:+d}: max dev",
            float(np.max(np.abs(eta - 2 * tau * ct / (1 + ct ** 2)))), 0.0, atol=1e-12, source="Yao-Xiao-Niu 2008")
Es, a_s, ks, ws = Xp.solve(0, NR)
Ed, a_d, kd, wd = Xp.solve(-2, NR)
r.true("valley K: sigma+ couples to s (m = 0), sigma- to d (m = -2) only",
       np.all(Xp.optical_amplitude(0, a_s, ks, ws, -1) == 0) and np.all(Xp.optical_amplitude(-2, a_d, kd, wd, 1) == 0)
       and abs(Xp.optical_amplitude(0, a_s, ks, ws, 1)[0]) > 0 and abs(Xp.optical_amplitude(-2, a_d, kd, wd, -1)[0]) > 0,
       "angular momentum", source="Xiao et al. PRL 108, 196802 (2012)")


def real_space_levels(mu, eps, r0, n=20000, rmax=120.0, nlev=3):
    """Lowest s levels (m = 0) of -(1/2mu)(1/r)(r R')' + V(r) R = E R in 2D: finite volumes on the cell centres
    r_i = (i + 1/2) h (flux r R' = 0 at r = 0, R = 0 at rmax), symmetric with the weight r_i; second order.
    V = Rytova-Keldysh (r0 > 0) or -1/(eps r)."""
    h = rmax / n
    rr = (np.arange(n) + 0.5) * h
    rf = np.arange(n + 1) * h                                       # cell faces, rf[0] = 0
    V = -(pi / (2 * eps * r0)) * (struve(0, rr / r0) - y0(rr / r0)) if r0 > 0 else -1 / (eps * rr)
    d = (rf[1:] + rf[:-1]) / (2 * mu * h * h) + rr * V
    e = -rf[1:-1] / (2 * mu * h * h)
    s = np.sqrt(rr)
    return eigh_tridiagonal(d / rr, e / (s[:-1] * s[1:]), select="i", select_range=(0, nlev - 1))[0]


NRS = pick((20000, 40000), (2000, 4000))
lev_h = [real_space_levels(0.5, 1.0, 0.0, n=n) for n in NRS]
lev_h = (4 * lev_h[1] - lev_h[0]) / 3
r.close("real-space solver, hydrogen 1s (sanity of the reference)", lev_h[0] / H.rydberg, -4.0, rtol=1e-4,
        source="-4 Ry*")
R0 = 5.0
K = BS.IsotropicExcitons("parabolic", Eg=0.0, mu=0.5, eps=1.0, r0=R0)
Ek, *_ = K.solve(0, NR)
lev = [real_space_levels(0.5, 1.0, R0, n=n) for n in NRS]
lev = (4 * lev[1] - lev[0]) / 3
for i, nm in enumerate(("1s", "2s")):
    r.close(f"Rytova-Keldysh, r0 = {R0 / H.bohr:g} a*: {nm} energy", Ek[i], lev[i], rtol=5e-4,
            source="real space, H_0 - Y_0 (independent)")

# ====================================================================== 4. RPA
t, T, FILL = 1.0, 0.1, 0.6
N = pick(400, 60)
u = 2 * pi * (np.arange(N) + 0.37) / N
kx_, ky_ = np.meshgrid(u, u, indexing="ij")
e = -2 * t * (np.cos(kx_) + np.cos(ky_))
mu = BS.chemical_potential(e, FILL, T)
chi_s = BS.lindhard_static(e, e, mu, T)
dos_chi = quad(lambda E: BS.square_lattice_dos(E, t) * BS.minus_fermi_derivative(E - mu, T), -4, 4,
               points=[0.0, mu], limit=500, epsabs=1e-14)[0]
r.close(f"Stoner: chi0_s(q -> 0) at filling {FILL}, T = {T}", chi_s, dos_chi, rtol=1e-6,
        source="int rho (-f'), exact DOS")
cfg31 = inputs(os.path.join(HERE, "..", "31_mean_field_bcs_hubbard"))
kin = C.model_from_config(cfg31)
U_mf = MF.critical_coupling(kin, T, "ferro", 1.0, 30.0, N=N, filling=FILL)
r.close("Stoner U_c: RPA 1/chi0_s vs linearized mean field (tutorial 31)", 1 / chi_s, U_mf, rtol=1e-6,
        source="Stoner 1938; same k grid")
chiQ = BS.lindhard_static(e, -e, 0.0, T)
dos_Q = 2 * quad(lambda E: BS.square_lattice_dos(E, t) * np.tanh(E / (2 * T)) / (2 * E), 1e-14, 4, points=[1e-6],
                 limit=500)[0]
r.close(f"Neel: U_c = 1/chi0_s(pi, pi) at half filling, T = {T}", 1 / chiQ, 1 / dos_Q, rtol=1e-6,
        source="1 = U int rho tanh(e/2T)/2e (Hirsch 1985)")

gas = BS.ElectronGas2D()


def stern_re_chi0(q, w, m=1.0, kF=1.0):
    """Re chi0(q, w) of the 2D electron gas above the particle-hole continuum (Stern 1967)."""
    qb = q / kF
    nm, npl = w * m / (q * kF) - qb / 2, w * m / (q * kF) + qb / 2
    return -(m / pi) / qb * (qb + np.sqrt(nm ** 2 - 1) - np.sqrt(npl ** 2 - 1))


qs = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3])
wp = np.array([gas.plasmon(q) for q in qs])
wst = np.array([brentq(lambda w: 1 - gas.coulomb(q) * stern_re_chi0(q, w), gas.continuum_edge(q) * (1 + 1e-9),
                       50 * gas.continuum_edge(q) + 10, xtol=1e-15) for q in qs])
r.close("2D plasmon, RPA root vs Stern closed form, q = 0.01 ... 0.3 kF: max rel. dev.",
        float(np.max(np.abs(wp / wst - 1))), 0.0, atol=1e-8, source="Stern, PRL 18, 546 (1967)")
qq = np.array([0.001, 0.002])
lim = np.array([gas.plasmon(q) / gas.plasmon_long_wavelength(q) for q in qq])
r.close("plasmon w(q) / sqrt(2 pi n q / eps m), q -> 0 (linear extrapolation)", 2 * lim[0] - lim[1], 1.0, rtol=1e-4,
        source="Stern 1967")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 3, figsize=(12.6, 7.4))
a = ax[0, 0]
Kc = np.linspace(0, pi, 300)
a.fill_between(Kc / pi, 2 * (1 - np.cos(Kc / 2)), 2 * (1 + np.cos(Kc / 2)), color=MUTED, alpha=0.25, lw=0,
               label="continuum, S = 1/2")
a.plot(Kc / pi, 0.5 * (1 - np.cos(Kc)), color=MUTED, ls="--", lw=2.5, label="Bethe: JS(1 - cos K)")
Kb = np.linspace(0.05, pi, pick(40, 4))
a.plot(Kb / pi, [chain.bound_states(K)[0] for K in Kb], ".", color=COLOR["spin"], ms=5, label="T-matrix, S = 1/2")
fD = BS.FerromagnetTwoMagnon(d=1, S=1.0, D=0.5)
for K in Kb:
    Eb = fD.bound_states(K)
    lo, _ = fD.continuum(K)
    a.plot(np.full(np.sum(Eb < lo), K / pi), Eb[Eb < lo] / 2, "x", color=COLOR["heat"], ms=4)
a.plot([], [], "x", color=COLOR["heat"], label="S = 1, D = 0.5J (E/2S)")
a.set(xlabel="K / pi", ylabel="E / J", title="(a) two-magnon bound states, chain")
a.legend(fontsize=7, loc="upper left")
a = ax[0, 1]
xs = np.arange(len(path))
a.fill_between(xs, sq_lo, sq_hi, color=MUTED, alpha=0.25, lw=0, label="continuum")
for i, Eb in enumerate(sq_b):
    Eb = Eb[Eb < sq_lo[i] - 1e-6]
    a.plot(np.full(len(Eb), i), Eb, ".", color=COLOR["spin"], ms=4)
a.plot([], [], ".", color=COLOR["spin"], label="bound states")
a.set_xticks([0, 39, 79, len(path) - 1], ["Γ", "X", "M", "Γ"])
a.set(ylabel="E / J", title="(b) square lattice (input.toml), S = 1/2")
a.legend(fontsize=7)
a = ax[0, 2]
a.plot(w, I_bare / I_bare.max(), color=MUTED, label="no interaction")
a.plot(w, I_cf / I_cf.max(), color=COLOR["light"], label="ladder (CF vertex)")
a.plot(w, I_lswt / I_lswt.max(), color=COLOR["light"], ls="--", label="ladder (LSWT vertex)")
a.axvline(2.92, color=MUTED, ls=":", label="Canali-Girvin 2.92 J")
a.set(xlabel="Raman shift ω / J", ylabel="B1g intensity (norm.)", title="(c) two-magnon Raman, S = 1/2")
a.legend(fontsize=7)
a = ax[1, 0]
# up to 1.5 Ry* above the gap: further up, the discrete radial grid (N = 200) shows as ripples in the continuum
om = np.linspace(1 - 6 * Xp.rydberg, 1 + 1.5 * Xp.rydberg, pick(800, 40))
Ap, Am = Xp.absorption(om, +1, N=pick(200, 40)), Xp.absorption(om, -1, N=pick(200, 40))
a.plot((om - 1) / Xp.rydberg, Ap, color=COLOR["light"], label="σ+ (valley K)")
# sigma- couples only to m = -2 (d excitons from n = 3, at -0.16 Ry*, merged with the onset): weak, scaled up
F = 10.0 ** np.round(np.log10(0.1 * Ap.max() / Am.max()))
a.plot((om - 1) / Xp.rydberg, F * Am, color=COLOR["light"], ls="--",
       label=f"σ− × 10^{np.log10(F):.0f} (m = −2 channel)")
a.set_yscale("log"); a.set_ylim(1e-4 * Ap.max(), 3 * Ap.max())
for n in (1, 2, 3):
    a.axvline(-1 / (n - 0.5) ** 2, color=MUTED, ls=":", lw=1)
a.set(xlabel="(ω − Δ) / Ry*", ylabel="absorption (arb.)", title=f"(d) Dirac excitons, α = {al:g}")
a.legend(fontsize=7)
a = ax[1, 1]
qf = np.linspace(0.002, 0.35, 60)
a.fill_between(qf, 0, gas.continuum_edge(qf), color=MUTED, alpha=0.25, lw=0, label="particle-hole continuum")
a.plot(qf, gas.plasmon_long_wavelength(qf), color=MUTED, ls="--", label="√(2πnq/εm)")
a.plot(qs, wst, "o", mfc="none", color=MUTED, ms=7, label="Stern (closed form)")
a.plot(qs, wp, ".", color=COLOR["heat"], ms=6, label="RPA, Qinetic")
a.set(xlabel="q / k_F", ylabel="ω / (k_F² / m)", title="(e) 2D plasmon (RPA), r_s = √2")
a.legend(fontsize=7)
a = ax[1, 2]
Ts = np.linspace(0.05, 0.6, pick(12, 2))
Us_f, Us_n, Ud_f, Ud_n = [], [], [], []
for TT in Ts:
    m_ = BS.chemical_potential(e, FILL, TT)
    Us_f.append(1 / BS.lindhard_static(e, e, m_, TT))
    Us_n.append(1 / BS.lindhard_static(e, -e, 0.0, TT))
    Ud_f.append(1 / quad(lambda E: BS.square_lattice_dos(E) * BS.minus_fermi_derivative(E - m_, TT), -4, 4,
                         points=[0.0, m_], limit=500)[0])
    Ud_n.append(1 / (2 * quad(lambda E: BS.square_lattice_dos(E) * np.tanh(E / (2 * TT)) / (2 * E), 1e-14, 4,
                              points=[1e-6], limit=500)[0]))
a.plot(Ts, Ud_f, color=MUTED, ls="--")
a.plot(Ts, Ud_n, color=MUTED, ls="--", label="exact DOS")
a.plot(Ts, Us_f, "o", color=COLOR["spin"], ms=4, label=f"Stoner, n = {FILL}")
a.plot(Ts, Us_n, "s", color=COLOR["heat"], ms=4, label="Néel, n = 1")
a.set(xlabel="T / t", ylabel="U_c / t", title="(f) RPA instabilities, square lattice")
a.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_49_bethe_salpeter", out)
say("figure written")

# exciton Berry curvature at finite Q and the exciton Hall effect: own script (about 2 min)
import subprocess  # noqa: E402
if run_subscripts():
    rc = subprocess.call([sys.executable, os.path.join(HERE, "check_exciton_hall.py")] + sys.argv[1:2])
    r.true("exciton Hall section (check_exciton_hall.py)", rc == 0, "all pass" if rc == 0 else f"exit code {rc}")
r.finish()
