"""Tutorial 39: magnon-magnon interactions beyond linear spin waves (qinetic.engines.magnon_interactions).  Checks:
  1. Hartree-Fock (quartic Holstein-Primakoff, order 1/S) renormalization of collinear magnets:
     * square-lattice Neel AFM at T = 0: Z_c = 1 + r/2S, r = 1 - <sqrt(1 - g^2)> = 0.157947 (Oguchi, Phys. Rev. 117,
       117 (1960); Igarashi, PRB 46, 10763 (1992)), ground-state energy -2J(S + r/2)^2 per site and the LSWT moment
       reduction 0.196602 (Anderson 1952; Hamer, Zheng, Arndt, PRB 46, 6276 (1992));
     * the same at T > 0: Z_c(T) - Z_c(0) = -(sqrt2 zeta(3) / pi S) (T/c)^3, c = 2 sqrt2 J S Z_c (thermal part of
       n + Delta = <n_k sqrt(1 - g_k^2)>, linear magnons near k = 0 and (pi, pi); derived below);
     * simple-cubic ferromagnet: D(T)/D(0) = 1 - (pi/S) zeta(5/2) (T/4 pi D)^{5/2} (Dyson, Phys. Rev. 102, 1217
       (1956); Keffer, Handbuch der Physik XVIII/2 (1966)) + Gamma(7/2) zeta(7/2) T^{7/2} / (192 pi^2 S D^{7/2}),
       the next term from the k^4 parts of 1 - cos k_x and of eps_k (derived below).
  2. Four-magnon (Born) relaxation rate of a thermal-gas magnon in the square-lattice ferromagnet, eps = D k^2 + h:
     * lattice rate vs the continuum Born integral with Dyson's long-wavelength vertex V = -(D/2S) k1.k2;
     * the continuum integral vs its closed form for eps_k >> T:
           1/tau_k -> k^2 T^2 Li_2(e^{-h/T}) / (16 pi S^2 D)                              (derived below)
  3. Three-magnon decay in the 120-degree triangular AFM, S = 1/2 (Chernyshev and Zhitomirsky [CZ], PRB 79, 144416
     (2009), arXiv:0901.4803):  LSWT constants c_0, c_1, c_2, dS of their App. A; the cubic vertex of their Eq. (22);
     the on-shell decay rate Gamma_k vs their Fig. 7 (Gamma-K and M-Gamma lines) and Fig. 5 (dots near Gamma and K),
     digitized from the vector figures of the arXiv source (cz2009_digitized.csv); the decay region.
Writes docs/images/tutorial_39_magnon_interactions.png.

Derivations (hbar = k_B = 1, lattice constant 1).
 * AFM: the bond factor is 1 - (n + Delta)/S; thermal part (1/N) sum_k n_k sqrt(1 - g_k^2); near both Goldstone points
   sqrt(1 - g^2) = k/sqrt2 and eps = c k, so the sum is 2 (2 pi / 4 pi^2) int k^2 dk n(ck)/sqrt2
   = (sqrt2 zeta(3)/pi) (T/c)^3.
 * FM: 1 - Z = (1/S N) sum_k n(eps_k) (1 - cos k_x); expanding 1 - cos k_x = k_x^2/2 - k_x^4/24 and
   eps = D (k^2 - sum_i k_i^4 / 12) gives the two terms quoted (angular averages <n_x^4> = 1/5, <(sum n_i^4) n_x^2> = 1/5).
 * Four magnons: on shell V(k',q';k,q) = -(D/2S) k.q; in 2D the energy shell of k' (fixed k, q) is a circle with
   int d^2k' delta(D(k^2 + q^2 - k'^2 - q'^2)) = pi/2D for every k, q, so 1/tau = (D/2S^2) int d^2q/(2 pi)^2 (k.q)^2
   <B>_circle, B = n_q (1 + n_k' + n_q') - n_k' n_q'.  For eps_k >> T only B -> n_q survives, and
   int d^2q (k.q)^2 n_q / (2 pi)^2 = k^2 (T/D)^2 Li_2(e^{-h/T}) / 8 pi.
"""
import os
import sys
import time

import numpy as np
from scipy.special import gamma, spence, zeta

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import magnon_interactions as MI           # noqa: E402
from qinetic.inputs import config as C                          # noqa: E402
from qinetic.models.spins import spiral as SP                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_39")
cfg = inputs(HERE)
t0 = time.time()
pi, sqrt2 = np.pi, np.sqrt(2.0)
r = Report("Tutorial 39: magnon-magnon interactions (Hartree-Fock, four-magnon scattering, three-magnon decay)")


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


# ====================================================================== 1. Hartree-Fock
S, J = cfg["model"]["S"], cfg["interaction"][0]["J"]
R_OGUCHI = 0.157947
m_lswt = C.model_from_config(cfg)
k = np.random.default_rng(39).uniform(-3, 3, (200, 2))
g = 0.5 * (np.cos(k[:, 0]) + np.cos(k[:, 1]))
r.close("input.toml LSWT bands vs 4JS sqrt(1 - g^2)",
        float(np.max(np.abs(SP.bdg_energies(m_lswt, k) - (4 * J * S * np.sqrt(1 - g ** 2))[:, None]))), 0.0,
        atol=1e-8, source="Anderson 1952")

afm = MI.square_afm(S, J)
hf = MI.hartree_fock(afm, 0.0, N=pick(128, 32))
r.close("square AFM, T = 0: Z_c", float(hf.factors[0]), 1 + R_OGUCHI / (2 * S), rtol=2e-6, source="Oguchi 1960")
r.close("square AFM: E / N J (Hartree-Fock)", float(hf.energy / 2), -2 * (S + R_OGUCHI / 2) ** 2, rtol=1e-6,
        source="Oguchi 1960")
m64 = MI.hartree_fock(afm, 0.0, N=pick(64, 16)).magnetization[0]
r.close("square AFM: moment reduction S - <S^z> (Richardson N = 64, 128)", S - (2 * hf.magnetization[0] - m64),
        0.196602, rtol=1e-4, source="Hamer et al. 1992")

T_afm = np.array([0.02, 0.05, 0.1, 0.15, 0.2])
Z0 = float(MI.hartree_fock(afm, 0.0, N=pick(256, 48)).factors[0])
dZ = []
for T in T_afm:
    dZ.append(float(MI.hartree_fock(afm, T, N=pick(256, 48)).factors[0]) - Z0)
dZ = np.array(dZ)
dZ_ref = -(sqrt2 * zeta(3) / (pi * S)) * (T_afm / (2 * sqrt2 * S * J * Z0)) ** 3
say("AFM Z(T) - Z(0):", dZ, "T^3 law:", dZ_ref, "ratio", dZ / dZ_ref)
# relative corrections O(T^2) (ratio - 1 = 0.003 at T = 0.05, 0.015 at T = 0.1)
r.close("square AFM: Z_c(T) - Z_c(0), T = 0.05 J", dZ[1], dZ_ref[1], rtol=0.01, source="T^3 law (derived)")

fm3 = MI.cubic_fm(1.0, 1.0)
T_fm = np.array([0.05, 0.1, 0.2, 0.3, 0.4])
D3 = 1.0
soft = np.array([1 - float(MI.hartree_fock(fm3, T, N=pick(48, 12)).factors[0]) for T in T_fm])
dyson = pi * zeta(2.5) * (T_fm / (4 * pi * D3)) ** 2.5
dyson2 = dyson + gamma(3.5) * zeta(3.5) * T_fm ** 3.5 / (192 * pi ** 2 * D3 ** 3.5)
say("cubic FM 1 - D(T)/D(0):", soft, "Dyson:", dyson, "with T^7/2:", dyson2)
# the remainder is O(T^{9/2}): 3e-4 (T = 0.05) and 1.3e-3 (T = 0.1) relative
r.close("cubic FM: 1 - D(T)/D(0), T = 0.05 JS", soft[0], dyson2[0], rtol=1e-3, source="Dyson 1956 (+ T^7/2)")
r.close("cubic FM: 1 - D(T)/D(0), T = 0.1 JS", soft[1], dyson2[1], rtol=2e-3, source="Dyson 1956 (+ T^7/2)")

# ====================================================================== 2. four-magnon scattering
ETA = 0.2                                              # h / T: a small gap keeps n_q finite at q -> 0 in 2D


def continuum_rate(x, eta=ETA, ymax=6.5, nr=pick(160, 40), nt=pick(64, 16), nphi=pick(2048, 256)):
    """(pi/2) int d^2y (x.y)^2 <B>_circle: the Born rate in units T^3 / (4 pi^3 S^2 D^2) (energies in T, momenta
    in sqrt(T/D)), Dyson vertex, eps = y^2 + eta."""
    n = lambda e: 1.0 / np.expm1(np.minimum(e, 700.0))
    th = (np.arange(nt) + 0.5) * 2 * pi / nt
    ph = (np.arange(nphi) + 0.5) * 2 * pi / nphi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    tot = 0.0
    dr = ymax / nr
    for y in (np.arange(nr) + 0.5) * dr:
        yx, yy = y * np.cos(TH), y * np.sin(TH)
        Px, Py = x + yx, yy                                         # total momentum
        rad = 0.5 * np.hypot(x - yx, yy)                            # |k - q| / 2
        kx, ky = 0.5 * Px + rad * np.cos(PH), 0.5 * Py + rad * np.sin(PH)
        qx, qy = Px - kx, Py - ky
        nq, nk, nq2 = n(y * y + eta), n(kx * kx + ky * ky + eta), n(qx * qx + qy * qy + eta)
        B = nq * (1 + nk + nq2) - nk * nq2
        tot += np.sum((x * yx) ** 2 * B) * y * dr
    return 0.5 * pi * tot * (2 * pi / nt) / nphi


def asymptote(x, eta=ETA):
    return 0.25 * pi ** 2 * x ** 2 * spence(1 - np.exp(-eta))     # Li_2(e^{-eta}) = spence(1 - e^{-eta})


fm2 = MI.FerromagnetQuartic.square(S=1.0, J=1.0)
T4 = 0.01
fm2.h = ETA * T4
xs_lat = [0.5, 1.0, 2.0]
lat_rate, cont_lat = [], []
for x in xs_lat:
    s = np.sqrt(T4)
    rate = fm2.relaxation_rate(np.array([x * s, 0.0]), T4, MI.Patch.square((0, 0), 6 * s, pick(48, 12)),
                               MI.Patch.square((0, 0), (np.sqrt(x * x + 36) + 0.5) * s, pick(160, 40)))
    lat_rate.append(rate * 4 * pi ** 3 / T4 ** 3)
    cont_lat.append(continuum_rate(x))
    say(f"four magnons x = {x}: lattice {lat_rate[-1]:.5f}, continuum {cont_lat[-1]:.5f}")
# lattice corrections O(T) (k^4 terms of eps and V): 0.1-0.3 % at T = 0.01 J S, doubling at T = 0.02
for x, a, b in zip(xs_lat, lat_rate, cont_lat):
    r.close(f"FM four-magnon rate, lattice vs continuum, eps_k/T = {x * x + ETA:.2f}", a, b, rtol=5e-3,
            source="Dyson vertex, Born")
xs_big = np.array([8.0, 16.0, 32.0])
ratio_big = np.array([continuum_rate(x) / asymptote(x) for x in xs_big])
coef = np.polyfit(1 / xs_big, ratio_big, 2)                         # ratio = a + b/x + c/x^2
say("continuum / asymptote at x = 8, 16, 32:", ratio_big, "extrapolated:", coef[-1])
r.close("FM four-magnon rate, eps_k >> T: continuum / closed form (x -> inf)", coef[-1], 1.0, rtol=5e-3,
        source="k^2 T^2 Li_2 / 16 pi S^2 D")
xs_plot = np.linspace(0.25, 6.0, pick(24, 3))
cont_plot = np.array([continuum_rate(x) for x in xs_plot])

# ====================================================================== 3. triangular AFM, three-magnon decay
tr = MI.TriangularAFM(S=0.5, J=1.0)
c6, c12 = tr.lswt_constants(pick(600, 60)), tr.lswt_constants(pick(1200, 120))
for key, ref in (("c0", 1.5747334), ("c1", -0.1042539), ("c2", 0.3444458), ("dS", 0.2613032)):
    r.close(f"triangular LSWT constant {key} (Richardson N = 600, 1200)", 2 * c12[key] - c6[key], ref, atol=2e-5,
            source="CZ App. A")
kk, qq = np.random.default_rng(7).uniform(-4, 4, (2, 200, 2))
M2 = np.abs(tr.decay_vertex(qq, kk - qq, kk)) ** 2
r.close("cubic vertex: max |M|^2 / (27/2 J^2 S G1^2) - 1",
        float(np.max(np.abs(M2 / (13.5 * tr.S * tr.cz_vertex(qq, kk - qq, kk) ** 2) - 1))), 0.0, atol=1e-10,
        source="CZ Eq. (22)")

with open(os.path.join(HERE, "cz2009_digitized.csv")) as fh:
    rows = [ln.strip().split(",") for ln in fh if ln.strip() and not ln.startswith("#")][1:]
dig = {"path": np.array([p for p, _, _ in rows]), "x": np.array([float(x) for _, x, _ in rows]),
       "gamma": np.array([float(v) for _, _, v in rows])}
Mpt = np.array([pi, pi / np.sqrt(3)])


def kpoint(path, x):
    return np.array([pi * x, 0.0]) if path in ("GK", "G0", "KG") else x * Mpt


def gamma_line(path, xs, n=pick(1200, 120)):
    return np.array([tr.decay_rate(kpoint(path, x), n=n) for x in xs])


# Gamma-K and M-Gamma lines: CZ Fig. 7 (left).  Singular points (log peaks, continuum edges) are skipped: within
# +-0.02 of them the curve is not resolved by either calculation.
lines = {}
for path, sing in (("GK", [0.5472, 0.6080]), ("MG", [0.5517, 0.5655])):
    sel = dig["path"] == path
    xd, gd = dig["x"][sel], dig["gamma"][sel]
    xs = np.linspace(0.05, xd.max() - 0.02, pick(40, 6))
    ours = gamma_line(path, xs)
    ref = np.interp(xs, xd, gd)
    ok = (ref > 0.01) & np.all(np.abs(xs[:, None] - np.array(sing)[None]) > 0.02, axis=1)
    dev = np.abs(ours - ref)[ok] / ref[ok]
    lines[path] = (xs, ours, xd, gd)
    say(f"{path}: x, ours, CZ, rel. dev\n" + "\n".join(f"   {a:.4f} {b:.5f} {c:.5f} {'' if not o else f'{abs(b - c) / c:.4f}'}"
                                                     for a, b, c, o in zip(xs, ours, ref, ok)))
    r.close(f"Gamma_k on {path[0]}-{path[1]}: median |ours - CZ| / CZ (Gamma > 0.01 J)", float(np.median(dev)), 0.0,
            atol=0.01, source="CZ Fig. 7")
    r.close(f"Gamma_k on {path[0]}-{path[1]}: max |ours - CZ| / CZ (Gamma > 0.01 J)", float(np.max(dev)), 0.0,
            atol=0.05, source="CZ Fig. 7")

# dots near Gamma (Fig. 5): patches around +-Q
sel = dig["path"] == "G0"
x0, g0 = dig["x"][sel][2::6], dig["gamma"][sel][2::6]
ours0 = np.array([tr.decay_rate(kpoint("G0", x), tr.small_k_patches(kpoint("G0", x), n=pick(400, 60))) for x in x0])
dev0 = np.abs(ours0 / g0 - 1)
say("near Gamma: x", x0, "ours", ours0, "CZ", g0)
r.close("Gamma_k near Gamma: max |ours - CZ| / CZ (Fig. 5 dots)", float(np.max(dev0)), 0.0, atol=0.06,
        source="CZ Fig. 5")
small = [tr.decay_rate(np.array([kx, 0.0]), tr.small_k_patches(np.array([kx, 0.0]), n=pick(400, 60))) / kx ** 2
         for kx in (0.02, 0.04)]
say(f"Gamma_k / k^2 at k = 0.02, 0.04: {small}  (CZ Eq. (63) prints 0.789 J; their Fig. 5 dots give ~0.08 J)")
r.close("Gamma_k ~ k^2 as k -> 0: (Gamma/k^2)(0.04) / (Gamma/k^2)(0.02)", small[1] / small[0], 1.0, rtol=0.01,
        source="CZ Sec. IV.A")

kd, ed, E2 = tr.decay_map(pick(120, 30))
frac = float(np.mean(E2 < ed - 1e-9))
r.true("M point stable, 0.2 pi on Gamma-K decays", tr.threshold(Mpt, N=pick(300, 60)) <= 1e-12 < tr.threshold([0.2 * pi, 0.0]),
       f"decay region: {frac:.2f} of the zone", source="CZ Sec. V")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 2, figsize=(9.4, 7.4))

a = ax[0, 0]
Tf = np.linspace(0, 0.42, 100)
a.plot(T_fm, soft * 1e3, "o", color=COLOR["spin"], ms=4, label="cubic FM, Hartree-Fock")
a.plot(Tf, pi * zeta(2.5) * (Tf / (4 * pi)) ** 2.5 * 1e3, "--", color=MUTED, lw=1, label=r"Dyson $T^{5/2}$")
a.plot(Tf, (pi * zeta(2.5) * (Tf / (4 * pi)) ** 2.5 + gamma(3.5) * zeta(3.5) * Tf ** 3.5 / (192 * pi ** 2)) * 1e3,
       ":", color=INK, lw=1, label=r"$+\,T^{7/2}$")
a.plot(T_afm, -dZ * 1e3, "s", color=COLOR["heat"], ms=4, label=r"square AFM, $Z_c(0)-Z_c(T)$")
Ta = np.linspace(0, 0.21, 80)
a.plot(Ta, (sqrt2 * zeta(3) / (pi * S)) * (Ta / (2 * sqrt2 * S * Z0)) ** 3 * 1e3, "--", color=MUTED, lw=1)
a.set_xlabel(r"$k_BT/JS$ (FM), $k_BT/J$ (AFM)"); a.set_ylabel(r"softening $(10^{-3})$")
a.legend(frameon=False, fontsize=7)
a.set_title(rf"(a) Hartree–Fock: $Z_c(0) = {hf.factors[0]:.6f}$", fontsize=10)

a = ax[0, 1]
a.plot(xs_plot ** 2 + ETA, cont_plot, color=COLOR["spin"], lw=1.4, label="continuum Born integral")
a.plot(np.array(xs_lat) ** 2 + ETA, lat_rate, "o", color=COLOR["spin"], ms=5, mfc="white", label="lattice")
a.plot(xs_plot ** 2 + ETA, asymptote(xs_plot), "--", color=MUTED, lw=1, label=r"$\epsilon_k \gg T$ closed form")
a.set_xlabel(r"$\epsilon_k / k_BT$"); a.set_ylabel(r"$4\pi^3 S^2D^2 / \tau_k T^3$")
a.legend(frameon=False, fontsize=7)
a.set_title("(b) four-magnon rate, square-lattice FM", fontsize=10)

a = ax[1, 0]
xs, ours, xd, gd = lines["GK"]
xs2, ours2, xd2, gd2 = lines["MG"]
Lgk, Lmg, gap = 4 * pi / 3, np.linalg.norm(Mpt), 0.3
xm = lambda t: Lgk + gap + (1 - t) * Lmg                         # M - Gamma drawn after a gap, M at the left
a.plot(xd * pi, gd, color=MUTED, lw=2.5, alpha=0.6, label="CZ 2009, Fig. 7")
a.plot(xm(xd2), gd2, color=MUTED, lw=2.5, alpha=0.6)
a.plot(xs * pi, ours, color=COLOR["spin"], lw=1.2, label="Qinetic")
a.plot(xm(xs2), ours2, color=COLOR["spin"], lw=1.2)
a.set_xticks([0, Lgk, xm(1.0), xm(0.0)], [r"$\Gamma$", "K", "M", r"$\Gamma$"])
a.set_ylabel(r"$\Gamma_k / J$"); a.legend(frameon=False, fontsize=7)
a.set_title(r"(c) three-magnon decay, triangular AFM, $S = 1/2$", fontsize=10)

a = ax[1, 1]
kf = MI.wigner_seitz_fold(kd.reshape(-1, 2), tr.b)
dec = (E2 < ed - 1e-9).ravel()
a.scatter(kf[~dec, 0], kf[~dec, 1], s=3, color=MUTED, alpha=0.4, lw=0)
a.scatter(kf[dec, 0], kf[dec, 1], s=3, color=COLOR["spin"], lw=0)
hexk = np.array([[4 * pi / 3 * np.cos(t), 4 * pi / 3 * np.sin(t)] for t in np.arange(7) * pi / 3])
a.plot(hexk[:, 0], hexk[:, 1], color=INK, lw=0.8)
a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
a.set_title("(d) decay region (blue): $\\epsilon_k > \\min_q(\\epsilon_q + \\epsilon_{k-q})$", fontsize=10)
fig.tight_layout()
save_figure(fig, "tutorial_39_magnon_interactions", out)
say("done")
r.finish()
