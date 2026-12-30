"""Tutorial 61: half-quantized thermal Hall effect of the matter Majoranas of Kitaev's honeycomb model (flux-free
sector; A. Kitaev, Ann. Phys. 321, 2 (2006)).  qinetic.models.kitaev_honeycomb, qinetic.engines.responses.  Checks:
  * the model's Bloch Hamiltonian against h(k) written out (Kitaev's f(k) and Delta(k));
  * the Majorana gap at K, 6 sqrt3 |kappa| (Kitaev 2006), and the minimum of eps(k) over a fine patch around K;
  * the Chern number of the lower Majorana band (Kubo formula written here, independent of Qinetic);
  * kappa_xy / T at T << gap against the plateau (nu/2)(pi/6) k_B^2/hbar (Kitaev 2006, Sec. 9);
  * kappa_xy(T) / T at every T against the free-fermion formula (L. Smrcka and P. Streda, J. Phys. C 10, 2153
    (1977); T. Qin, Q. Niu and J. Shi, PRL 107, 236601 (2011)), written here with Majorana weight 1/2:
        kappa_xy / T = -(1 / 4 pi T^2) int de e^2 (-df/de) N(e),   N(e) = (1/2pi) sum_n int d^2k Omega_n theta(e - E_n);
  * the measured plateau of alpha-RuCl3, kappa_xy^2D / T = (1/2)(pi/6) k_B^2/hbar within 3 % (Y. Kasahara et al.,
    Nature 559, 227 (2018), main text: 4.5 T < mu0 H_perp < 4.8-5.0 T, 3.7-5.6 K, layer distance d = 5.72 A).
Sign: Qinetic's semiclassical convention (tutorial 18): kappa_xy / T = -nu (pi/12) for a lower band of Chern number
nu.  Writes docs/images/tutorial_61_kitaev_majorana_thermal_hall.png."""
import os
import sys
import time

import numpy as np
from scipy.special import spence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import responses as RS                     # noqa: E402
from qinetic.engines.kinetic import QKTGrid                     # noqa: E402
from qinetic.models import kitaev_honeycomb as KH               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_61")
cfg = inputs(HERE)["kitaev"]
t0 = time.time()
r = Report("Tutorial 61: Kitaev honeycomb Majoranas, half-quantized thermal Hall conductivity")
J, kappas, N, Ts = cfg["J"], cfg["kappas"], cfg["N"], np.array(cfg["temperatures"], float)
Tp = cfg["T_plateau"]
UNIT = np.pi / 6                                    # thermal Hall quantum (pi/6) k_B^2/hbar per layer

# ------------------------------------------------------------------ independent pieces (written here)
SQ3 = np.sqrt(3.0)
a1, a2 = np.array([SQ3, 0.0]), np.array([SQ3 / 2, 1.5])
b1 = 2 * np.pi * np.array([1 / SQ3, -1 / 3]); b2 = 2 * np.pi * np.array([0.0, 2 / 3])
BZ = abs(b1[0] * b2[1] - b1[1] * b2[0])
NN = [(0, 0), (-1, 1), (0, 1)]                      # z, x, y bonds A -> B(R)
NNN = [((1, 0), 1.0), ((0, 1), -1.0), ((-1, 1), 1.0)]


def h_and_derivatives(k, kap):
    """h(k) = [[D, i f], [-i f*, -D]] (Kitaev), and dh/dk_x, dh/dk_y analytically."""
    Rs = [n1 * a1 + n2 * a2 for n1, n2 in NN]
    f = 2 * J * sum(np.exp(1j * k @ R) for R in Rs)
    df = [2 * J * sum(1j * R[a] * np.exp(1j * k @ R) for R in Rs) for a in (0, 1)]
    ms = [(n1 * a1 + n2 * a2, s) for (n1, n2), s in NNN]
    D = 4 * kap * sum(s * np.sin(k @ m) for m, s in ms)
    dD = [4 * kap * sum(s * m[a] * np.cos(k @ m) for m, s in ms) for a in (0, 1)]

    def mat(d, ff):
        h = np.zeros(k.shape[:-1] + (2, 2), complex)
        h[..., 0, 0], h[..., 1, 1], h[..., 0, 1] = d, -d, 1j * ff
        h[..., 1, 0] = np.conj(1j * ff)
        return h
    return mat(D, f), [mat(dD[a], df[a]) for a in (0, 1)]


def berry_states(kap, n):
    """Energies E_n(k) and Kubo Berry curvature Omega_n(k) (Xiao, Chang and Niu, RMP 82, 1959 (2010)) on an n x n
    grid of the zone; Omega_lower = -2 Im <0|h_x|1><1|h_y|0> / (E_0 - E_1)^2, Omega_upper = -Omega_lower."""
    u = (np.arange(n) + 0.37) / n
    k = (u[:, None, None] * b1 + u[None, :, None] * b2).reshape(-1, 2)
    h, dh = h_and_derivatives(k, kap)
    E, U = np.linalg.eigh(h)
    m = [np.einsum("ki,kij,kj->k", U[:, :, 0].conj(), dh[a], U[:, :, 1]) for a in (0, 1)]
    mm = [np.einsum("ki,kij,kj->k", U[:, :, 1].conj(), dh[a], U[:, :, 0]) for a in (0, 1)]
    Om0 = -2 * np.imag(m[0] * mm[1]) / (E[:, 0] - E[:, 1]) ** 2
    return E, np.stack([Om0, -Om0], 1), BZ / n ** 2


def G(E, T):
    """int_E^inf e^2 (-df/de) de = E^2 f(E) + 2 T^2 [x ln(1 + e^-x) - Li2(-e^-x)], x = E/T (integration by parts)."""
    E = np.asarray(E, float)
    a = np.abs(E)
    x = a / T
    f = 0.5 * (1 - np.tanh(0.5 * x))
    l1 = np.log1p(np.exp(-x))
    li2 = spence(1 + np.exp(-x))                     # Li2(w) = spence(1 - w), w = -e^-x
    up = a ** 2 * f + 2 * T ** 2 * (x * l1 - li2)    # G(|E|)
    # -df/de is even: G(E) = pi^2 T^2 / 3 - G(-E) for E < 0 (no overflow)
    return np.where(E >= 0, up, np.pi ** 2 * T ** 2 / 3 - up)


def streda_kxy_over_T(E, Om, dA, T):
    """Majorana thermal Hall coefficient per layer, kappa_xy / T = -(1 / 4 pi T^2) (1/2pi) sum Omega dA G(E)."""
    return -float(np.sum(Om * dA * G(E, T))) / (2 * np.pi) / (4 * np.pi * T ** 2)


# ------------------------------------------------------------------ 1. model and gap
rng = np.random.default_rng(61)
kr = rng.uniform(-4, 4, (50, 2))
for kap in kappas:
    m = KH.kitaev_majorana_model(J, kap)
    dev = np.max(np.abs(m.H(kr) - h_and_derivatives(kr, kap)[0]))
    r.close(f"kappa = {kap:g}: |H_model(k) - h(k)| over 50 random k", dev, 0.0, atol=1e-12,
            source="Kitaev 2006, f(k) and Delta(k)")
kap = kappas[-1]
m = KH.kitaev_majorana_model(J, kap)
epsK = float(np.max(np.linalg.eigvalsh(m.H(KH.K_POINT[None]))))
r.close(f"kappa = {kap:g}: eps(K) / 6 sqrt3 kappa", epsK / KH.majorana_gap(kap), 1.0, rtol=1e-12,
        source="Majorana gap at K, Kitaev 2006")
gaps = []
for kp in np.linspace(0.005, 0.15, 30):
    q = KH.K_POINT + 0.2 * (np.mgrid[-1:1:101j, -1:1:101j].reshape(2, -1).T)
    gaps.append(float(np.min(np.abs(np.linalg.eigvalsh(KH.kitaev_majorana_model(J, kp).H(q))))))
gaps = np.array(gaps)
r.close("min eps(k) near K / 6 sqrt3 kappa, kappa = 0.005 ... 0.15 (max deviation)",
        float(np.max(np.abs(gaps / KH.majorana_gap(np.linspace(0.005, 0.15, 30)) - 1))), 0.0, atol=1e-9,
        source="the minimum sits at K for small kappa")

# ------------------------------------------------------------------ 2. Chern numbers and kappa_xy(T)
res = {}
for kap in kappas:
    E, Om, dA = berry_states(kap, N)
    C = float(np.sum(Om[:, 0]) * dA / (2 * np.pi))
    nu = round(C)
    r.close(f"kappa = {kap:g}: Chern number of the lower Majorana band (Kubo, here)", C, nu, atol=2e-3,
            source="integer, nu = +-1")
    g = QKTGrid(KH.kitaev_majorana_model(J, kap), N=N)
    A = g.cell_area
    ours = np.array([RS.linear(g, T, "heat", "gradient")["hall"] / (A * T) for T in Ts])
    ind = np.array([streda_kxy_over_T(E, Om, dA, T) for T in Ts])
    res[kap] = dict(nu=nu, ours=ours, ind=ind)
    kp_ = RS.linear(g, Tp, "heat", "gradient")["hall"] / (A * Tp)
    r.close(f"kappa = {kap:g}: kappa_xy/T at T = {Tp:g} J, units (pi/6) k_B^2/hbar", kp_ / UNIT,
            -0.5 * nu, rtol=2e-3, source="-(nu/2): half-quantized, Kitaev 2006")
    sel = Ts >= 0.02
    r.close(f"kappa = {kap:g}: kappa_xy/T, Qinetic / free-fermion formula, max deviation for T >= 0.02 J",
            float(np.max(np.abs(ours[sel] / ind[sel] - 1))), 0.0, atol=5e-3,
            source="Smrcka-Streda / Qin-Niu-Shi, Majorana weight 1/2")
    # temperature at which the plateau is lost by 5 %: compared with the gap
    q = np.abs(ours / (0.5 * nu * UNIT))
    i5 = np.argmax(q < 0.95) if np.any(q < 0.95) else len(Ts) - 1
    res[kap]["T5"] = Ts[i5]
    print(f"kappa = {kap:g}: gap {KH.majorana_gap(kap):.4f} J, plateau lost by 5 % at T ~ {Ts[i5]:g} J "
          f"(T / gap = {Ts[i5] / KH.majorana_gap(kap):.2f})")

# ------------------------------------------------------------------ 3. experiment: alpha-RuCl3 (Kasahara et al. 2018)
kap = kappas[-1]
gk = QKTGrid(KH.kitaev_majorana_model(J, kap), N=N)
plat = abs(RS.linear(gk, Tp, "heat", "gradient")["hall"]) / (gk.cell_area * Tp)
r.close("plateau kappa_xy^2D / T in units of (pi/6) k_B^2/hbar vs alpha-RuCl3", plat / UNIT, 0.5, rtol=0.03,
        source="Kasahara et al., Nature 559, 227 (2018): 1/2 within 3 %")
si = float(KH.kappa_xy_si(plat))
r.true("bulk kappa_xy / T of stacked layers, d = 5.72 A (W K^-2 m^-1)", si > 0, detail=f"{si:.4g}",
       source="Kasahara: kappa_xy^2D = kappa_xy d")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.4))
ax = axs[0]
K, M = KH.K_POINT, np.array([np.pi / SQ3, np.pi / 3])
path = [np.zeros(2), K, M, np.zeros(2)]
ks, xs, x0 = [], [], 0.0
for p, q in zip(path[:-1], path[1:]):
    t = np.linspace(0, 1, 120)[:, None]
    seg = p + t * (q - p)
    ks.append(seg); xs.append(x0 + t[:, 0] * np.linalg.norm(q - p)); x0 += np.linalg.norm(q - p)
ks, xs = np.vstack(ks), np.concatenate(xs)
for kp, ls, c in ((0.0, "--", MUTED), (kappas[-1], "-", COLOR["heat"])):
    e = np.linalg.eigvalsh(KH.kitaev_majorana_model(J, kp).H(ks))
    ax.plot(xs, e[:, 1], ls, color=c, lw=1.2, label=rf"$\kappa$ = {kp:g} J")
    ax.plot(xs, e[:, 0], ls, color=c, lw=1.2)
ax.set_xticks([0, np.linalg.norm(K), np.linalg.norm(K) + np.linalg.norm(M - K), x0])
ax.set_xticklabels([r"$\Gamma$", "K", "M", r"$\Gamma$"]); ax.set_ylabel(r"$\pm\varepsilon(\mathbf{k})$ (J)")
ax.set_title("(a) Majorana bands", fontsize=9); ax.legend(fontsize=7)
ax = axs[1]
shades = [COLOR["heat"], COLOR["spin"], COLOR["light"]]
for (kp, d), c in zip(res.items(), shades):
    ax.plot(Ts, np.abs(d["ours"]) / UNIT, "o-", color=c, ms=3, lw=1.1, label=rf"$\kappa$ = {kp:g} J")
    ax.plot(Ts, np.abs(d["ind"]) / UNIT, ":", color=INK, lw=0.8)
ax.axhline(0.5, color=MUTED, lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xlabel(r"$k_BT$ (J)")
ax.set_ylabel(r"$|\kappa_{xy}|/T$  [$(\pi/6)k_B^2/\hbar$ per layer]")
ax.set_title("(b) thermal Hall; dotted: free-fermion formula", fontsize=9); ax.legend(fontsize=7)
ax = axs[2]
kk = np.linspace(0.005, 0.15, 30)
ax.plot(kk, 6 * SQ3 * kk, "-", color=MUTED, lw=1.0, label=r"$6\sqrt{3}\,|\kappa|$")
ax.plot(kk, gaps, "o", color=COLOR["heat"], ms=3, label=r"min $\varepsilon(\mathbf{k})$")
ax.set_xlabel(r"$\kappa$ (J)"); ax.set_ylabel("Majorana gap (J)")
ax.set_title("(c) gap", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_61_kitaev_majorana_thermal_hall", out)
r.finish()
