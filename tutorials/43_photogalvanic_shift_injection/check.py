"""Tutorial 43: shift and injection photocurrents of fermions (engines.photogalvanic).  Checks:
  * Rice-Mele chain (input.toml): the shift conductivity sigma^{xxx}(w) of the package (sum over states with the
    tight-binding sum rule for r_{nm;a}) against the two-band geometric closed form written here,
        sigma^{xxx}(w) = (pi q^3 / 4) int dk/2pi  d^.(d^' x d^'') delta(2|d| - w),
    which for d = (2t cos k/2, -2 delta sin k/2, Delta) is d.(d' x d'')/|d|^3 = -t delta Delta / (2 |d|^3) and, with the
    delta function done exactly,  sigma^{xxx}(w) = -q^3 t delta Delta / [4 w^2 (t^2 - delta^2) |sin k_w|],
    cos k_w = (w^2/4 - 2(t^2 + delta^2) - Delta^2) / (2 (t^2 - delta^2));  odd in delta and in Delta;
  * the frequency sum rule int dw sigma(w) = the delta-free Brillouin-zone integral;
  * gauge invariance: the sum rule for r_{nm;a} against finite differences in a parallel-transport gauge (two and
    three bands), and random U(1) phases of the eigenvectors;
  * gapped graphene: the C3v pattern sigma^{yyy} = -sigma^{yxx} = -sigma^{xxy} (mirror x -> -x kills the rest), odd in
    the staggered potential (cf. the shift current of hBN-like monolayers, Cook et al., Nat. Commun. 8, 14176 (2017));
  * Weyl semimetal: the trace of the circular photogalvanic tensor, frequency averaged over a window inside the
    Pauli-allowed range, against the quantum i pi q^3 C / h^2 = i q^3 C / (4 pi) of de Juan, Grushin, Morimoto and
    Moore, Nat. Commun. 8, 15995 (2017), Eq. (1); C from the Jacobian of d(k) at the node.
Conventions (engines/photogalvanic.py): E(t) = E e^{-iwt} + c.c., J^a = 2 sigma^{abc} Re E^b E^c*, dJ^a/dt =
eta^{abc} E^b E^c*, beta_ij = (1/2) eps_jbc eta^{ibc}; hbar = e = 1, q = +1."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style, pick  # noqa: E402

from qinetic.engines import photogalvanic as PG                # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_43")
cfg = inputs(HERE)
r = Report("Tutorial 43: shift and injection photocurrents (Sipe-Shkrebtii; de Juan et al. 2017)")

# ------------------------------------------------------------------ 1. Rice-Mele: closed form
De = cfg["onsite"][0]["eps"]
tin, tout = cfg["hopping"][0]["bonds"][0][4], cfg["hopping"][0]["bonds"][1][4]
t, dl = (tin + tout) / 2, (tin - tout) / 2
rm = PG.BlochTable.from_model(C.model_from_config(cfg))
N, broad = pick(4000, 800), 0.03
w = np.linspace(1.0, 4.8, pick(191, 39))
res = PG.shift_current(rm, w, N=(N, 1), shift=0.5, broadening=broad, components=["xxx"])
sig = res["sigma"]["xxx"]

k = 2 * np.pi * (np.arange(N) + 0.5) / N
dmod = lambda kk: np.sqrt(2 * (t ** 2 + dl ** 2) + De ** 2 + 2 * (t ** 2 - dl ** 2) * np.cos(kk))
g = -t * dl * De / 2 / dmod(k) ** 3                           # d.(d' x d'') / |d|^3
closed_broad = np.array([np.sum(g * np.exp(-0.5 * ((2 * dmod(k) - om) / broad) ** 2)) for om in w]) \
    / (np.sqrt(2 * np.pi) * broad) * (2 * np.pi / N) / 8


def closed_exact(om):
    c = (om ** 2 / 4 - 2 * (t ** 2 + dl ** 2) - De ** 2) / (2 * (t ** 2 - dl ** 2))
    return np.where(np.abs(c) < 1, -t * dl * De / (4 * om ** 2 * (t ** 2 - dl ** 2) *
                                                   np.sqrt(np.clip(1 - c ** 2, 1e-300, None))), 0.0)


scale = np.max(np.abs(closed_broad))
r.close("Rice-Mele sigma^xxx(w): package vs geometric closed form, max dev. / max",
        np.max(np.abs(sig - closed_broad)) / scale, 0.0, atol=1e-9, source="same broadening, 191 frequencies")
wmin, wmax = 2 * np.sqrt(4 * dl ** 2 + De ** 2), 2 * np.sqrt(4 * t ** 2 + De ** 2)
w_in = np.array([2.0, 2.8, 3.6])
fine = PG.shift_current(rm, w_in, N=(pick(40000, 4000), 1), shift=0.5, broadening=0.002, components=["xxx"])["sigma"]["xxx"]
r.close("Rice-Mele sigma^xxx at w = 2.0, 2.8, 3.6 (narrow broadening 0.002) vs exact delta, max rel. dev.",
        np.max(np.abs(fine / closed_exact(w_in) - 1)), 0.0, atol=1e-4,
        source=f"{', '.join(f'{x:.5f}' for x in closed_exact(w_in))}; O(broadening^2) curvature")
sign_flip = {}
for name, c2 in (("delta", dict(tin=tout, tout=tin)), ("Delta", dict(De=-De))):
    cc = copy.deepcopy(cfg)
    if "De" in c2:
        cc["onsite"][0]["eps"], cc["onsite"][1]["eps"] = -De, De
    else:
        cc["hopping"][0]["bonds"][0][4], cc["hopping"][0]["bonds"][1][4] = tout, tin
    s2 = PG.shift_current(PG.BlochTable.from_model(C.model_from_config(cc)), w, N=(N, 1), shift=0.5,
                          broadening=broad, components=["xxx"])["sigma"]["xxx"]
    r.close(f"Rice-Mele: sigma(-{name}) + sigma({name}), max / max", np.max(np.abs(s2 + sig)) / scale, 0.0,
            atol=1e-10, source=f"odd in {name}")
trap = getattr(np, "trapezoid", None) or np.trapz
wsr = np.linspace(0.0, 6.0, pick(3001, 601))
rs = PG.shift_current(rm, wsr, N=(N, 1), shift=0.5, broadening=broad, components=["xxx"])
r.close("sum rule: int dw sigma^xxx(w) / delta-free integral", trap(rs["sigma"]["xxx"], wsr) / rs["integrated"]["xxx"],
        1.0, rtol=1e-8, source=f"{rs['integrated']['xxx']:+.6f}")

# ------------------------------------------------------------------ 2. gauge invariance
lieb = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "lieb"},
        "onsite": [{"site": 0, "eps": 0.4}, {"site": 1, "eps": -0.3}, {"site": 2, "eps": 0.1}],
        "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 0, -0.8], [0, 2, 0, 0, -1.0], [0, 2, 0, -1, -0.7],
                               [1, 2, 0, 0, -0.3]]}]}
for name, tb in (("Rice-Mele (2 bands)", rm), ("Lieb lattice (3 bands)", PG.BlochTable.from_model(
        C.model_from_config(lieb), charge=1.0))):
    dev, big = 0.0, 0.0
    for kk in ([0.37, 0.0], [2.1, 0.0]) if tb is rm else ([0.31, -0.72], [1.4, 0.9]):
        rd = PG.covariant_r(PG.band_quantities(tb, np.array([kk])))[:, :, 0]
        off = ~np.eye(tb.n, dtype=bool)
        for a in ((0,) if tb is rm else (0, 1)):
            fd = PG.covariant_r_fd(tb, kk, a)
            for b in ((0,) if tb is rm else (0, 1)):
                dev = max(dev, np.max(np.abs(rd[a, b][off] - fd[b][off]))); big = max(big, np.max(np.abs(rd[a, b][off])))
    r.close(f"{name}: r^b_(nm;a) sum rule vs finite differences, max dev. / max", dev / big, 0.0, atol=1e-6,
            source="parallel-transport gauge, h = 1e-5")
tb = PG.BlochTable.from_model(C.model_from_config(lieb), charge=1.0)
bq = PG.band_quantities(tb, np.array([[0.4, 0.9]]))
ph = np.exp(1j * (np.array([0.3, 2.1, -1.2])[None, :] - np.array([0.3, 2.1, -1.2])[:, None]))
bq2 = dict(bq, v=bq["v"] * ph, w=bq["w"] * ph, r=bq["r"] * ph)
r1, r2 = PG.covariant_r(bq), PG.covariant_r(bq2)
gdev = max(np.max(np.abs(np.swapaxes(bq["r"][b], -1, -2) * r1[a, b] - np.swapaxes(bq2["r"][b], -1, -2) * r2[a, b]))
           for a in (0, 1) for b in (0, 1))
r.close("Lieb lattice: r^b_mn r^c_(nm;a) under random eigenvector phases, max change", gdev, 0.0, atol=1e-12,
        source="gauge invariant")

# ------------------------------------------------------------------ 3. gapped graphene: C3v
def graphene(De):
    c = {"model": {"hamiltonian": "quadratic", "statistics": "fermi"}, "lattice": {"type": "honeycomb"},
         "onsite": [{"site": 0, "eps": De}, {"site": 1, "eps": -De}],
         "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]}],
         "charges": {"charge": [1, 1]}}
    return PG.BlochTable.from_model(C.model_from_config(c))


wg = np.linspace(0.6, 6.5, pick(119, 31))
gg = PG.shift_current(graphene(0.5), wg, N=pick(120, 40), broadening=0.06)
s = gg["sigma"]
big = np.max(np.abs(s["yyy"]))
r.close("gapped graphene: max |sigma^xxx, xyy, yxy, yyx| / max |sigma^yyy|",
        max(np.max(np.abs(s[c])) for c in ("xxx", "xyy", "yxy", "yyx")) / big, 0.0, atol=1e-10,
        source="mirror x -> -x")
r.close("gapped graphene: max |sigma^yxx + sigma^yyy|, |sigma^xxy + sigma^yyy| / max",
        max(np.max(np.abs(s["yxx"] + s["yyy"])), np.max(np.abs(s["xxy"] + s["yyy"]))) / big, 0.0, atol=1e-10,
        source="C3")
s2 = PG.shift_current(graphene(-0.5), wg, N=pick(120, 40), broadening=0.06, components=["yyy"])["sigma"]["yyy"]
r.close("gapped graphene: sigma^yyy(-Delta) + sigma^yyy(Delta), max / max", np.max(np.abs(s2 + s["yyy"])) / big, 0.0,
        atol=1e-10, source="odd in the staggered potential")
r.true("gapped graphene: no absorption below the gap 2 Delta = 1",
       np.max(np.abs(s["yyy"][wg < 1 - 6 * 0.06])) < 1e-8 * big, source="Pauli")


# ------------------------------------------------------------------ 4. Weyl semimetal: quantized CPGE
lam = 0.5


def weyl(lam):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]) + 0j
    H = {(0, 0, 0): 2 * sz, (0, 0, 1): sz / 2 + lam * np.eye(2) / 2j, (0, 0, -1): sz / 2 - lam * np.eye(2) / 2j}
    for e, sg in (((1, 0, 0), sx), ((0, 1, 0), sy)):
        H[e] = sg / 2j - sz / 2; H[tuple(-x for x in e)] = -sg / 2j - sz / 2
    return PG.BlochTable(H, np.eye(3), np.zeros((2, 3)))


# d(k) = (sin kx, sin ky, 2 - cos kx - cos ky + cos kz): Jacobian at (0, 0, pi/2) = diag(1, 1, -1) -> C = -1 (lower
# band), energy +lam; the partner at kz = -pi/2 (C = +1) sits at -lam and is Pauli blocked for w < 4 lam.
Jac = np.diag([1.0, 1.0, -np.sin(np.pi / 2)])
Cnode = int(np.sign(np.linalg.det(Jac)))
wy = weyl(lam)
q = PG.cpge_quantum(1.0, Cnode)
box = PG.injection_current(wy, [0.8], mu=lam, N=pick(56, 20), shift=0.5, box=([0, 0, np.pi / 2], 1.0), broadening=0.1)
r.close("Weyl node: Im tr beta, window w0 = 0.8 +- 0.1, box around the node", box["trace"][0].imag, q.imag, rtol=1e-3,
        source=f"q^3 C / 4 pi, C = {Cnode} (de Juan et al. Eq. 1)")
wz = np.linspace(0.2, 3.0, pick(29, 8))
full = PG.injection_current(wy, wz, mu=lam, N=pick(128, 24), shift=0.5, broadening=0.1)
i08 = int(np.argmin(np.abs(wz - 0.8)))
r.close("Weyl semimetal, whole zone (N = 128^3): Im tr beta at w0 = 0.8", full["trace"][i08].imag, q.imag, rtol=1e-3,
        source="only the node at +lam is active")
r.close("Weyl semimetal: Re tr beta at w0 = 0.8 / |quantum|", full["trace"][i08].real / abs(q), 0.0, atol=1e-6,
        source="tr beta is imaginary")
r.true("Weyl semimetal: both nodes active (w >> 4 lam = 2) -> tr beta -> 0",
       abs(full["trace"][-1]) < 0.1 * abs(q), f"Im tr beta(3.0) / |q| = {full['trace'][-1].imag / abs(q):+.3f}",
       source="C = -1 + 1")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
wf = np.linspace(1.0, 4.8, pick(800, 50))
ax[0].plot(wf, closed_exact(wf), color=MUTED, lw=1.0, label="closed form (exact δ)")
ax[0].plot(w, sig, color=COLOR["light"], lw=1.4, label=f"Qinetic (broadening {broad})")
ax[0].set_ylim(1.3 * np.min(sig), -0.5 * np.min(sig))
ax[0].set_xlabel(r"$\hbar\omega$ ($t$)"); ax[0].set_ylabel(r"$\sigma^{xxx}$ ($e^3/\hbar^2$)")
ax[0].set_title("Rice–Mele chain", fontsize=9); ax[0].legend(fontsize=7)
ax[1].plot(wg, s["yyy"], color=COLOR["light"], label=r"$\sigma^{yyy}$")
ax[1].plot(wg, s["yxx"], "--", color=INK, label=r"$\sigma^{yxx} = -\sigma^{yyy}$")
ax[1].axhline(0, color=MUTED, lw=0.6)
ax[1].set_xlabel(r"$\hbar\omega$ ($t$)")
ax[1].set_ylabel(r"$\sigma^{abc}$ ($e^3/\hbar^2$, per length)")
ax[1].set_title(r"gapped graphene, $\Delta = 0.5t$", fontsize=9); ax[1].legend(fontsize=7)
ax[2].plot(wz, full["trace"].imag * 4 * np.pi, "o-", color=COLOR["light"], ms=3, label="Qinetic")
ax[2].axhline(Cnode, color=MUTED, lw=1.0, ls="--", label=r"$C$ (quantized)")
ax[2].axvline(4 * lam, color=MUTED, lw=0.6, ls=":")
ax[2].set_xlabel(r"$\hbar\omega$ ($t$)"); ax[2].set_ylabel(r"$4\pi\,\mathrm{Im\,tr}\,\beta$ ($e^3/\hbar^2$)")
ax[2].set_title("Weyl semimetal, μ at one node", fontsize=9); ax[2].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_43_photogalvanic", out)
r.finish()
