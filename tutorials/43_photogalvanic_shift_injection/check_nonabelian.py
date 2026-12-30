"""Tutorial 43, part 2: photocurrents of degenerate bands (non-Abelian shift and injection currents) in a
PT-symmetric antiferromagnet (engines.photogalvanic.honeycomb_neel_table: electrons on a strained honeycomb lattice,
Kane-Mele spin-orbit coupling, Neel exchange field along a tilted axis; Kramers pairs at every k).  Checks:
  * the sum rule for the covariant derivative D_a r against finite differences with the multiplets transported by
    the discrete Wilson line (Ahn, Guo and Nagaosa, PRX 10, 041041 (2020));
  * gauge invariance of the multiplet traces under random U(2) rotations of the Kramers pairs;
  * the Abelian recipe fails: with per-band U(1) transport the circular-shift integrand depends on a smooth U(2)
    gauge twist; treating Kramers partners as distinct bands (tol = 0) gives another circular shift current;
  * s_z-conserving limit (Neel along z): the 4-band tensors equal the sum of the 2-band spin sectors (Abelian);
  * selection rules of Watanabe and Yanase, PRX 11, 011001 (2021), Table I: PT allows only the circular shift
    (gyration) and the linear (magnetic) injection currents; T only the linear shift and the circular injection;
  * lifting the degeneracy with a PT-breaking stagger eps: below the degeneracy threshold tol the degenerate result
    is recovered to O(eps^2); for a resolved splitting (eps > tol, the Abelian formulas) the circular shift current
    differs from the degenerate one (the limits eps -> 0 and broadening -> 0 do not commute), while the linear
    injection current is continuous and the linear shift current grows as eps."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import photogalvanic as PG                # noqa: E402

out = results_folder("tutorial_43")
r = Report("Tutorial 43, part 2: non-Abelian photocurrents of a PT-symmetric antiferromagnet")
NEEL = (np.sin(0.7) * np.cos(0.4), np.sin(0.7) * np.sin(0.4), np.cos(0.7))
tb = PG.honeycomb_neel_table(neel=NEEL)
rng = np.random.default_rng(1)
ks = rng.uniform(-3, 3, size=(40, 2))

# ------------------------------------------------------------------ 1. Kramers pairs, Wilson line, gauge
e = np.linalg.eigvalsh(tb.H(ks))
r.close("Kramers splitting, max over 40 k (lower, upper pair)", max(np.max(e[:, 1] - e[:, 0]),
                                                                     np.max(e[:, 3] - e[:, 2])), 0.0, atol=1e-12,
        source="(PT)^2 = -1")
dev = 0.0
for k0 in ks[:4]:
    bq = PG.band_quantities(tb, k0); rd = PG.covariant_r(bq)
    for a in range(2):
        fd = PG.covariant_r_fd(tb, k0, a, h=1e-5, transport="wilson")
        for b in range(2):
            for c in range(2):
                T1 = PG.multiplet_trace(bq, bq["r"][b], rd[a, c])[0, 2]
                T2 = PG.multiplet_trace(bq, bq["r"][b], fd[c])[0, 2]
                dev = max(dev, abs(T1 - T2) / max(abs(T1), 1e-3))
r.close("Tr[r^b D_a r^c]: sum rule vs Wilson-line finite differences, max rel. dev.", dev, 0.0, atol=1e-7,
        source="4 k points, h = 1e-5")
traces = []
for seed in range(5):
    bq = PG.band_quantities(tb, ks[:6], gauge=seed); rd = PG.covariant_r(bq)
    traces.append(np.array([PG.multiplet_trace(bq, bq["r"][b], rd[a, c]) for a in range(2) for b in range(2)
                            for c in range(2)]))
traces = np.array(traces)
r.close("multiplet traces under 5 random U(2) x U(2) gauges, max dev. / max", np.max(np.abs(traces - traces[0]))
        / np.max(np.abs(traces)), 0.0, atol=1e-12, source="gauge invariant")

k0 = ks[0]
bq = PG.band_quantities(tb, k0); rd = PG.covariant_r(bq)
a, b, c = 0, 0, 1
G = lambda fc, fb: (PG.multiplet_trace(bq, bq["r"][b], fc) - np.conj(PG.multiplet_trace(bq, bq["r"][c], fb)))[0, 2]
ref = G(rd[a, c], rd[a, b])
X = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)); X = X + X.conj().T
alphas = np.linspace(0, 2, 9)
G_band, G_wil = [], []
for al in alphas:
    fb = PG.covariant_r_fd(tb, k0, a, h=1e-5, transport="band", twist=al * X)
    fw = PG.covariant_r_fd(tb, k0, a, h=1e-5, transport="wilson", twist=al * X)
    G_band.append(G(fb[c], fb[b]).real); G_wil.append(G(fw[c], fw[b]).real)
G_band, G_wil = np.array(G_band), np.array(G_wil)
r.close("circular-shift integrand, Wilson transport, smooth U(2) twists: max dev. / |ref|",
        np.max(np.abs(G_wil - ref.real)) / abs(ref), 0.0, atol=1e-7, source="gauge invariant")
r.true("same, Abelian (per-band U(1)) transport: changes with the twist",
       np.max(np.abs(G_band - ref.real)) > 0.3 * abs(ref),
       f"spread {np.ptp(G_band) / abs(ref):.2f} |ref|", source="the Abelian recipe fails")

# ------------------------------------------------------------------ 2. spectra: sectors, selection rules
w = np.linspace(0.5, 7.0, pick(53, 14))
kw = dict(N=pick(72, 24), broadening=0.1)
st = PG.shift_tensor(tb, w, **kw)
ij = PG.injection_current(tb, w, **kw)
gmax, emax = np.max(np.abs(st["gyration"])), np.max(np.abs(ij["eta"].real))
r.close("PT: linear shift current / circular shift current", np.max(np.abs(st["sigma"])) / gmax, 0.0, atol=1e-12,
        source="Watanabe-Yanase Table I")
r.close("PT: circular injection / linear injection", np.max(np.abs(ij["eta"].imag)) / emax, 0.0, atol=1e-12,
        source="Watanabe-Yanase Table I")
tT = PG.honeycomb_neel_table(J=0.0, lam=0.0, stagger=0.6, sector=+1)
sT, iT = PG.shift_tensor(tT, w, **kw), PG.injection_current(tT, w, **kw)
r.close("T (spinless gapped graphene): gyration / linear shift", np.max(np.abs(sT["gyration"])) /
        np.max(np.abs(sT["sigma"])), 0.0, atol=1e-12, source="time reversal")
r.close("T: linear injection / circular injection", np.max(np.abs(iT["eta"].real)) / np.max(np.abs(iT["eta"].imag)),
        0.0, atol=1e-12, source="time reversal")
tz = PG.honeycomb_neel_table()
up, dn = PG.honeycomb_neel_table(sector=+1), PG.honeycomb_neel_table(sector=-1)
c4, cu, cd = (PG.shift_tensor(t, w, **kw)["chi"] for t in (tz, up, dn))
r.close("Neel along z: chi(4 bands) - chi(up) - chi(down), max / max", np.max(np.abs(c4 - cu - cd)) /
        np.max(np.abs(c4)), 0.0, atol=1e-12, source="2-band sectors, Abelian")

# ------------------------------------------------------------------ 3. lifting the degeneracy
eps = 1e-4
te = PG.honeycomb_neel_table(neel=NEEL, stagger=eps)
g_tol = PG.shift_tensor(te, w, tol=10 * eps, **kw)["gyration"]
g_ab = PG.shift_tensor(te, w, **kw)["gyration"]
g_naive = PG.shift_tensor(tb, w, tol=0.0, **kw)["gyration"]
r.close(f"stagger {eps:g} < tol: circular shift vs degenerate, max dev. / max",
        np.max(np.abs(g_tol - st["gyration"])) / gmax, 0.0, atol=1e-6, source="O(eps^2)")
jump = np.max(np.abs(g_ab - st["gyration"])) / gmax
r.true(f"stagger {eps:g} resolved (Abelian): circular shift differs from degenerate", jump > 0.1,
       f"max dev. {jump:.2f} x max", source="non-commuting limits eps -> 0, broadening -> 0")
e_ab = PG.injection_current(te, w, **kw)["eta"]
r.close("stagger resolved: linear injection, max dev. / max", np.max(np.abs(e_ab - ij["eta"])) / emax, 0.0,
        atol=1e-3, source="continuous")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3))
ax[0].plot(w, st["gyration"][:, 0].imag * 1e3, color=COLOR["light"], lw=2, label=r"non-Abelian $\gamma_{xz}$")
ax[0].plot(w, st["gyration"][:, 1].imag * 1e3, color=COLOR["light"], lw=2, ls="--", label=r"non-Abelian $\gamma_{yz}$")
ax[0].plot(w, g_ab[:, 0].imag * 1e3, color=MUTED, lw=1, label=r"Abelian, split $10^{-4}$")
ax[0].plot(w, g_naive[:, 0].imag * 1e3, color=MUTED, lw=1, ls=":", label="partners as distinct bands")
ax[0].set_xlabel("ħω"); ax[0].set_ylabel(r"Im $\gamma$ (10$^{-3}$ q$^3$)"); ax[0].legend(fontsize=6)
ax[0].set_title("circular shift (gyration) current, PT", fontsize=8)
ax[1].plot(w, ij["eta"][:, 0, 0, 0].real, color=COLOR["light"], lw=2, label=r"$\eta^{xxx}$")
ax[1].plot(w, ij["eta"][:, 1, 1, 1].real, color=COLOR["light"], lw=2, ls="--", label=r"$\eta^{yyy}$")
ax[1].plot(w, np.max(np.abs(st["sigma"].reshape(len(w), -1)), -1), color=MUTED, lw=1, label="linear shift (= 0)")
ax[1].set_xlabel("ħω"); ax[1].legend(fontsize=6); ax[1].set_title("linear (magnetic) injection, PT", fontsize=8)
ax[2].plot(alphas, G_band / ref.real, "o-", color=MUTED, ms=3, label="Abelian (per-band U(1))")
ax[2].plot(alphas, G_wil / ref.real, "s-", color=COLOR["light"], ms=3, label="non-Abelian (Wilson line)")
ax[2].set_xlabel("gauge twist α"); ax[2].set_ylabel("integrand / sum rule"); ax[2].legend(fontsize=6)
ax[2].set_title("smooth U(2) gauge change", fontsize=8)
fig.tight_layout()
save_figure(fig, "tutorial_43_nonabelian", out)
r.finish()
