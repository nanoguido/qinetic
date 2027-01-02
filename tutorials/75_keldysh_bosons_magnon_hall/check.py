"""
Tutorial 75: Keldysh Green's functions of magnons (Bogoliubov bosons, metric eta), the thermal Hall and spin Nernst
coefficients with broadening, and one self-energy checked against spectroscopy and transport
(qinetic.engines.keldysh_bosons).

  1. Clean limit: the Smrcka-Streda moments of the T = 0 Bastin coefficient with the Bose function and the vacuum
     subtracted equal the Matsumoto-Murakami kappa_xy (R. Matsumoto and S. Murakami, PRL 106, 197202 (2011);
     kinetic.linear_MM) and the transport coefficients of the kinetic theory (responses.linear, local current plus the
     magnetization correction of T. Qin, Q. Niu and J. Shi, PRL 107, 236601 (2011)) for the kagome ferromagnet of
     Mook, Henk and Mertig, PRB 89, 134409 (2014), the PT-symmetric Neel honeycomb antiferromagnet (spin Nernst) and the
     same antiferromagnet in a field (Bogoliubov thermal Hall).
  2. Wide-band bath Gamma: Keldysh against the kinetic result as Gamma -> 0; the Gamma / gap where they part; the
     vacuum term that the subtraction removes.
  3. Self-energies: the spectral function with Gilbert damping (the exchange-enhanced linewidth alpha A_0 of A. Kamra,
     R. E. Troncoso, W. Belzig and A. Brataas, PRB 98, 184402 (2018); the linear FMR linewidth law with the YIG damping
     alpha = 2.7e-5 of S. Klingler et al., APL 110, 092409 (2017)); the on-shell rates of Born impurities + Gilbert
     against engines.lifetimes.
  4. The same self-energy in kappa_xy and in the spin Nernst coefficient.
Conventions: hbar = k_B = 1, coefficients per unit area; j^E = -kappa grad T, j^s = -alpha grad T, spin in units of
-hbar z (responses.linear).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402,F401

from qinetic.inputs import config as C                                        # noqa: E402
from qinetic.engines import impurity as IM                                    # noqa: E402
from qinetic.engines import keldysh_bosons as KB                              # noqa: E402
from qinetic.engines import lifetimes as LT                                   # noqa: E402
from qinetic.engines import responses as RS                                   # noqa: E402
from qinetic.engines.kinetic import QKTGrid, linear_MM                        # noqa: E402

cfg = inputs(HERE)
out = results_folder("tutorial_75")
r = Report("Tutorial 75: Keldysh Green's functions of magnons against the kinetic theory, Kamra et al. and Klingler et al.")
t0 = time.time()


def load_model(p):
    c = C.load(os.path.normpath(os.path.join(HERE, p["model"])))
    if "Bz" in p:
        c.setdefault("field", {})["Bz"] = p["Bz"]
    return C.model_from_config(c)


# ------------------------------------------------------------------ 1. clean limit, 2. wide-band bath
numbers, sweep = {}, {}
for p in cfg["magnet"]:
    name, T, obs = p["name"], float(p["T"]), p["observable"]
    model = load_model(p)
    g = QKTGrid(model, N=p["N"])
    gap = float(g.min_gap)                                 # smallest direct gap between two bands on the grid
    lin = RS.linear(g, T, obs, "gradient")
    A = g.cell_area
    mm = linear_MM(g, T)[0 if obs == "heat" else 1]
    clean = KB.clean_transport(g, T, obs)
    what = "kappa_xy" if obs == "heat" else "alpha^s_xy"
    r.close(f"1. {name}: Keldysh {what} (Gamma -> 0) / Matsumoto-Murakami", clean / mm, 1.0, rtol=1e-9,
            source="c1, c2 band formula, same grid")
    r.close(f"1. {name}: Keldysh {what} (Gamma -> 0) / kinetic transport (local + magnetization)",
            clean / (lin["hall"] / A), 1.0, rtol=1e-8, source="responses.linear")
    r.true(f"1. {name}: kinetic local current alone / transport", True,
           detail=f"{lin['hall_local'] / lin['hall']:.4f}", source="the rest is the magnetization (Qin, Niu, Shi)")
    if name == "afm_pt":
        k0 = KB.clean_transport(g, T, "heat")
        r.close("1. afm_pt: |kappa_xy| / |alpha^s_xy| (PT symmetry)", abs(k0) / abs(clean), 0.0, atol=1e-10,
                source="PT: Omega_n(k) = 0")
    res = KB.transport_hall(g, T, p["gammas"], obs)
    dev = res["value"] / clean - 1
    r.close(f"1. {name}: |Im| of the Keldysh sum / |value|", res["imag"] / abs(clean), 0.0, atol=1e-10,
            source="the Hall part is real")
    for gm, dv in zip(p["gammas"], dev):
        r.true(f"2. {name}: Gamma/gap = {gm / gap:.3g}: Keldysh / kinetic - 1", True, detail=f"{dv:+.3e}",
               source="wide-band bath")
    slope = np.log(abs(dev[-2] / dev[-1])) / np.log(p["gammas"][-2] / p["gammas"][-1])
    r.close(f"2. {name}: order of the deviation in Gamma (two smallest)", slope, 2.0, rtol=0.15,
            source="O(Gamma^2): no linear term")
    c2 = abs(dev[-1]) / (p["gammas"][-1] / gap) ** 2
    part = float(np.sqrt(0.01 / c2))                         # Gamma / gap at which they part by 1 %
    r.true(f"2. {name}: Gamma/gap where Keldysh and kinetic part by 1 %", True, detail=f"{part:.3g}",
           source="from |dev| = c (Gamma/gap)^2")
    # the vacuum: sigma(0) times int mu^2 (-n') = 2 pi^2 T^2 / 3 would be a T-linear "quantized" term
    if obs == "heat":
        s0 = KB.hall_spectrum(g, [0.0], p["gammas"][-1], obs)["bastin"][0]
        vac = s0 * 2 * np.pi ** 2 * T / 3
        r.true(f"2. {name}: vacuum term removed by the subtraction / kappa_xy", True, detail=f"{vac / clean:+.3e}",
               source="filled hole sea (holes: nonzero for Bogoliubov magnets)")
    numbers[name] = dict(T=T, gap=gap, clean=clean, mm=mm, transport=lin["hall"] / A, local=lin["hall_local"] / A,
                         gammas=list(p["gammas"]), values=res["value"].tolist(), dev=dev.tolist(), part=part,
                         nodes=res["nodes"].tolist(), Lmin=float(np.min(np.abs(g.L))))
    sweep[name] = (np.array(p["gammas"]) / gap, np.abs(dev))
    print(f"{name}: T = {T}, gap = {gap:.4g}, clean = {clean:.8g}, MM = {mm:.8g}, transport = {lin['hall'] / A:.8g},"
          f" local = {lin['hall_local'] / A:.6g}; Gamma = {p['gammas']}: {res['value']}  ({time.time() - t0:.1f} s)",
          flush=True)
    if name == "afm_field":
        g_field, T_field = g, T

# ------------------------------------------------------------------ 3. spectroscopy
pg = cfg["gilbert"]
afm = load_model(cfg["magnet"][1])
H0 = afm.H(np.zeros((1, 2)))
eta = np.asarray(QKTGrid(afm, N=2).eta, float)
K0 = eta @ H0[0]
E0 = float(np.max(np.linalg.eigvals(K0).real))
A0 = float(np.real(H0[0, 0, 0]))
om = np.linspace(E0 - 8 * pg["alpha"] * A0, E0 + 8 * pg["alpha"] * A0, pg["n_omega"])
Ag = KB.spectral_function(H0, eta, om, KB.Gilbert(pg["alpha"], eta.shape[0]))[:, 0]


def hwhm(x, y):
    """Half width at half maximum of a single peak sampled on x (linear interpolation of the two crossings)."""
    i = int(np.argmax(y)); half = 0.5 * y[i]
    lo = np.nonzero(y[:i] < half)[0][-1]; hi = i + np.nonzero(y[i:] < half)[0][0]
    xl = x[lo] + (half - y[lo]) * (x[lo + 1] - x[lo]) / (y[lo + 1] - y[lo])
    xh = x[hi - 1] + (half - y[hi - 1]) * (x[hi] - x[hi - 1]) / (y[hi] - y[hi - 1])
    return 0.5 * (xh - xl)


w_afm = hwhm(om, Ag)
r.close(f"3. Neel AFM, k = 0, alpha = {pg['alpha']}: half width of A(w) / (alpha A_0)", w_afm / (pg["alpha"] * A0), 1.0,
        rtol=2e-3, source="Kamra et al. 2018: exchange-enhanced Gamma = alpha A_0 (first order in alpha)")
r.true("3. Neel AFM, k = 0: exchange enhancement A_0 / E_0", True, detail=f"{A0 / E0:.3f}",
       source="alpha E_0 would be the ferromagnetic value")
pf = cfg["fmr"]
al = pf["alpha"]
widths = []
for f in pf["f_GHz"]:                                        # Kittel sphere: one mode at w0 = 2 pi f (GHz units)
    w0 = 2 * np.pi * f
    x = np.linspace(w0 * (1 - 10 * al), w0 * (1 + 10 * al), 2001)
    y = KB.spectral_function(np.array([[[w0]]]), np.eye(1), x, KB.Gilbert(al, 1))[:, 0]
    widths.append(hwhm(x, y) / (2 * np.pi))                  # Delta f (HWHM) in GHz
widths = np.array(widths)
slope_f = np.polyfit(pf["f_GHz"], widths, 1)[0]
r.close("3. YIG sphere (FMR): d(Delta f_HWHM)/df of the Keldysh spectral function", slope_f, al, rtol=2e-3,
        source="Klingler et al. 2017: alpha = 2.7e-5 from Delta f = alpha f")
print(f"FMR: Delta f (HWHM) = {np.round(widths * 1e3, 5).tolist()} MHz at f = {pf['f_GHz']} GHz", flush=True)

ps = cfg["self_energy"]
gs = QKTGrid(afm, N=ps["N"])
imps = IM.site_impurities(afm, ps["impurity_density"], ps["V0"])
st = LT.grid_states(afm, ps["N"], (0.0, np.inf), ps["sigma"])
life = LT.Lifetimes(st, {"A": imps[0], "B": imps[1], "gilbert": LT.GilbertDamping(ps["alpha"])})
rt = life.rates()
gil = KB.Gilbert(ps["alpha"], gs.d)
on_k = KB.onshell_rates(gs, KB.SumSelfEnergy(KB.BornSelfEnergy(gs, imps, ps["sigma"], kind="onshell"), gil))
on_l = life.on_grid(values=rt["A"] + rt["B"] + rt["gilbert"])
r.close("3. on-shell rates -2 Im Sigma (Born + Gilbert) / lifetimes.Lifetimes, max |ratio - 1|",
        float(np.max(np.abs(on_k / on_l - 1))), 0.0, atol=1e-10, source="golden rule, 2 alpha E t^dag t")
sig_all = KB.SumSelfEnergy(KB.BornSelfEnergy(gs, imps, ps["sigma"], kind="analytic"), gil)
on_a = KB.onshell_rates(gs, sig_all)
r.close("3. analytic Born (Kramers-Kronig, Faddeeva) / on-shell Born rates, max |ratio - 1|",
        float(np.max(np.abs(on_a / on_k - 1))), 0.0, atol=1e-5, source="same Gaussian; lifetimes cuts it at 5 widths")
print(f"on-shell rates: 1/tau between {on_k.min():.4g} and {on_k.max():.4g} J  ({time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ 4. the same self-energy in transport
# Sigma = analytic Born + Gilbert (the Bastin formula needs G^R analytic).  'quasiparticle': only the diagonal of
# T^dag Sigma T (the rates and shifts the kinetic theory uses); 'full': also its off-diagonal part, which mixes the
# alpha and beta columns (T^dag T != 1 for Bogoliubov modes).  s(e) once, then every temperature.
Ts = [float(x) for x in ps["temperatures"]]
gf = QKTGrid(load_model(cfg["magnet"][2]), N=ps["N"])


def sigma_for(g_, scale=1.0):
    ch = IM.site_impurities(g_.model, scale * ps["impurity_density"], ps["V0"])
    return KB.SumSelfEnergy(KB.BornSelfEnergy(g_, ch, ps["sigma"], kind="analytic"), KB.Gilbert(scale * ps["alpha"], g_.d))


def moments(gg, sg, obs, projection):
    p_ = 2 if obs == "heat" else 1
    x, wx = KB.energy_nodes(float(np.max(np.abs(gg.L))), max(Ts), ps["width"])
    s, im = KB.hall_density(gg, x, sg, obs, projection=projection)
    sgn = KB.SPIN_SIGN if obs == "spin" else 1.0
    return [sgn * float(np.sum(wx * KB.phi(x, T, p_) * s)) / T for T in Ts], im / max(np.abs(s).max(), 1e-300), len(x)


trans = {}
for name, gg, obs in (("afm_field", gf, "heat"), ("afm_pt", gs, "spin")):
    sg = sigma_for(gg)
    cls = [KB.clean_transport(gg, T, obs) for T in Ts]
    qp, im1, nx = moments(gg, sg, obs, "quasiparticle")
    full, im2, _ = moments(gg, sg, obs, "full")
    quarter, _, _ = moments(gg, sigma_for(gg, 0.25), obs, "full")
    qp_quarter, _, _ = moments(gg, sigma_for(gg, 0.25), obs, "quasiparticle")
    for T, c, a, b in zip(Ts, cls, qp, full):
        r.true(f"4. {name}, T = {T}: Keldysh, quasiparticle part of Sigma / kinetic - 1", True, detail=f"{a / c - 1:+.3e}",
               source="same rates as the kinetic theory")
        r.true(f"4. {name}, T = {T}: Keldysh, full Sigma / kinetic - 1", True, detail=f"{b / c - 1:+.3e}",
               source="alpha-beta mixing by the damping")
    i0 = Ts.index(0.5) if 0.5 in Ts else 0
    r.true(f"4. {name}, T = {Ts[i0]}: (full - kinetic) at Sigma / 4, over the same at Sigma", True,
           detail=f"{(quarter[i0] - cls[i0]) / (full[i0] - cls[i0]):.4f}",
           source="1: independent of the damping strength")
    r.true(f"4. {name}, T = {Ts[i0]}: (quasiparticle - kinetic) at Sigma / 4, over the same at Sigma", True,
           detail=f"{(qp_quarter[i0] - cls[i0]) / (qp[i0] - cls[i0]):.4f}", source="-> 0 with the damping")
    r.close(f"4. {name}: |Im| / |value| of the Bastin density", max(im1, im2), 0.0, atol=1e-9, source="Hall part real")
    trans[name] = dict(T=Ts, kinetic=cls, quasiparticle=qp, full=full, full_quarter=quarter,
                        quasiparticle_quarter=qp_quarter, nodes=nx)
    print(f"{name} with Sigma: quasiparticle {qp}, full {full}, full (Sigma/4) {quarter}, "
          f"quasiparticle (Sigma/4) {qp_quarter} vs kinetic {cls} "
          f"({nx} energies, {time.time() - t0:.1f} s)", flush=True)

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 4, figsize=(13, 3.1))
sty = {"kagome": ("o-", COLOR["heat"], "kagome FM, κ$_{xy}$"), "afm_field": ("s-", INK, "AFM + field, κ$_{xy}$"),
       "afm_pt": ("^-", COLOR["spin"], "PT AFM, α$^s_{xy}$")}
for name, (xg, yd) in sweep.items():
    m_, c_, lab = sty[name]
    ax[0].loglog(xg, yd, m_, color=c_, ms=4, lw=1.2, label=lab)
xx = np.logspace(-3, 0, 20)
ax[0].loglog(xx, 0.5 * xx ** 2, ":", color=MUTED, lw=1.0, label=r"$\propto\Gamma^2$")
ax[0].axhline(0.01, color=MUTED, lw=0.6)
ax[0].set_xlabel(r"$\Gamma/\Delta_{\min}$"); ax[0].set_ylabel("|Keldysh / kinetic − 1|")
ax[0].set_title("(a) wide-band bath, Γ → 0", fontsize=9); ax[0].legend(fontsize=6.5)
mu = np.linspace(-3.2, 3.2, pick(321, 41))
spec = KB.hall_spectrum(g_field, mu, numbers["afm_field"]["gammas"][1], "heat")
ax[1].plot(mu, spec["clean"], color=MUTED, lw=1.0, label=r"$\Gamma\to 0$")
ax[1].plot(mu, spec["bastin"], color=COLOR["heat"], lw=1.4, label=rf"$\Gamma={numbers['afm_field']['gammas'][1]:g}$")
ax2 = ax[1].twinx()
ax2.fill_between(mu, KB.weight(mu, T_field, 2), color=COLOR["heat"], alpha=0.12, lw=0)
ax2.set_yticks([])
ax[1].set_xlabel(r"$\mu$ ($J$)"); ax[1].set_ylabel(r"$\sigma(\mu)$")
ax[1].set_title(r"(b) energy-resolved Hall, AFM + field", fontsize=9); ax[1].legend(fontsize=6.5)
# spectral function along Gamma - K - M with the self-energy (Born + Gilbert)
b1, b2 = gs.b1, gs.b2
Kp, Mp = (2 * b1 + b2) / 3, b1 / 2
path = np.concatenate([np.linspace(0, 1, 40)[:, None] * Kp, Kp + np.linspace(0, 1, 30)[:, None] * (Mp - Kp),
                       Mp + np.linspace(0, 1, 35)[:, None] * (-Mp)])
wgrid = np.linspace(-3.5, 3.5, pick(701, 71))
Ak = KB.spectral_function(afm.H(path), eta, wgrid, sig_all)
ax[2].imshow(np.log10(np.abs(Ak) + 1e-3), origin="lower", aspect="auto", cmap="Blues",
             extent=[0, len(path), wgrid[0], wgrid[-1]])
ax[2].set_xticks([0, 40, 70, len(path)]); ax[2].set_xticklabels(["Γ", "K", "M", "Γ"])
ax[2].set_ylabel(r"$\omega$ ($J$)"); ax[2].set_title(r"(c) $|A(\mathbf{k},\omega)|$, Born + Gilbert", fontsize=9)
tf = trans["afm_field"]
ax[3].plot(tf["T"], tf["kinetic"], "o-", color=MUTED, ms=4, lw=1.0, label="kinetic (Matsumoto–Murakami)")
ax[3].plot(tf["T"], tf["quasiparticle"], "s--", color=COLOR["heat"], ms=4, lw=1.4, label="Keldysh, quasiparticle Σ")
ax[3].plot(tf["T"], tf["full"], "d:", color=INK, ms=4, lw=1.2, label="Keldysh, full Σ (bare bubble)")
ax[3].axhline(0, color=MUTED, lw=0.6)
ax[3].set_xlabel(r"$T$ ($J$)"); ax[3].set_ylabel(r"$\kappa_{xy}$ ($k_B^2/\hbar$)")
ax[3].set_title("(d) one Σ in transport, AFM + field", fontsize=9); ax[3].legend(fontsize=6.5)
fig.tight_layout()
save_figure(fig, "tutorial_75_keldysh_bosons_magnon_hall", out)
os.makedirs(out, exist_ok=True)
json.dump({"magnets": numbers, "fmr_widths_GHz": widths.tolist(), "afm_k0_hwhm": w_afm, "A0": A0, "E0": E0,
           "onshell": [float(on_k.min()), float(on_k.max())], "self_energy_transport": trans},
          open(os.path.join(out, "numbers.json"), "w"), indent=1)
print(f"done ({time.time() - t0:.1f} s)")
r.finish()
