"""Tutorial 13, part 2: temperature dependence of the nonlocal and spin Seebeck signals (Python interface:
experiments.nonlocal_pt.bulk_from_engine, experiments.spin_seebeck.lsse_from_engine).  Checks:
  * the engine's bulk coefficients at low temperature against the closed forms of a two-dimensional parabolic magnon
    band eps = Delta + D k^2 (the square ferromagnetic layer of input.toml for k_B T << J S), constant tau:
        L T / (e sigma_m) ... in engine units  zeta T / sigma = [2 T Li2(z) - Delta ln(1 - z)] / [-ln(1 - z)],
    z = exp(-Delta / T) (the 2D density of states is constant and v_x^2 = 2 D (eps - Delta) / hbar^2, so that
    sum v_x^2 (-dn/de) F(eps) reduces to Bose integrals; written here); lattice corrections O(k_B T / J S);
  * sigma_m(T) falls on cooling, as measured (Cornelissen, Shan and van Wees, PRB 94, 180402(R) (2016):
    5.1e5 S/m at 293 K to 0.7e5 S/m at 5 K);
  * the relaxation length from Gilbert damping, lambda_m^2 = sigma_N / R (bulk_from_engine(alpha_G=...)), depends
    only weakly on T (sigma_N and R carry the same Bose factors), as measured (9.6 um at 293 K, 5.5 um at 30 K);
  * the LSSE coefficient sigma_SSE(T) for three film thicknesses (lambda_m = 9.4 um): it rises monotonically with T.
    The measured LSSE of Pt/YIG (Kikkawa et al., PRB 92, 064413 (2015), Figs. 5 and 7) rises from low T as well, but
    peaks (about 75 K for a 1 mm slab, higher in thinner films) and decreases towards 300 K: that needs a
    temperature-dependent tau (magnon-phonon and magnon-magnon scattering, tutorial 47), not in this constant-tau
    model;
  * part 3, microscopic tau(T): the mode-resolved rates of four channels on the same magnons (engines.lifetimes,
    engines.channels): Born site impurities (elastic; against the 2D closed form 1/tau = n V0^2 A_c / (2 D)),
    Gilbert damping (1/tau = 2 alpha E), exchange-striction magnon-phonon scattering with lattice phonons in
    equilibrium (classical phonons at high T: rate of the low-energy magnons proportional to T) and four-magnon
    (Born, normal) scattering, summed with Matthiessen's rule into tau(E, T) and put into the Drude sums of the
    fine grid (bulk_from_engine with tau(k, E)).  With these lifetimes the LSSE of a thick film peaks and falls
    towards 300 K, the peak moves to higher T in thinner films (Kikkawa et al. 2015, Figs. 5 and 7), and sigma_m(T)
    falls less on cooling (Cornelissen et al. 2016).  The impurity strength places the thick-film peak (a fit of
    one number); everything else follows.  The comparison is qualitative (see README)."""
import os
import sys

import numpy as np
from scipy.special import spence

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, save_figure, style, pick  # noqa: E402

from qinetic.engines.kinetic import QKTGrid                    # noqa: E402
from qinetic.experiments import nonlocal_pt as NL              # noqa: E402
from qinetic.experiments import spin_seebeck as SS             # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from scipy.constants import k as K_B                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_13")
cfg = inputs(HERE)
r = Report("Tutorial 13, part 2: temperature dependence (nonlocal and LSSE)")
MEV = 1.602176634e-22
model = C.model_from_config(cfg)
g = QKTGrid(model, N=pick(600, 80), shift=C.grid_shift(model))      # fine grid: thermal k ~ 0.1 at 0.5 K
units = dict(energy_unit=cfg["units"]["energy_meV"] * MEV, length_unit=cfg["units"]["length_A"] * 1e-10,
             layer_spacing=cfg["units"]["layer_spacing_A"] * 1e-10)
tau = 1e-13
gap = float(np.min(np.linalg.eigvalsh(model.H(np.zeros((1, 2))))))   # meV: magnon gap at Gamma (Zeeman)
JS = -cfg["interaction"][0]["J"] * cfg["model"]["S"]           # meV


# ------------------------------------------------------------------ 1. low-T closed form (2D parabolic band)
def ratio_closed(Tm):
    """zeta T / sigma for eps = Delta + D k^2 in 2D (energies in meV): [2 T Li2(z) - Delta ln(1-z)] / [-ln(1-z)]."""
    z = np.exp(-gap / Tm)
    li2 = spence(1 - z)                                        # Li2(z) = spence(1 - z) in scipy
    return (2 * Tm * li2 - gap * np.log1p(-z)) / (-np.log1p(-z))


devs = []
for TK in (0.5, 1.0, 2.0):
    Tm = K_B * TK / MEV
    bb = NL.band_boltzmann(g, Tm)
    ours = abs(bb["zeta"]) * Tm / bb["sigma"]                # |q| = 1
    devs.append(abs(ours / ratio_closed(Tm) - 1))
    r.close(f"zeta T / sigma at {TK:g} K (meV)", ours, ratio_closed(Tm), rtol=0.03,
            source=f"2D parabolic band; k_B T / J S = {Tm / JS:.3f}")
r.true("deviation shrinks as T -> 0 (lattice corrections)", devs[0] < devs[1] < devs[2],
       ", ".join(f"{x:.1e}" for x in devs))

# ------------------------------------------------------------------ 2. sweeps
Ts = pick(np.array([3.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 250.0, 300.0]),
          np.array([3.0, 10.0, 50.0, 150.0, 300.0]))
bulk = [NL.bulk_from_engine(g, T, tau, alpha_G=1e-3, **units) for T in Ts]
sig_m = np.array([b.sigma_m for b in bulk]); lam_T = np.array([b.lambda_m for b in bulk])
r.true("sigma_m(T) decreases on cooling (constant tau)", np.all(np.diff(sig_m) > 0),
       f"sigma_m(5 K)/sigma_m(300 K) = {sig_m[1] / sig_m[-1]:.3f}",
       source="measured 0.14 (Cornelissen et al. 2016)")
ex = cfg["experiment"][1]
pt = NL.PtContact(thickness=ex["pt"]["thickness_nm"] * 1e-9, g_s=ex["pt"]["g_s"])
films = [0.5e-6, 5e-6, 50e-6]
fixed = {f: SS.lsse_from_engine(g, Ts, tau, f, pt, lambda_m=ex["lambda_m_um"] * 1e-6, **units) for f in films}
for f in films:
    s = fixed[f]["sigma_sse"]
    r.true(f"LSSE, lambda_m fixed, film {f * 1e6:g} um: rises monotonically with T", np.all(np.diff(s) > 0),
           f"sigma_SSE(300 K) = {s[-1] * 1e9:.3g} nV/K")
thin = fixed[films[0]]["sigma_sse"]
r.true("thin film: sigma_SSE rises from low T", thin[0] / thin[-1] < 0.1,
       f"sigma_SSE(3 K)/sigma_SSE(300 K) = {thin[0] / thin[-1]:.3f}", source="Kikkawa et al. 2015: rise below the peak")
spread = np.max(lam_T) / np.min(lam_T)
r.true("lambda_m(T) from Gilbert damping: weak T dependence", spread < 1.5,
       f"max/min over 3-300 K = {spread:.2f}", source="measured 9.6/5.5 = 1.7 (Cornelissen et al. 2016)")

# ------------------------------------------------------------------ 3. microscopic tau(T)
from qinetic.engines import channels as CH                     # noqa: E402
from qinetic.engines import impurity as IM                     # noqa: E402
from qinetic.engines import lifetimes as LT                    # noqa: E402
from qinetic.engines import magnon_interactions as MI          # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402
import time                                                    # noqa: E402

t0 = time.time()
LIFE = dict(N_channels=pick(48, 16), N_four_magnon=pick(12, 6), sigma=0.8,        # k grids of the rates; elastic delta width (meV)
            impurity_density=float(os.environ.get("QKT_T13_IMP", 0.06)), impurity_V0=10.0,   # per cell; Born (meV)
            alpha_G=1e-3,                                      # Gilbert damping (also the magnon-number relaxation)
            dJ=0.2,                                            # exchange striction dJ/dr (meV per lattice constant)
            kL=36.0, kT=12.0)                                  # NN springs, mass 1: LA zone boundary 2 sqrt(kL) meV
S_SPIN = cfg["model"]["S"]
fm = MI.FerromagnetQuartic.square(S=S_SPIN, J=JS / S_SPIN, h=gap)
fmm = CH.ferromagnet_model(fm)                                 # the same magnons as a QuadraticModel
kt = np.random.default_rng(3).uniform(-np.pi, np.pi, (64, 2))
r.close("four-magnon model = input model (eps_k at random k), max |diff| (meV)",
        float(np.max(np.abs(np.linalg.eigvalsh(model.H(kt))[:, 0] - fm.eps(kt)))), 0.0, atol=1e-10,
        source="eps = 2JS(2 - cos kx - cos ky) + Delta")
lat = fmm.lattice
ph = build_phonons(lat, [1.0], [(i, j, n1, n2, spring_block(d, kL=LIFE["kL"], kT=LIFE["kT"]))
                                for i, j, n1, n2, d, rr in lat.all_bonds(2) if abs(rr - 1.0) < 1e-9], directions="xy")
E_top = float(fm.eps(np.array([[np.pi, np.pi]]))[0])
stc = LT.grid_states(fmm, LIFE["N_channels"], (0.0, E_top), LIFE["sigma"], shift=0.5)
imp = IM.site_impurities(fmm, LIFE["impurity_density"], LIFE["impurity_V0"])[0]
gil = LT.GilbertDamping(LIFE["alpha_G"])
mp = CH.magnon_phonon_channel(fmm, ph, LIFE["dJ"], S_SPIN, [(0, 0, 1, 0), (0, 0, 0, 1)], stc, 1.0, 0.05,
                              shift=0.5, adaptive=1.0)
r_imp, r_gil = imp.rates(stc), gil.rates(stc)
from qinetic.engines.bethe_salpeter import square_lattice_dos  # noqa: E402
low = (stc.E > 2.0) & (stc.E < 8.0)
born = 2 * np.pi * LIFE["impurity_density"] * LIFE["impurity_V0"] ** 2 \
    * square_lattice_dos(stc.E[low] - gap - 4 * JS, t=JS)       # A_c = 1; E = Delta + 4JS - 2JS(cos kx + cos ky)
r.close("impurities: Born rate of the 2-8 meV magnons, mean (meV)", float(np.mean(r_imp[low])), float(np.mean(born)),
        rtol=0.1, source="2 pi n V0^2 A_c rho(E), exact square-lattice DOS (2D limit n V0^2 A_c / 2D)")
r.close("Gilbert: 1/tau = 2 alpha E, max rel. dev.", float(np.max(np.abs(r_gil / (2 * LIFE["alpha_G"] * stc.E) - 1))),
        0.0, atol=1e-10, source="LLG, ferromagnet")
TsL = pick(np.array([3.0, 5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0, 250.0, 300.0]),
           np.array([3.0, 10.0, 50.0, 150.0, 300.0]))
taus, shares, mp_low, fs_all = [], [], [], []
for TK in TsL:
    Tm = K_B * TK / MEV
    r_mp = mp.at(Tm).rates(stc)
    mp_low.append(float(np.mean(r_mp[low])))
    st4 = LT.grid_states(fmm, LIFE["N_four_magnon"], (0.0, min(10 * Tm, E_top)), LIFE["sigma"], shift=0.5, pad=0.0)
    if st4.P:
        r_4m = CH.FourMagnonChannel(fm, Tm, patches=lambda k, T: CH.default_patches(fm, k, T, n_q=pick(32, 12),
                                                                                 n_kp=pick(96, 32))).rates(st4)
        f4 = SS.rate_of_energy(st4.E, r_4m, n_bins=12, E_min=stc.E.min(), E_max=E_top)
    else:
        f4 = lambda e: np.zeros_like(np.asarray(e, float))
    # impurities: the Gaussian delta (width sigma) loses weight below the band bottom, so the grid rate is used above
    # 3 sigma and continued as a constant below (2D Born rate of a constant DOS near the bottom)
    fs = {"impurities": SS.rate_of_energy(stc.E, r_imp, E_min=3 * LIFE["sigma"]),
          "Gilbert": SS.rate_of_energy(stc.E, r_gil),
          "magnon-phonon": SS.rate_of_energy(stc.E, r_mp), "four-magnon": f4}
    taus.append(SS.tau_of_energy(fs.values(), units["energy_unit"]))
    fs_all.append(fs)
    # share of every channel in the thermally weighted rate at this temperature
    w = stc.E * np.exp(-stc.E / Tm) / Tm ** 2
    tot = {k: float(np.sum(w * f(stc.E)) / np.sum(w)) for k, f in fs.items()}
    shares.append(tot)
    print(f"[{time.time() - t0:5.0f} s] T = {TK:5.0f} K: thermal rates (meV) "
          + ", ".join(f"{k} {v:.3g}" for k, v in tot.items()), flush=True)
mp_low = np.array(mp_low)
r.close("magnon-phonon: rate of the 1-4 meV magnons, 300 K / 150 K (classical phonons: proportional to T)",
        mp_low[-1] / mp_low[TsL.tolist().index(150.0)], 2.0, rtol=0.1, source="n_ph = T / omega for omega << T")
micro = [NL.bulk_from_engine(g, T, taus[i], alpha_G=LIFE["alpha_G"], **units) for i, T in enumerate(TsL)]
sig_mu = np.array([b.sigma_m for b in micro]); lam_G = np.array([b.lambda_m for b in micro])
tau_mu = np.array([b.tau for b in micro])
# Magnon-number relaxation.  Gilbert damping of the uniform mode (alpha = 1e-3) gives lambda_m ~ 0.1 um for the
# thermal magnons, two orders below the measured 9.4 um: the bulk number relaxation of YIG is much weaker (it is set
# by processes that do not conserve the magnon number; Cornelissen et al. 2016, Sec. V).  Its strength is fixed by
# lambda_m(300 K) = 9.4 um (one number: R scales with the relaxation rate, lambda_m with its inverse square root);
# the temperature dependence of lambda_m stays the microscopic one.
LAM300 = ex["lambda_m_um"] * 1e-6
alpha_mr = LIFE["alpha_G"] * (lam_G[-1] / LAM300) ** 2
lam_mu = lam_G * LAM300 / lam_G[-1]
films_mu = [1000e-6, 50e-6, 5e-6, 0.5e-6]
sse_mu = {f: np.array([SS.lsse_1d(f, b.channel(lambda_m=lm), pt)["sigma_sse"] for b, lm in zip(micro, lam_mu)])
          for f in films_mu}
print(f"micro tau(T): Gilbert lambda_m(300 K) = {lam_G[-1] * 1e6:.3f} um; number relaxation alpha_mr = {alpha_mr:.2e}")
if os.environ.get("QKT_T13_SCAN"):      # exploration: peak temperature against the impurity strength
    for sc in (0.3, 0.6, 1.0, 2.0, 4.0):
        tt = []
        for i, T in enumerate(TsL):
            fs_i = dict(fs_all[i]); f0 = fs_i["impurities"]
            fs_i["impurities"] = (lambda e, f0=f0, sc=sc: sc * f0(e))
            b = NL.bulk_from_engine(g, T, SS.tau_of_energy(fs_i.values(), units["energy_unit"]),
                                    alpha_G=LIFE["alpha_G"], **units)
            tt.append([SS.lsse_1d(f, b.channel(lambda_m=lm), pt)["sigma_sse"] for f, lm in
                       zip(films_mu, [lam_mu[i]] * len(films_mu))])
        tt = np.array(tt)
        print(f"SCAN impurity x{sc}: peaks (K)", [round(float(TsL[np.argmax(tt[:, j])]), 1) for j in range(len(films_mu))],
              "drop 300K/peak", np.round(tt[-1] / tt.max(0), 3), flush=True)


def peak_T(y):
    """Temperature of the maximum (parabola through the three points around it, in log T)."""
    i = int(np.argmax(y))
    if i in (0, len(y) - 1):
        return TsL[i]
    x = np.log(TsL[i - 1:i + 2]); c = np.polyfit(x, y[i - 1:i + 2], 2)
    return float(np.exp(-c[1] / (2 * c[0])))


Tpk = [peak_T(sse_mu[f]) for f in films_mu]
r.true("micro tau(T): thick-film (1 mm) LSSE peaks and decreases towards 300 K", 40.0 < Tpk[0] < 150.0
       and sse_mu[films_mu[0]][-1] < 0.8 * sse_mu[films_mu[0]].max(), f"peak at {Tpk[0]:.0f} K",
       source="Kikkawa et al. 2015: about 75 K (1 mm)")
r.true("micro tau(T): the LSSE peak moves to higher T in thinner films", np.all(np.diff(Tpk) >= 0) and Tpk[-1] > Tpk[0],
       ", ".join(f"{f * 1e6:g} um: {t:.0f} K" for f, t in zip(films_mu, Tpk)), source="Kikkawa et al. 2015, Fig. 7")
rat_mu, rat_c = sig_mu[1] / sig_mu[-1], sig_m[1] / sig_m[-1]
r.true("micro tau(T): sigma_m(5 K)/sigma_m(300 K) closer to the measured 0.14 than with constant tau",
       abs(np.log(rat_mu / 0.14)) < abs(np.log(rat_c / 0.14)), f"{rat_mu:.3f} (constant tau: {rat_c:.3f})",
       source="Cornelissen et al. 2016")
print("micro tau(T): sigma-weighted tau (ps)", np.array2string(tau_mu * 1e12, precision=3))
print("micro tau(T): sigma_m (S/m)", np.array2string(sig_mu, precision=3))
print("micro tau(T): lambda_m (um)", np.array2string(lam_mu * 1e6, precision=3))
for f in films_mu:
    print(f"micro tau(T): film {f * 1e6:g} um sigma_SSE (nV/K)", np.array2string(sse_mu[f] * 1e9, precision=3))

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 3, figsize=(10.5, 6))
fig.delaxes(ax[1, 2])
ax, axm = ax[0], ax[1]
ax[0].loglog(Ts, sig_m / sig_m[-1], "o-", color=COLOR["spin"], ms=3, label=r"constant $\tau$")
ax[0].loglog(TsL, sig_mu / sig_mu[-1], "-", color=COLOR["heat"], label=r"microscopic $\tau(T)$")
ax[0].loglog([5, 293], [0.7 / 5.1, 1.0], "s", color=MUTED, label="YIG, Cornelissen et al. 2016")
ax[0].set_xlabel("T (K)"); ax[0].legend(fontsize=7); ax[0].set_ylabel(r"$\sigma_m(T)/\sigma_m(300\,$K)"); ax[0].set_title("magnon spin conductivity", fontsize=8)
for f, ls in zip(films, ("-", "--", ":")):
    ax[1].loglog(Ts, fixed[f]["sigma_sse"] * 1e9, ls, color=COLOR["spin"], label=f"{f * 1e6:g} µm")
ax[1].set_xlabel("T (K)"); ax[1].set_ylabel(r"$\sigma_{SSE}$ (nV/K)"); ax[1].legend(fontsize=7)
ax[1].set_title(r"LSSE, $\lambda_m$ = 9.4 µm fixed", fontsize=8)
ax[2].semilogx(Ts, lam_T / lam_T[-1], "o-", color=COLOR["spin"], ms=3, label="Gilbert damping (engine)")
ax[2].semilogx(TsL, lam_mu / lam_mu[-1], "-", color=COLOR["heat"], label=r"microscopic $\tau(T)$")
ax[2].semilogx([30, 293], [5.5 / 9.6, 1.0], "s", color=MUTED, label="YIG, Cornelissen et al. 2016")
ax[2].set_ylim(0, max(1.5, 1.1 * float(np.max(lam_mu / lam_mu[-1])))); ax[2].set_xlabel("T (K)"); ax[2].set_ylabel(r"$\lambda_m(T)/\lambda_m(300\,$K)")
ax[2].legend(fontsize=7); ax[2].set_title("magnon relaxation length", fontsize=8)
# microscopic lifetimes
names = list(shares[0])
sty = {"impurities": (MUTED, "-"), "Gilbert": (COLOR["spin"], ":"), "magnon-phonon": (COLOR["heat"], "-"),
       "four-magnon": (COLOR["spin"], "--")}
for k in names:
    axm[0].loglog(TsL, [sh[k] for sh in shares], sty[k][1], color=sty[k][0], label=k)
axm[0].set_xlabel("T (K)"); axm[0].set_ylabel("thermal mean rate (meV)"); axm[0].legend(fontsize=7)
axm[0].set_title("microscopic channels (engines.channels)", fontsize=8)
for f, ls in zip(films_mu, ("-", "--", "-.", ":")):
    y = sse_mu[f]
    axm[1].semilogx(TsL, y / y.max(), ls, color=COLOR["spin"], label=f"{f * 1e6:g} µm")
axm[1].axvline(75, color=MUTED, lw=1, ls=":", label="Kikkawa 2015: 1 mm peak")
axm[1].set_xlabel("T (K)"); axm[1].set_ylabel(r"$\sigma_{SSE}(T)$ / max"); axm[1].legend(fontsize=7)
axm[1].set_title("LSSE with microscopic τ(T)", fontsize=8)
fig.tight_layout()
save_figure(fig, "tutorial_13_temperature", out)
print("T", Ts)
print("sigma_m (S/m)", np.array2string(sig_m, precision=3))
print("lambda_m(T) (um)", np.array2string(lam_T * 1e6, precision=3))
for f in films:
    print(f"film {f * 1e6:g} um fixed lam sigma_SSE (nV/K)", np.array2string(fixed[f]["sigma_sse"] * 1e9, precision=3))
r.finish()
