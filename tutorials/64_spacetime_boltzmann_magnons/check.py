"""Tutorial 64: the space-time Boltzmann equation (qinetic.engines.spacetime).
  1. Gray model (one speed v, one conserving rate gamma): chi(q, omega) against the closed form of C. Hua and
     A. J. Minnich, PRB 89, 094302 (2014), Eqs. 7-8 (3D); the diffusion pole Gamma(q) = gamma (1 - x cot x),
     x = q v / gamma (3D, derived in the README); the static relaxation length of the 2D model with a relaxing rate.
  2. Lattice magnons with the package's collision operators (square-lattice ferromagnet, Born four-magnon + exchange-
     striction phonons + Gilbert damping, as tutorial 52): q -> 0 against LinearBoltzmann and Lifetimes; the relaxon
     diffusion constant against the Einstein relation D = sigma / chi; the slowest relaxon rate against the average
     Gilbert rate; the diffusive length sqrt(D / Gamma) against the exact longest relaxation length; the three
     solution methods against each other; a 2D point-source map.
  3. YIG at room temperature (the 3D acoustic branch of experiments.yig_magnons): the nonlocal decay length against
     L. J. Cornelissen et al., Nat. Phys. 11, 1022 (2015) and the drift-diffusion length of L. J. Cornelissen,
     K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB 94, 014412 (2016).
Writes docs/images/tutorial_64_spacetime_boltzmann_magnons.png."""
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import channels as CH                    # noqa: E402
from qinetic.engines import lifetimes as LT                   # noqa: E402
from qinetic.engines import magnon_interactions as MI         # noqa: E402
from qinetic.engines import spacetime as STB                  # noqa: E402
from qinetic.engines import time_dependent as TD              # noqa: E402
from qinetic.experiments.yig_magnons import YIGMagnons        # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_64")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 64: space-time Boltzmann equation (gray closed forms, lattice magnons, YIG nonlocal decay)")
fig = {}


def stamp(what):
    print(f"[{time.time() - t0:7.1f} s] {what}", flush=True)


# ====================================================================== 1. gray model: closed forms
gp = cfg["gray"]
v0, gam = gp["v"], gp["gamma"]
tau = 1.0 / gam


def gray(dim, n, gamma_r=0.0):
    st = STB.isotropic_states(np.array([1.0]), np.array([1.0]), lambda k: 0 * k, lambda k: v0 + 0 * k, n, dim)
    w = st["measure"] / st["measure"].sum()
    C = STB.conserving_relaxation(w, gam, "number") + np.diag(w * gamma_r)
    return STB.SpaceTimeBoltzmann(C, w, st["v"]), w


def hua_minnich(Kn, xi):
    """tau A / (1 - A), A = (i / 2 Kn) log((xi tau + Kn + i) / (xi tau - Kn + i)) (Hua and Minnich 2014, Eqs. 7-8,
    one phonon group: the gray limit)."""
    A = 1j / (2 * Kn) * np.log((xi * tau + Kn + 1j) / (xi * tau - Kn + 1j))
    return tau * A / (1 - A)


g3, w3 = gray(3, gp["n_angles_3d"])
Kn = np.asarray(gp["Kn"], float)
wt = np.asarray(gp["omega_tau"], float) / tau
chi3 = g3.response(w3, w3, Kn / (v0 * tau), wt, method="relaxon")
ref3 = np.array([[hua_minnich(k, x) for x in wt] for k in Kn])
r.close("gray 3D: max |chi(q, omega) / Hua-Minnich - 1| (Kn 0.1-3, omega tau 0-1)",
        float(np.max(np.abs(chi3 / ref3 - 1))), 0.0, atol=1e-8, source="Hua and Minnich 2014, Eqs. 7-8")
D3 = g3.relaxon_diffusion()
r.close("gray 3D: relaxon D / (v^2 / 3 gamma)", D3["D"] / (v0 ** 2 / (3 * gam)), 1.0, rtol=1e-10,
        source="kinetic theory")
xp = np.asarray(gp["Kn_pole"], float)
pole = g3.slowest_mode(xp * gam / v0)["mu"]
pole_ref = gam * (1 - xp / np.tan(xp))
r.close("gray 3D: max |Gamma(q) / gamma (1 - x cot x) - 1| (diffusion pole, x < pi/2)",
        float(np.max(np.abs(pole.real / pole_ref - 1))), 0.0, atol=1e-6, source="closed form (README)")
r.close("gray 3D: max |Im Gamma(q)| / gamma (no drift)", float(np.max(np.abs(pole.imag))) / gam, 0.0, atol=1e-10,
        source="inversion symmetry")
gr = gp["gamma_r"]
g2, w2 = gray(2, gp["n_angles_2d"], gr)
lam2 = v0 / np.sqrt(gr * (2 * gam + gr))
L2 = g2.relaxation_lengths(w2, w2)
r.close("gray 2D: longest relaxation length / v / sqrt(gamma_r (2 gamma + gamma_r))", L2["longest"] / lam2, 1.0,
        rtol=1e-9, source="static pole q = i / lambda (README)")
r.close("gray 2D: diffusive sqrt(D / Gamma) / exact length", g2.relaxon_diffusion()["length"] / L2["longest"], 1.0,
        rtol=0.02, source="diffusion limit (gamma_r << gamma)")
Kp = np.logspace(-2, 1.5, 60)
fig["gray"] = dict(Kn=Kn, chi=chi3[:, 0], Kp=Kp, chi_line=np.array([hua_minnich(k, 0.0) for k in Kp]),
                   chi_eng=g3.response(w3, w3, Kp / (v0 * tau), [0.0], method="relaxon")[:, 0],
                   xp=np.linspace(0.02, 1.55, 80), D=D3["D"])
stamp("1 gray model")

# ====================================================================== 2. lattice magnons, the package's channels
mg = cfg["magnons"]
fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
mmod = CH.ferromagnet_model(fm)
Tm = mg["T"]
sm = LT.grid_states(mmod, mg["N"], (0.0, mg["window"]), mg["sigma"], shift=0.5, pad=0.0)
phm = build_phonons(mmod.lattice, [1.0], [(0, 0, a, bb, spring_block([a, bb], kL=mg["kL"], kT=mg["kT"]))
                                          for a, bb in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")
mp = CH.magnon_phonon_channel(mmod, phm, mg["dJ"], 1.0, [(0, 0, 1, 0), (0, 0, 0, 1)], sm, Tm, mg["sigma"],
                              shift=0.5, window=(0.0, mg["window"]))
pat = lambda k, T: CH.default_patches(fm, k, T, n_q=6, n_kp=12)
ch4 = CH.FourMagnonChannel(fm, Tm, patches=pat, scale=mg["scale_4m"])
alpha = mg["alpha"]
life0 = LT.Lifetimes(sm, {"4m": ch4, "mp": mp}, T=Tm)                         # magnon number conserved
life = LT.Lifetimes(sm, {"4m": ch4, "mp": mp, "gilbert": LT.GilbertDamping(alpha)}, T=Tm)
stb0 = STB.SpaceTimeBoltzmann.from_lifetimes(life0)
stb = STB.SpaceTimeBoltzmann.from_lifetimes(life)
print(f"magnon states P = {sm.P}")
vec = STB.lifetimes_vectors(life)
bN, oN = vec["number"]
bJ, oJ = vec["number_current"]
lb = TD.LinearBoltzmann.from_lifetimes(life)
om = np.asarray(mg["omegas"], float)
chiN = stb.response(oN, bN, [0.0], om)[0]
r.close("magnons: max |chi_NN(q = 0, omega) / LinearBoltzmann.ac - 1|",
        float(np.max(np.abs(chiN / lb.ac(oN, bN, om) - 1))), 0.0, atol=1e-9, source="bulk kinetics (tutorial 52)")
r.close("magnons: chi_JJ(q = 0, omega = 0) / Lifetimes.conductivity (number)",
        stb.response(oJ[0], bJ[0], [0.0], [0.0])[0, 0].real / life.conductivity(Tm, "number")[0, 0], 1.0,
        rtol=1e-6, source="static Boltzmann solution (Lifetimes eta = 1e-9)")
r.equal("magnons, 4m + phonons: conserved quantities (zero relaxons)", int(np.sum(stb0.relaxons()["zero"])), 1,
        source="only the magnon number")
chi_static = float(np.sum(oN))
D0 = stb0.relaxon_diffusion()
sigN = life0.conductivity(Tm, "number")[0, 0]
r.close("magnons: relaxon D (Eq. 5) / Einstein sigma_N / chi_N", D0["D"] / (sigN / chi_static), 1.0, rtol=1e-6,
        source="Einstein relation")
qs = np.asarray(mg["q"], float)
q_small = 1e-2 * np.sqrt(D0["gap"] / D0["D"])                 # D q^2 = 1e-4 x the next relaxon rate
r.close("magnons: D(q) of the diffusion pole at D q^2 = 1e-4 gap / relaxon D",
        stb0.slowest_mode([q_small])["D"][0] / D0["D"], 1.0, rtol=1e-3,
        source="diffusion pole Gamma(q) = D q^2")
wm = sm.weights(Tm)
Gmu = float(np.sum(wm * 2 * alpha * sm.E) / np.sum(wm))
Dg = stb.relaxon_diffusion()
r.close("magnons + Gilbert: slowest rate / sum w 2 alpha E / sum w", Dg["Gamma"] / Gmu, 1.0, rtol=3e-2,
        source="first-order perturbation (tutorial 52)")
Lg = stb.relaxation_lengths(oN, bN)
r.close("magnons + Gilbert: sqrt(D / Gamma) / exact longest relaxation length", Dg["length"] / Lg["longest"], 1.0,
        rtol=2e-2, source="diffusion limit of the exact Green's function")
qm = np.asarray(mg["q"], float)[:6]
w_t = om[om > 0]
a1 = stb.response(oN, bN, qm, w_t, method="relaxon")
a2 = stb.response(oN, bN, qm, w_t, method="direct")
a3 = stb.response(oN, bN, qm, w_t, method="pencil")
r.close("magnons: max |relaxon / direct - 1|, |pencil / direct - 1|",
        float(max(np.max(np.abs(a1 / a2 - 1)), np.max(np.abs(a3 / a2 - 1)))), 0.0, atol=1e-8,
        source="three solution methods")
box = 8.0 * Lg["longest"]
x2, y2, rho2 = stb.profile_2d_fft(oN, bN, box, mg["fft_points"])
chi00 = stb.response(oN, bN, [0.0], [0.0])[0, 0].real
r.close("magnons: 2D point source, int rho d^2r / chi(0, 0)", float(rho2.sum() * (box / mg["fft_points"]) ** 2 / chi00),
        1.0, rtol=1e-10, source="sum rule")
r.close("magnons: 2D map, max |rho(x, y) - rho(y, x)| / max rho", float(np.max(np.abs(rho2 - rho2.T)) / rho2.max()),
        0.0, atol=1e-8, source="square-lattice symmetry")
print(f"magnons: D = {D0['D']:.4g}, Gamma_mu = {Dg['Gamma']:.4g} (Gilbert average {Gmu:.4g}), "
      f"lambda = {Lg['longest']:.4g} lattice units (diffusive {Dg['length']:.4g})")
eff = stb0.effective_diffusion(oN, bN, qs)
r.close(f"magnons: static D_eff(q = {qs[0]:g}) / relaxon D", eff["D_eff"][0] / D0["D"], 1.0, rtol=1e-3,
        source="diffusive limit of the static response")
fig["mag"] = dict(q=qs, D=eff["D_eff"] / D0["D"], x=x2, rho=rho2, lam=Lg["longest"])
stamp("2 lattice magnons")

# ====================================================================== 3. YIG at room temperature
y = cfg["yig"]
Ty = y["T"]
KB = 1.380649e-23
model = YIGMagnons(L_b=y["film"]).calibrate(y["sigma_m"], Ty, y["lambda_m"])     # inputs: b, alpha_mr fitted
print(f"YIG inputs fitted by drift diffusion: b = {model.b:.4g} (to sigma_m), alpha_mr = {model.alpha_mr:.4g} "
      f"(to lambda_m)")
grid = replace(model, n_k=y["n_k"])
k, wk = grid.k_grid()
st = STB.isotropic_states(k, wk, grid.energy, grid.velocity, y["n_angles"], 3)
x = st["E"] / (KB * Ty)
w_y = st["measure"] * np.exp(-x) / (-np.expm1(-x)) ** 2
w_y = w_y / w_y.max()
v_y = st["v"] * 1e-6                                                       # m/s -> um/ps


def yig_solver(mod):
    """Elastic channels (boundaries, floor) conserve the number on every energy shell, the magnon-phonon channel
    the total number (phonons in equilibrium at T), the Gilbert-like channel relaxes it.  Rates in 1/ps."""
    rr = mod.rates(k, Ty)
    sh = st["shell"]
    el = (rr["boundary"] + rr["floor"])[sh] * 1e-12
    C = STB.conserving_relaxation(w_y, el, st["X_shell"]) \
        + STB.conserving_relaxation(w_y, rr["phonon"][sh] * 1e-12, "number") + np.diag(w_y * rr["number"][sh] * 1e-12)
    return STB.SpaceTimeBoltzmann(C, w_y, v_y, tol=0.0)        # rates span ~13 decades: keep every positive one


sy = yig_solver(model)
lam_dd = grid.coefficients(Ty).lambda_m * 1e6
# golden_rtol of the YIG rows: the relaxon rates span ~13 decades, so the eigen-decomposition (and the lengths from
# it) is reproducible only to ~1e-6 between runs and machines
GR_YIG = 1e-4
Ly = sy.relaxation_lengths(w_y, w_y)
Dy = sy.relaxon_diffusion()
print(f"YIG: relaxon rates {sy.rates.min():.3g} ... {sy.rates.max():.3g} 1/ps; longest lengths (um) / weights: "
      + ", ".join(f"{a:.3g}/{b:.2g}" for a, b in zip(Ly["lengths"][:6], np.real(Ly["weight"][:6]))))
d = np.asarray(y["distances"], float)
prof, _ = sy.profile_1d(w_y, w_y, d)
fr = (d >= y["fit_range"][0]) & (d <= y["fit_range"][1])
lam_fit = -1.0 / np.polyfit(d[fr], np.log(prof[fr]), 1)[0]
lam_exp, lam_err = y["lambda_m"] * 1e6, y["lambda_err"] * 1e6
r.close("YIG: decay length of the profile (fit 10-40 um, um; alpha_mr was fitted to it: consistency)", lam_fit,
        lam_exp, rtol=lam_err / lam_exp, source="Nat. Phys. 11, 1022 (2015): 9.4 +- 0.6 um", golden_rtol=GR_YIG)
r.close("YIG: longest relaxation length / drift-diffusion sqrt(sigma_N / R) (same grid)", Ly["longest"] / lam_dd,
        1.0, rtol=1e-3, source="CPBDW 2016 diffusion theory", golden_rtol=GR_YIG)   # alpha_mr rates ~1e-6 of the conserving ones
r.close("YIG: relaxon sqrt(D / Gamma) / drift-diffusion length", Dy["length"] / lam_dd, 1.0, rtol=1e-3,
        source="CPBDW 2016 diffusion theory", golden_rtol=GR_YIG)
sf = yig_solver(replace(model, alpha_mr=y["alpha_fmr"]))
Lf = sf.relaxation_lengths(w_y, w_y)
prof_f, _ = sf.profile_1d(w_y, w_y, d)
r.true("YIG, FMR damping alpha = 1e-4 (no fit): lambda inside the CPBDW 2016 estimate 0.1-1 um",
       0.1 <= Lf["longest"] <= 1.0, f"{Lf['longest']:.3f} um", source="PRB 94, 014412 (2016), Sec. II D 3")
print(f"YIG: lambda (space time) = {Ly['longest']:.3f} um, relaxon sqrt(D/Gamma) = {Dy['length']:.3f} um, "
      f"drift diffusion = {lam_dd:.3f} um, fit 10-40 um = {lam_fit:.3f} um (measured {lam_exp} +- {lam_err})")
print(f"YIG prediction with the FMR damping alpha = {y['alpha_fmr']:g} instead of the fitted alpha_mr: "
      f"lambda = {Lf['longest']:.3f} um (measured {lam_exp} um; not a check)")
print(f"YIG: second-longest length {Ly['lengths'][1]:.3f} um; near-field ratio rho(0.5 um) / "
      f"[A exp(-0.5 / lambda)] = {prof[0] / (prof[fr][0] * np.exp((d[fr][0] - d[0]) / Ly['longest'])):.3f}")
fig["yig"] = dict(d=d, prof=prof, prof_f=prof_f, lam=Ly["longest"], lam_dd=lam_dd, lam_f=Lf["longest"])
stamp("3 YIG")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
f, ax = plt.subplots(1, 4, figsize=(15, 3.4))
g = fig["gray"]
Dq2 = g["D"] * (g["Kp"] * gam / v0) ** 2
ax[0].semilogx(g["Kp"], 1.0 / (g["chi_line"].real * Dq2), color=MUTED, lw=2.5, label="Hua & Minnich 2014 (gray)")
ax[0].semilogx(g["Kp"], 1.0 / (g["chi_eng"].real * Dq2), "--", color=COLOR["heat"], lw=1.2, label="engine")
xp_ = g["xp"]
ax[0].semilogx(xp_, 3 * (1 - xp_ / np.tan(xp_)) / xp_ ** 2, ":", color=INK, lw=1.2, label=r"pole $\Gamma(q)/Dq^2$")
ax[0].set_xlabel(r"$q\Lambda$"); ax[0].set_ylabel(r"$D_{\rm eff}/D$")
ax[0].set_title("(a) gray model: diffusive to ballistic", fontsize=9); ax[0].legend(fontsize=7)
mgf = fig["mag"]
ax[1].loglog(mgf["q"], mgf["D"], "o-", color=COLOR["spin"], ms=3, lw=1.2)
ax[1].set_xlabel("q (1/lattice unit)"); ax[1].set_ylabel(r"$D_{\rm eff}(q)/D$")
ax[1].set_title("(b) magnons (4m + phonons): diffusive to ballistic", fontsize=9)
ext = [mgf["x"][0], mgf["x"][-1], mgf["x"][0], mgf["x"][-1]]
im = ax[2].imshow(np.log10(np.maximum(mgf["rho"].T, mgf["rho"].max() * 1e-6)), origin="lower", extent=ext,
                  cmap="Blues")
ax[2].set_xlabel("x"); ax[2].set_ylabel("y")
ax[2].set_title(rf"(c) point source, $\lambda$ = {mgf['lam']:.0f}: log$_{{10}}\,\delta n$", fontsize=9)
f.colorbar(im, ax=ax[2], fraction=0.046)
yy = fig["yig"]
dd = np.linspace(0.3, yy["d"].max(), 200)
n0 = yy["prof"][yy["d"] == 10.0][0] if np.any(yy["d"] == 10.0) else yy["prof"][0]
ax[3].semilogy(yy["d"], yy["prof"] / n0, "o-", color=COLOR["spin"], ms=3, lw=1.2, label="space-time Boltzmann")
ax[3].semilogy(dd, np.exp(-(dd - 10.0) / lam_exp), "--", color=MUTED, lw=1.2,
               label=rf"$e^{{-d/\lambda}}$, $\lambda$ = {lam_exp} µm (exp.)")
ax[3].semilogy(yy["d"], yy["prof_f"] / n0, ":", color=COLOR["spin"], lw=1.2,
               label=rf"FMR $\alpha$: $\lambda$ = {yy['lam_f']:.2f} µm")
ax[3].set_ylim(1e-3, 1e2)
ax[3].set_xlabel("d (µm)"); ax[3].set_ylabel(r"$\delta n(d)/\delta n(10\,\mu m)$")
ax[3].set_title("(d) YIG, 300 K: nonlocal decay", fontsize=9); ax[3].legend(fontsize=7)
f.tight_layout()
save_figure(f, "tutorial_64_spacetime_boltzmann_magnons", out)
stamp("figure")
r.finish()
