"""Tutorial 44, part 2: fitting the MnPS3 model to published neutron data (analysis.fitting,
analysis.experimental_data).  Checks:
  * conventions: the package's linear spin-wave theory with the published exchange constants (Wildes et al. 1998,
    converted: J = -2 J_W) against closed forms written here, omega(Gamma) = sqrt(kappa (2 S (3 J1 + 3 J3) + kappa))
    and omega(K) = S (3 J1 + 3 J3 - 9 J2) + kappa (kappa = -K (2S - 1) the anisotropy field), and against the value of
    the published model curve at K read from Fig. 13(a) of Wildes et al., PRB 74, 094422 (2006) (11.12 meV);
  * the fit of J1, J2, J3 and the anisotropy to the digitized dispersion (25 points, Fig. 13 of the 2006 article),
    with Gauss-Newton error bars scaled by the scatter (chi^2/dof), compared with the published J1, J2, J3, H_A;
  * D2 (second-neighbour DMI of the Kane-Mele type): in the collinear Neel state the two magnon branches stay
    degenerate and both shift by S D2 nu(k), nu = sum over the second neighbours of sin(k.b) (odd in k): the corners
    K and K' = -K (J and N) differ by 6 sqrt3 S D2 (closed form against the package) and the edge centre M (P) does
    not move.  Bounds (95 %): (a) the dispersion fit with D2 free; (b) the J/N energies at +-Q of Wildes, Okamoto and
    Xiao, PRB 103, 024424 (2021), Table I, corrected by the same difference at P (a set-up artefact, nu(M) = 0);
    (c) if antiferromagnetic domains mix J and N the peak is a doublet: its width against the resolution.
  * the zone-boundary centres of the 2021 experiment (same crystal, IN8) against the fitted model."""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style  # noqa: E402

from qinetic.analysis import experimental_data as ED           # noqa: E402
from qinetic.analysis import fitting as FT                     # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:                                    # Python < 3.11
    import tomli as tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_44")
with open(os.path.join(HERE, "mnps3.toml"), "rb") as f:
    cfg = tomllib.load(f)
r = Report("Tutorial 44, part 2: MnPS3 exchange constants from published neutron data")
S = cfg["model"]["S"]
P = {"J1": "interaction.0.J", "J2": "interaction.1.J", "J3": "interaction.2.J", "K": "anisotropy.K"}
pub = ED.MNPS3_PUBLISHED["package"]
kappa = lambda K: -K * (2 * S - 1)                             # anisotropy field (quantum_anisotropy = true)
K_POINT = np.array([[4 * np.pi / (3 * np.sqrt(3)), 0.0]])     # h = 2/3
M_POINT = ED.rlu_to_cartesian("h", 1.0)

# ------------------------------------------------------------------ 1. conventions at the published parameters
m0 = C.model_from_config(cfg)
J1, J2, J3 = (pub[n][0] for n in ("J1", "J2", "J3"))
ka = kappa(cfg["anisotropy"]["K"])
w_gamma = FT.magnon_frequencies(m0, np.zeros((1, 2)))[0, 0]
w_K = FT.magnon_frequencies(m0, K_POINT)[0]
r.close("published J's: omega(Gamma) (meV)", w_gamma, np.sqrt(ka * (2 * S * (3 * J1 + 3 * J3) + ka)), rtol=1e-8,
        source="LSWT closed form")
r.close("published J's: omega(K) (meV), both branches", np.max(np.abs(w_K - (S * (3 * J1 + 3 * J3 - 9 * J2) + ka))),
        0.0, atol=1e-8, source="S (3J1 + 3J3 - 9J2) + kappa")
r.close("published J's: omega(K) vs the published curve (meV)", w_K[0], 11.12, atol=0.06,
        source="PRB 74, 094422, Fig. 13(a), read at h = 2/3 (+-0.06)")
r.close("published J's: zone-centre gap (meV)", w_gamma, ED.MNPS3_PUBLISHED["gap"][0], atol=0.01,
        source="0.499(3) meV, g mu_B H_A = 0.0086 meV")

# ------------------------------------------------------------------ 2. fit to the digitized dispersion
d = ED.mnps3_dispersion()
data = [FT.Dispersion(d["k"], d["omega"], d["sigma"])]
x0 = [1.3, 0.05, 0.5, -0.004]                                  # a start away from the published values
fit = FT.fit_parameters(cfg, P, data, x0=x0)                   # error bars scaled by the scatter
vals, errs = fit["values"], fit["stderr"]
r.true(f"fit: chi^2/dof = {fit['chi2_red']:.2f} ({fit['dof']} dof)", fit["success"] and fit["chi2_red"] < 3,
       f"{fit['chi2_red']:.2f}", source="digitization + measurement errors")
for i, n in enumerate(("J1", "J2", "J3")):
    comb = np.hypot(errs[i], pub[n][1])
    r.close(f"fit: {n} = {vals[i]:.3f}({errs[i]:.3f}) meV vs published", vals[i], pub[n][0], atol=2 * comb,
            source=f"{pub[n][0]}({pub[n][1]}); 2 sigma combined")
kf, dkf = kappa(vals[3]), abs(errs[3] * (2 * S - 1))
r.close(f"fit: anisotropy field {kf * 1e3:.2f}({dkf * 1e3:.2f}) ueV vs g mu_B H_A", kf,
        pub["anisotropy_field"][0], atol=2 * np.hypot(dkf, pub["anisotropy_field"][1]), source="0.0086(9) meV")
fit_abs = FT.fit_parameters(cfg, P, data, x0=x0, absolute_sigma=True)
r.true("fit with absolute sigmas: same values", np.allclose(fit_abs["values"], vals, rtol=1e-6),
       f"err(J1) = {fit_abs['stderr'][0]:.3f} meV")

# ------------------------------------------------------------------ 3. D2: what the data allow
cfg_fit = copy.deepcopy(cfg)
for n, v in zip(P, vals):
    FT.set_path(cfg_fit, P[n], v)
# the second-neighbour DMI keeps the two branches degenerate and shifts both by S D2 nu(k) (odd in k): the magnons
# at K and K' = -K (the J and N corners) differ by 2 S D2 |nu(K)| = 6 sqrt3 S D2, those at M are unchanged
D2 = 0.01
c5 = copy.deepcopy(cfg_fit); FT.set_path(c5, "interaction.3.D", D2)
m5 = C.model_from_config(c5)
wK, wKp = FT.magnon_frequencies(m5, K_POINT)[0], FT.magnon_frequencies(m5, -K_POINT)[0]
r.close("D2 = 0.01 meV: splitting of the two branches at K", wK[1] - wK[0], 0.0, atol=1e-9, source="degenerate")
coef = (wK[0] - wKp[0]) / D2
r.close("omega(K) - omega(-K) per unit D2", abs(coef), 2 * S * 3 * np.sqrt(3), rtol=1e-6,
        source="2 S |nu(K)| = 6 sqrt3 S")
wM, wMp = FT.magnon_frequencies(m5, M_POINT)[0, 0], FT.magnon_frequencies(m5, -M_POINT)[0, 0]
r.close("omega(M) - omega(-M), D2 = 0.01 meV", wM - wMp, 0.0, atol=1e-9, source="nu(M) = 0")

# (a) the dispersion fit with D2 free: the [h00] points see S D2 nu(k), the [0k0] points (nu = 0) do not
P5 = dict(P, D2="interaction.3.D")
fit5 = FT.fit_parameters(cfg_fit, P5, data, x0=list(vals) + [0.002])
D2_fit, dD2_fit = fit5["values"][-1], fit5["stderr"][-1]
D2_disp = abs(D2_fit) + 1.96 * dD2_fit
r.close(f"dispersion fit with D2 free: D2 = {D2_fit * 1e3:.1f}({dD2_fit * 1e3:.1f}) ueV, consistent with 0",
        D2_fit, 0.0, atol=2 * dD2_fit, source="2 sigma")
# (b) the J/N centres of the 2021 experiment: omega(-Q) - omega(+Q), minus the same difference at P (an artefact of
#     the set-up, since nu(M) = 0; Wildes et al. 2021)
zb = ED.mnps3_zone_boundary()
def asym(h):
    rows = [row for row in zb["table"] if abs(row[0] - h) < 1e-9]
    d = np.array([row[2][0] - row[3][0] for row in rows]); e = np.array([np.hypot(row[2][1], row[3][1]) for row in rows])
    w = 1 / e ** 2
    return np.sum(w * d) / np.sum(w), 1 / np.sqrt(np.sum(w))
(aJ, eJ), (aP, eP) = asym(4 / 3), asym(1.0)
delta, ddelta = aJ - aP, np.hypot(eJ, eP)
D2_centre = (abs(delta) + 1.96 * ddelta) / abs(coef)
r.close(f"IN8 J/N asymmetry corrected by P: {delta * 1e3:.0f}({ddelta * 1e3:.0f}) ueV, consistent with 0", delta, 0.0,
        atol=2 * ddelta, source="PRB 103, 024424, Table I")
# (c) if antiferromagnetic domains mix J and N, the peak is a doublet split by |coef| D2: widths vs resolution
JN = [row for row in zb["table"] if row[0] > 1.2]
widths = [x[0] for row in JN for x in row[4:]]
werr = [x[1] for row in JN for x in row[4:]]
res = zb["resolution_calc"] + (zb["elastic_width_measured"][0] - zb["elastic_width_calc"])
res_err = zb["elastic_width_measured"][1]
bound = FT.unresolved_splitting_bound(widths, werr, res, res_err)
D2_width = bound["delta_max"] / abs(coef)
r.true(f"95 % bound from the J/N centres: |D2| < {D2_centre * 1e3:.1f} ueV", D2_centre < 0.01,
       f"(widths, if domains mix J and N: {D2_width * 1e3:.1f} ueV; dispersion fit: {D2_disp * 1e3:.0f} ueV)",
       source="Wildes et al. 2021: 'substantially less than 0.01 meV'")
r.true("width bound: no excess width over the resolution", abs(bound["excess"]) < 2 * bound["excess_err"],
       f"W = {bound['width_mean']:.3f}({bound['width_mean_err']:.3f}), W_res = {res:.3f}({res_err:.2f}) meV",
       source="PRB 103, 024424, Table I")

# ------------------------------------------------------------------ 4. the 2021 zone-boundary centres
mfit = C.model_from_config(cfg_fit)
for h, label, pt in ((4 / 3, "J/N (K)", K_POINT), (1.0, "P (M)", M_POINT)):
    cen = [x[0] for row in zb["table"] if abs(row[0] - h) < 1e-9 for x in row[2:4]]
    pred = FT.magnon_frequencies(mfit, pt)[0, 0]
    r.close(f"2021 IN8 centre at {label} (meV) vs fitted model", float(np.mean(cen)), pred, atol=0.45,
            source="within half the resolution width (0.9 meV)")

# ------------------------------------------------------------------ reference figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.2), gridspec_kw=dict(width_ratios=[1.6, 1]))
xpath = lambda dirs, q: np.where(dirs == "h", q, 2.0 - q)       # [h00] 0 -> 1, then [0k0] 1 -> 0
hh = np.linspace(0, 1, 120)
kc = np.r_[ED.rlu_to_cartesian("h", hh), ED.rlu_to_cartesian("k", hh[::-1])]
xc = np.r_[hh, 2 - hh[::-1]]
m_pub = C.model_from_config(cfg)
ax[0].plot(xc, FT.magnon_frequencies(m_pub, kc)[:, 0], color=MUTED, lw=2.5, label="published J's (1998)")
ax[0].plot(xc, FT.magnon_frequencies(mfit, kc)[:, 0], color=COLOR["spin"], lw=1.5, label="this fit")
ax[0].errorbar(xpath(d["direction"], d["q_rlu"]), d["omega"], d["sigma"], fmt="o", ms=3, mfc="none", color=INK,
               lw=0.8, label="data (digitized)")
for xv in (2 / 3, 1.0):
    ax[0].axvline(xv, color=MUTED, lw=0.6, ls="--")
ax[0].set_xticks([0, 2 / 3, 1, 2]); ax[0].set_xticklabels(["Γ", "K", "M", "Γ"])
ax[0].set_ylabel("ħω (meV)"); ax[0].legend(fontsize=7, loc="lower center")
ax[0].set_title("MnPS$_3$ magnons: Wildes et al. (1998), via PRB 74, 094422", fontsize=8)
names = ["J/N centres\n(IN8 2021)", "J/N widths\n(domains)", "dispersion fit\n(1998 data)", "Wildes et al.\n2021 (text)"]
vals_b = [D2_centre, D2_width, D2_disp, 0.01]
ax[1].barh(range(4), vals_b, color=[COLOR["spin"]] * 3 + [MUTED], height=0.5)
ax[1].set_xscale("log"); ax[1].set_yticks(range(4)); ax[1].set_yticklabels(names, fontsize=7)
ax[1].set_xlabel("95 % upper bound on |D$_2$| (meV)")
ax[1].set_title("second-neighbour DMI", fontsize=8)
fig.tight_layout()
save_figure(fig, "tutorial_44_mnps3_fit", out)

print(f"fit: J1 = {vals[0]:.3f}({errs[0]:.3f}), J2 = {vals[1]:.3f}({errs[1]:.3f}), J3 = {vals[2]:.3f}({errs[2]:.3f}) meV, "
      f"K = {vals[3]:.5f}({errs[3]:.5f}) meV, kappa = {kf * 1e3:.2f}({dkf * 1e3:.2f}) ueV")
print("correlation:\n", np.round(fit["correlation"], 2))
print(f"D2: fit {D2_fit:.2e}({dD2_fit:.1e}); bounds fit {D2_disp:.2e}, centres {D2_centre:.2e}, widths {D2_width:.2e} meV; "
      f"coef {coef:.4f}; asym J/N {aJ:.4f}({eJ:.4f}), P {aP:.4f}({eP:.4f}); width excess {bound['excess']:.3f}"
      f"({bound['excess_err']:.3f}) meV^2")
print("correlation with D2:\n", np.round(fit5["correlation"], 2))
r.finish()
