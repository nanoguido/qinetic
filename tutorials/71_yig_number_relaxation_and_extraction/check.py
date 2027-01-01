"""Tutorial 71: magnon-number relaxation of YIG from number-nonconserving channels (experiments.yig_number_relaxation)
and the joint re-extraction of sigma_m, lambda_m and g_s from the nonlocal data (experiments.nonlocal_extraction).
  1. Checks of the golden-rule rates against independent parametrizations of the energy shell (isotropic band:
     spherical shell for the splitting, analytic roots for the confluence and the two-magnon -> phonon process),
     detailed balance R_split = R_conf / 2 on the dipolar band, and the golden-rule limit of the damped conversion.
  2. Rates per channel against the Gilbert form and the film-boundary rate.
  3. Number relaxation R(T), alpha_eq(T) and lambda_m(T) (drift diffusion and space time) against L. J. Cornelissen,
     J. Shan and B. J. van Wees, PRB 94, 180402(R) (2016), and the alpha_mr that the fits need.
  4. The nonlocal signal R_nl(d, T) read off their Fig. 2a, refitted with sigma_m, lambda_m and g_s free (their 2D
     drift-diffusion model, experiments.nonlocal_pt.lateral_nonlocal), the Delta chi^2 region in (sigma_m, g_s), the
     profile at the theory sigma_m of tutorial 68, and fits with the space-time profile of the theory medium.
Writes docs/images/tutorial_71_yig_number_relaxation_and_extraction.png."""
import csv
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.constants import e as E_CHARGE, hbar as HBAR, k as K_B

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.experiments import nonlocal_extraction as NX                   # noqa: E402
from qinetic.experiments.yig_magnons import B_PAR_YIG, B_PERP_YIG, YIGMagnons  # noqa: E402
from qinetic.experiments.yig_number_relaxation import (PRE, NumberChannels, YIGNumberRelaxation,  # noqa: E402
                                                       three_magnon_vertex)

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_71")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 71: YIG magnon-number relaxation and the nonlocal extraction")
SRC = "Cornelissen, Shan, van Wees 2016"
ch, tr, sp, ck, dat, ex = (cfg[k] for k in ("channels", "medium", "spacetime", "checks", "data", "extraction"))
film = tr["film"]
grid = dict(n_k=tr["n_k"], n_q=tr["n_q"], n_4m=tr["n_4m"], L_b=film)
lit = YIGMagnons.literature(**grid)
nc = NumberChannels(model=lit, n_theta=ch["n_theta"], n_x=ch["n_x"], n_beta=ch["n_beta"])


def stamp(what):
    print(f"[{time.time() - t0:6.1f} s] {what}", flush=True)


def read_csv(name):
    with open(os.path.join(HERE, dat[name])) as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def frame(ct):
    st = math.sqrt(1 - ct ** 2)
    return np.array([st, 0, ct]), np.array([ct, 0, -st]), np.array([0.0, 1, 0])


def sphere(n_c, n_phi):
    c, wc = np.polynomial.legendre.leggauss(n_c)
    ph = 2 * math.pi * (np.arange(n_phi) + 0.5) / n_phi
    C, P = np.meshgrid(c, ph, indexing="ij")
    return C, np.sqrt(1 - C ** 2), P, wc[:, None] * (2 * math.pi / n_phi) * np.ones_like(P)


# ====================================================================== 1. checks of the golden rule
iso = replace(nc, dipolar=False, n_x=96, n_beta=24)
m, Om, nu = lit, nc.Om, lit.nu
occ = lambda kv, T: iso.occupation(iso.energy(kv), T)
ns = ck["n_sphere"]
# splitting: shell |k1 - p/2| = r, r^2 = p^2/4 - gap/2D, Jacobian r / 4D
p, T, ct = ck["split"]
e3, e1, e2 = frame(ct)
pv = p * e3
rr = math.sqrt(p ** 2 / 4 - m.gap / (2 * m.D))
C, S, P, W = sphere(max(ns // 4, 100), 96)
n = C[..., None] * e3 + S[..., None] * (np.cos(P)[..., None] * e1 + np.sin(P)[..., None] * e2)
k1, k2 = pv / 2 + rr * n, pv / 2 - rr * n
V = three_magnon_vertex(k1, Om, nu) + three_magnon_vertex(k2, Om, nu)
ref = PRE * 0.5 * rr / (4 * m.D) * np.sum(W * np.abs(V) ** 2 * (1 + occ(k1, T)) * (1 + occ(k2, T)) / (1 + occ(pv, T)))
r.close("three-magnon splitting / spherical-shell integral", iso.split_rate([p], T, [ct])[0, 0] / ref, 1.0, 5e-3,
        source="isotropic band, shell centred on p/2")
# confluence: k' = gap / (2 D k cos), int d^3k' delta = int dk' dphi k' / 2Dk
k, T, ct = ck["confluence"]
e3, e1, e2 = frame(ct)
kv = k * e3
kmin, kmax = m.gap / (2 * m.D * k), min(m.k_D, math.sqrt(60 * K_B * T / m.D))
u, wu = np.polynomial.legendre.leggauss(400)
kp = np.exp(math.log(kmin) + (math.log(kmax) - math.log(kmin)) * (u + 1) / 2)
wk = (math.log(kmax) - math.log(kmin)) / 2 * wu * kp
phi = 2 * math.pi * (np.arange(64) + 0.5) / 64
cg = m.gap / (2 * m.D * k * kp)
K = kp[:, None, None] * (cg[:, None, None] * e3 + np.sqrt(1 - cg ** 2)[:, None, None]
                         * (np.cos(phi)[None, :, None] * e1 + np.sin(phi)[None, :, None] * e2))
V = three_magnon_vertex(kv, Om, nu) + three_magnon_vertex(K, Om, nu)
o = occ(K, T) * (1 + occ(kv + K, T)) / (1 + occ(kv, T))
ref = PRE * np.sum((wk * kp / (2 * m.D * k))[:, None] * (2 * math.pi / 64) * np.abs(V) ** 2 * o)
r.close("three-magnon confluence / analytic-root integral", iso.confluence_rate([k], T, [ct])[0, 0] / ref, 1.0, 5e-3,
        source="isotropic band, k' = gap / (2 D k cos)")
# two magnons -> phonon: at fixed |q| the energy delta fixes cos(q, k) analytically (linear in cos for the isotropic
# band), Jacobian 2 D q k; trapezoid in |q| on a fine linear grid (no bisection, no interval search)
k, T, ct = ck["anomalous"]
e3, e1, e2 = frame(ct)
kv = k * e3
phi = 2 * math.pi * (np.arange(64) + 0.5) / 64
tot = 0.0
for c, nb in ((m.c_L, 1), (m.c_T, 2)):
    hc = HBAR * c
    q = np.linspace(1e-4 * k, min(1.01 * (hc + 2 * m.D * k) / m.D, iso.q_max), ck["n_q_ref"])
    cs = (2 * m.gap + 2 * m.D * k ** 2 + m.D * q ** 2 - hc * q) / (2 * m.D * q * k)
    ok1 = np.abs(cs) < 1
    csc = np.clip(cs, -1, 1)
    qh = csc[:, None, None] * e3 + np.sqrt(1 - csc ** 2)[:, None, None] * (np.cos(phi)[None, :, None] * e1
                                                                            + np.sin(phi)[None, :, None] * e2)
    if nb == 1:
        pols = [qh]
    else:
        zc = np.cross(np.array([0, 0, 1.0]), qh)
        zc /= np.linalg.norm(zc, axis=-1)[..., None]
        pols = [zc, np.cross(qh, zc)]
    A2 = sum(np.abs(B_PAR_YIG * (qh[..., 0] * e[..., 0] - qh[..., 1] * e[..., 1])
                    - 1j * B_PERP_YIG * (qh[..., 0] * e[..., 1] + qh[..., 1] * e[..., 0])) ** 2 for e in pols)
    kk2 = np.linalg.norm(q[:, None, None] * qh - kv, axis=-1)
    M2 = nu ** 2 * HBAR * q[:, None] * A2 / (2 * m.rho * c)
    oc = iso.occupation(m.gap + m.D * kk2 ** 2, T) * (1 + iso.occupation(hc * q, T))[:, None] \
        / (1 + iso.occupation(m.gap + m.D * k ** 2, T))
    f = np.where(ok1[:, None] & (kk2 <= m.k_D), q[:, None] ** 2 / (2 * m.D * q[:, None] * k) * M2 * oc, 0.0)
    fq = np.sum(f, axis=1) * 2 * math.pi / 64
    tot += float(np.sum(0.5 * (fq[1:] + fq[:-1]) * np.diff(q)))
r.close("two magnons -> phonon (B_par, B_perp anomalous) / analytic-cosine integral",
        iso.anomalous_rate([k], T, [ct])[0, 0] / (PRE * tot), 1.0, 2e-3, source="isotropic band, LA + 2 TA")
db = replace(nc, n_theta=4).relaxation(30.0, n_k=20)
r.close("detailed balance: sum w Gamma_split / (sum w Gamma_conf / 2), dipolar band, 30 K",
        db["R"]["split"] / db["R"]["conf_half"], 1.0, 0.05, source="each process once from the parent, twice merging")
ncv = replace(nc, n_theta=6, gamma_ph=ck["conversion_gamma"])
Tc = ck["conversion_T"]
ctc, wcc = ncv._directions()
kc = np.linspace(2.5e8, 1.6e9, ck["n_conv"])
Gc = ncv.conversion_rate(kc, Tc, ctc)
pc, _, _, _ = ncv._frames(kc, ctc)
xc = ncv.energy(pc).reshape(Gc.shape) / (K_B * Tc)
fc = kc ** 2 / (2 * math.pi ** 2) * ((np.exp(-xc) / np.expm1(-xc) ** 2 / (K_B * Tc) * Gc) @ wcc)
Rc = float(np.sum(0.5 * (fc[1:] + fc[:-1]) * np.diff(kc)))
r.close("magnon-phonon conversion, gamma_ph >> g: R / golden-rule limit", Rc / ncv.relaxation_conversion_golden(Tc, 6),
        1.0, 0.03, source="Lorentzian -> 2 pi g^2 delta(w_m - c k)")
stamp("checks")

# ====================================================================== 2. rates per channel
print("\nRates (1/s), direction averaged; Gilbert alpha = 1e-4; boundary v / 210 nm")
rate_tab = {}
for T in (30.0, 293.0):
    kT = math.sqrt(K_B * T / lit.D)
    kk = np.array([0.1, 1.0]) * kT
    rt = nc.rates(kk, T)
    rate_tab[T] = rt
    for i, f in enumerate((0.1, 1.0)):
        print(f"  T = {T:5g} K, k = {f:g} k_T: split {rt['split'][i]:.3g}, conf {rt['conf'][i]:.3g}, "
              f"anomalous {rt['anomalous'][i]:.3g}, conversion {rt['conversion'][i]:.3g}, "
              f"Gilbert {2e-4 * lit.energy(kk[i]) / HBAR:.3g}, boundary {lit.velocity(kk[i]) / film:.3g}")
r.close("three-magnon linewidth (split + conf) at k_T, 293 K (1/s)", rate_tab[293.0]["split"][1]
        + rate_tab[293.0]["conf"][1], 1.5e6, rtol=0.5, source="order of magnitude: Gilbert-equivalent ~1e-6")
r.true("anomalous two-magnon -> phonon and conversion < 5 % of the three-magnon confluence (0.1 k_T, 293 K)",
       max(rate_tab[293.0]["anomalous"][0], rate_tab[293.0]["conversion"][0])
       < 0.05 * rate_tab[293.0]["conf"][0], source="kinematics: 2 D k < hbar c; hybridization only at crossings")

# ====================================================================== 3. number relaxation and lambda_m
Ts = np.asarray(ch["temperatures"], float)
rel = {T: nc.relaxation(T, n_k=ch["n_k"]) for T in Ts}
stamp("R(T)")
print("\nNumber relaxation (dipolar measure): Gamma_n = R / chi (1/s), alpha_eq = R / sum w 2 eps / hbar")
for T in Ts:
    g_, a_ = rel[T]["Gamma_n"], rel[T]["alpha_eq"]
    print(f"  T = {T:5g} K: three-magnon {g_['three_magnon']:.3g} 1/s (alpha_eq {a_['three_magnon']:.3g}), "
          f"anomalous {g_['anomalous']:.3g} 1/s, conversion {g_['conversion']:.3g} 1/s")
Tg = max(Ts)
conv_scan = {g: replace(nc, gamma_ph=g).relaxation(Tg, n_k=ch["n_k"])["R"]["conversion"] for g in ch["gamma_ph_scan"]}
print(f"  conversion R({Tg:g} K) vs gamma_ph: " + ", ".join(f"{g:.0e}: {v:.3g}" for g, v in conv_scan.items())
      + f"  (three-magnon {rel[Tg]['R']['three_magnon']:.3g})")
r.true("conversion stays < 0.2 x three-magnon for every phonon decay rate scanned (293 K)",
       max(conv_scan.values()) < 0.2 * rel[Tg]["R"]["three_magnon"], f"{max(conv_scan.values()):.3g}")

m3 = YIGNumberRelaxation.literature(**grid, n_table=tr["n_table"], nc_theta=ch["n_theta"], nc_x=ch["n_x"],
                                    nc_beta=ch["n_beta"])
c3 = {T: m3.coefficients(T) for T in Ts}
cg = {T: lit.coefficients(T) for T in Ts}
g1 = replace(lit, alpha_mr=1.0)
Rg1 = {T: g1.coefficients(T).relaxation for T in Ts}
stamp("lambda_m(T)")
fig3 = read_csv("fig3")
fig5 = read_csv("fig5")
lam_pts = [(float(x["T_K"]), float(x["lambda_um"]), x["harmonic"]) for x in fig3 if float(x["lambda_um"]) > 4.0]
sig_pts = [(float(x["T_K"]), float(x["sigma_S_per_m"])) for x in fig5]


def lam_data(T):
    """lambda_m (um) of Fig. 3 at the nearest temperature: first harmonic for T >= 25 K, second below."""
    pts = [q for q in lam_pts if (q[2] == "1w") == (T >= 25.0)]
    return min(pts, key=lambda q: abs(q[0] - T))[1]


def sig_data(T):
    return min(sig_pts, key=lambda q: abs(q[0] - T))[1]


al_need_lit = {T: cg[T].sigma_N / (lam_data(T) * 1e-6) ** 2 / Rg1[T] for T in Ts}
al_need_ext = {T: sig_data(T) / (2 * E_CHARGE ** 2) / (lam_data(T) * 1e-6) ** 2 / Rg1[T] for T in Ts}
al_3m = {T: c3[T].relaxation / Rg1[T] for T in Ts}
cal = YIGMagnons(n_k=tr["n_k"], n_q=tr["n_q"], L_b=film).calibrate(dat["sigma_text"][1][1], 293.0,
                                                                     dat["lambda_text"][1][1] * 1e-6,
                                                                     sigma_cold=dat["sigma_text"][0][1], T_cold=5.0)
st_lam, kernels = {}, {}
msp = replace(m3, n_k=sp["n_k"])
for T in sorted(set(sp["temperatures"]) | set(ex["spacetime_T"])):
    stt = msp.spacetime(T, sp["n_angles"])
    st_lam[T] = stt.lambda_m * 1e6
    kernels[T] = NX.SpaceTimeKernel(stt, msp.coefficients(T).sigma_m)
stamp("space time")
print("\nlambda_m (um) and alpha (Gilbert-equivalent):")
for T in Ts:
    print(f"  T = {T:5g} K: three-magnon drift diffusion {c3[T].lambda_m * 1e6:.3g}"
          + (f", space time {st_lam[T]:.3g}" if T in st_lam else "")
          + f"; Gilbert 1e-4 {cg[T].lambda_m * 1e6:.3g}; data {lam_data(T):.3g} | alpha_eq(3m) {al_3m[T]:.3g}, "
          f"needed: literature sigma {al_need_lit[T]:.3g}, extracted sigma {al_need_ext[T]:.3g}")
print(f"  tutorial-13 fit (b, gamma0, alpha_mr to sigma_m(293, 5 K), lambda_m(293 K)): alpha_mr = {cal.alpha_mr:.3g}")
iT = float(Tg)
lam293 = c3[iT].lambda_m * 1e6
r.close("lambda_m(293 K), literature sigma + three-magnon relaxation, drift diffusion (um)", lam293,
        dat["lambda_text"][1][1], rtol=0.3, source=SRC + " (9.6 +- 0.9 um)")
if 293.0 in st_lam:
    r.close("lambda_m(293 K), same medium, space time (um)", st_lam[293.0], dat["lambda_text"][1][1], rtol=0.3,
            source=SRC)
r.close("alpha_eq of the three-magnon channel / alpha needed by the literature sigma_m (293 K)",
        al_3m[iT] / al_need_lit[iT], 1.0, rtol=1.0, source="factor-2 window")
Tlow = min(Ts, key=lambda t: abs(t - 30.0))
r.true("no minimum of lambda_m near 30 K: lambda(30 K) > lambda(293 K) with the three-magnon channel",
       c3[Tlow].lambda_m > c3[iT].lambda_m, f"{c3[Tlow].lambda_m * 1e6:.3g} vs {lam293:.3g} um (data 5.5 vs 9.6)",
       source=SRC)
r.true("three-magnon alpha_eq exceeds the alpha_mr of the tutorial-13 fit (which used the extracted sigma_m)",
       al_3m[iT] > cal.alpha_mr, f"{al_3m[iT]:.3g} vs {cal.alpha_mr:.3g}")

# ====================================================================== 4. extraction
data = NX.read_points(os.path.join(HERE, dat["fig2a"]))
fits = {}
print("\nNonlocal signal of Fig. 2a refitted (log10 R, s = bar (+) 0.02 decade):")
for T in ex["temperatures"]:
    dT = data[T]
    lamT = lam_data(T) * 1e-6
    gsT = NX.gs_smr(T, dat["g293"])
    kw = dict(model="fem", s_read=ex["s_read"], nz=ex["nz"])
    fa = NX.fit(dT, free=("sigma_m",), fixed=dict(lambda_m=lamT, g_s=gsT), start=dict(sigma_m=sig_data(T)), **kw)
    fj = NX.fit(dT, start=dict(sigma_m=fa.params["sigma_m"], lambda_m=lamT, g_s=gsT), **kw)
    s_th = lit.coefficients(T).sigma_m                    # the theory sigma_m of tutorial 68 (Callaway)
    fp = NX.fit(dT, free=("lambda_m", "g_s"), fixed=dict(sigma_m=s_th), start=dict(lambda_m=lamT, g_s=gsT), **kw)
    scale = max(1.0, fj.chi2 / max(fj.dof, 1))
    dchi = (fp.chi2 - fj.chi2) / scale
    Rinv = NX.signal(dT.d[[0, 4]], fj.params["sigma_m"], fj.params["lambda_m"], fj.params["g_s"], T, model="invasive")
    Rfem = NX.signal(dT.d[[0, 4]], fj.params["sigma_m"], fj.params["lambda_m"], fj.params["g_s"], T, model="fem",
                     nz=ex["nz"])
    fits[T] = dict(authors=fa, joint=fj, theory=fp, s_th=s_th, dchi=dchi, inv_ratio=Rinv / Rfem, gs_smr=gsT)
    P = fj.params
    print(f"  T = {T:5g} K: authors' procedure sigma_m = {fa.params['sigma_m']:.3g} S/m (Fig. 5: {sig_data(T):.3g}); "
          f"joint sigma_m = {P['sigma_m']:.3g} (+-{fj.err_log('sigma_m'):.2f} dec), lambda_m = "
          f"{P['lambda_m'] * 1e6:.3g} um, g_s = {P['g_s']:.3g} (+-{fj.err_log('g_s'):.2f} dec), corr(sigma, g_s) "
          f"{fj.corr('sigma_m', 'g_s'):.2f}, chi2/dof {fj.chi2:.3g}/{fj.dof}; at theory sigma_m {s_th:.3g}: "
          f"g_s = {fp.params['g_s']:.3g}, lambda = {fp.params['lambda_m'] * 1e6:.3g} um, Delta chi2 (scaled) "
          f"{dchi:.3g}; invasive/FEM R(3.5, 20 um) {Rinv[0] / Rfem[0]:.3f}, {Rinv[1] / Rfem[1]:.3f}")
stamp("fits")
f293 = fits[293.0]
r.close("authors' procedure (sigma_m only, g_s from SMR, lambda from Fig. 3), sigma_m(293 K) (S/m)",
        f293["authors"].params["sigma_m"], dat["sigma_text"][1][1], rtol=0.25, source=SRC + " Fig. 5: 5.1e5")
r.close("joint fit lambda_m(293 K) (um)", f293["joint"].params["lambda_m"] * 1e6, dat["lambda_text"][1][1], rtol=0.15,
        source=SRC + " (9.6 +- 0.9 um, 1D fit)")
r.true("theory sigma_m(293 K) is excluded by the d-dependence at 95 % (scaled Delta chi^2 > 3.84)",
       f293["dchi"] > 3.84, f"Delta chi2 = {f293['dchi']:.3g}, needs g_s = {f293['theory'].params['g_s']:.3g} S/m^2")
r.true("two_contact (thin film, absorbing strips) within 30 % of the 2D FEM at 293 K (3.5 and 20 um)",
       bool(np.all(np.abs(f293["inv_ratio"] - 1) < 0.3)), " / ".join(f"{v:.3f}" for v in f293["inv_ratio"]))
low = [T for T in ex["temperatures"] if T < 100]
if low:
    Tl = min(low, key=lambda t: abs(t - 25.0))
    print(f"  low T ({Tl:g} K): theory sigma_m {fits[Tl]['s_th']:.3g} vs joint {fits[Tl]['joint'].params['sigma_m']:.3g}"
          f" S/m, Delta chi2 {fits[Tl]['dchi']:.3g}")
    r.true(f"theory sigma_m({Tl:g} K) compatible with the d-dependence at 95 % (Delta chi^2 < 3.84)",
           fits[Tl]["dchi"] < 3.84, f"{fits[Tl]['dchi']:.3g}")

grids = {}
for T in [t for t in (293.0, 25.0) if t in fits]:
    sg = np.logspace(*ex["sigma_range"], ex["n_sigma"])
    gg = np.logspace(*ex["gs_range"], ex["n_gs"])
    G = NX.chi2_grid(data[T], sg, gg, fits[T]["joint"].params["lambda_m"], model="fem", s_read=ex["s_read"],
                     nz=ex["nz"], profile=ex["profile"], workers=ex["workers"])
    grids[T] = (sg, gg, G)
    sc = max(1.0, fits[T]["joint"].chi2 / max(fits[T]["joint"].dof, 1))
    inside = (G - np.nanmin(G)) / sc < 3.84
    if np.any(inside):
        print(f"  {T:g} K: 95 % region (Delta chi2 < 3.84, grid, lambda_m fixed at the joint fit): g_s >= {gg[np.any(inside, 0)].min():.2g}"
              f" S/m^2, sigma_m in [{sg[np.any(inside, 1)].min():.2g}, {sg[np.any(inside, 1)].max():.2g}] S/m")
stamp("chi2 grids")
st_fits = {}
for T in ex["spacetime_T"]:
    kern = kernels[T]
    fs = NX.fit(data[T], free=("sigma_m", "g_s"), model="spacetime", transport=kern, s_read=ex["s_read"],
                start=dict(sigma_m=fits[T]["joint"].params["sigma_m"], g_s=fits[T]["joint"].params["g_s"]))
    ft = NX.fit(data[T], free=("g_s",), fixed=dict(sigma_m=kern.sigma_ref), model="spacetime", transport=kern,
                s_read=ex["s_read"], start=dict(g_s=fits[T]["theory"].params["g_s"]))
    sc = max(1.0, fs.chi2 / max(fs.dof, 1))
    st_fits[T] = (fs, ft, (ft.chi2 - fs.chi2) / sc)
    print(f"  space-time profile ({T:g} K, lambda_th = {st_lam[T]:.3g} um): sigma_m = {fs.params['sigma_m']:.3g}, "
          f"g_s = {fs.params['g_s']:.3g}, chi2/dof {fs.chi2:.3g}/{fs.dof}; at the theory amplitude "
          f"(sigma_ref = {kern.sigma_ref:.3g}): g_s = {ft.params['g_s']:.3g}, Delta chi2 (scaled) "
          f"{(ft.chi2 - fs.chi2) / sc:.3g}")
stamp("space-time fits")
fs293 = st_fits.get(293.0)
if fs293:
    r.true("space-time profile of the theory medium fits the 293 K data no worse than drift diffusion (chi2)",
           fs293[0].chi2 <= 1.5 * fits[293.0]["joint"].chi2, f"{fs293[0].chi2:.3g} vs {fits[293.0]['joint'].chi2:.3g}")
    r.true("space-time profile: theory amplitude compatible with the 293 K data at 95 % (Delta chi^2 < 3.84)",
           fs293[2] < 3.84, f"{fs293[2]:.3g}, g_s = {fs293[1].params['g_s']:.3g} S/m^2")
for T in [t for t in st_fits if t < 100]:
    r.true(f"space-time profile at {T:g} K: theory medium excluded (lambda_th too long; Delta chi^2 > 3.84)",
           st_fits[T][2] > 3.84, f"{st_fits[T][2]:.3g}, lambda_th = {st_lam[T]:.3g} um")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
kT = math.sqrt(K_B * 293.0 / lit.D)
kp = np.geomspace(0.02, 2.0, 24) * kT
rp = nc.rates(kp, 293.0)
for key_, (cc, ls_, lab) in {"split": (COLOR["spin"], "-", "three-magnon splitting"),
                             "conf": (COLOR["spin"], "--", "three-magnon confluence"),
                             "anomalous": (COLOR["heat"], "-", r"2 magnons $\to$ phonon ($B_\parallel, B_\perp$)"),
                             "conversion": (COLOR["heat"], ":", "magnon-phonon conversion")}.items():
    y = np.where(rp[key_] > 0, rp[key_], np.nan)
    ax[0, 0].loglog(kp / kT, y, ls_, color=cc, lw=1.3, label=lab)
ax[0, 0].loglog(kp / kT, 2e-4 * lit.energy(kp) / HBAR, "-.", color=MUTED, lw=1, label=r"Gilbert $\alpha$ = 1e-4")
ax[0, 0].loglog(kp / kT, lit.velocity(kp) / film, "-", color=MUTED, lw=1, label="boundary v/210 nm")
ax[0, 0].set_xlabel(r"$k / k_T$ (293 K)"); ax[0, 0].set_ylabel(r"rate (s$^{-1}$)"); ax[0, 0].legend(fontsize=7)
ax[0, 0].set_title("(a) number-nonconserving channels, 293 K", fontsize=9)
for hm, mk in (("1w", "o"), ("2w", "s")):
    pts = [(t, l) for t, l, h in lam_pts if h == hm]
    ax[0, 1].plot([q[0] for q in pts], [q[1] for q in pts], mk, color=MUTED, ms=4, mfc="none",
                  label=f"{SRC}, {hm[0]}$\\omega$ (read off)")
ax[0, 1].plot(Ts, [c3[T].lambda_m * 1e6 for T in Ts], "o-", color=COLOR["spin"], ms=3, lw=1.3,
              label="literature $\\sigma_m$ + three-magnon, drift diffusion")
ax[0, 1].plot(list(st_lam), list(st_lam.values()), "^", color=COLOR["spin"], ms=7, label="same, space time")
ax[0, 1].plot(Ts, [cg[T].lambda_m * 1e6 for T in Ts], ":", color=INK, lw=1, label="Gilbert $\\alpha$ = 1e-4")
ax[0, 1].set_yscale("log"); ax[0, 1].set_xlabel("T (K)"); ax[0, 1].set_ylabel(r"$\lambda_m$ ($\mu$m)")
ax[0, 1].legend(fontsize=7); ax[0, 1].set_title("(b) magnon relaxation length, 210 nm", fontsize=9)
ax[1, 0].semilogy(Ts, [al_3m[T] for T in Ts], "o-", color=COLOR["spin"], ms=3, lw=1.3, label="three-magnon $\\alpha_{eq}$")
ax[1, 0].semilogy(Ts, [al_need_lit[T] for T in Ts], "s", color=MUTED, ms=5, label="needed: literature $\\sigma_m$")
ax[1, 0].semilogy(Ts, [al_need_ext[T] for T in Ts], "s", color=MUTED, ms=5, mfc="none",
                  label="needed: extracted $\\sigma_m$ (Fig. 5)")
ax[1, 0].axhline(cal.alpha_mr, color=COLOR["heat"], ls="--", lw=1, label="tutorial-13 fit")
ax[1, 0].axhline(1e-4, color=INK, ls=":", lw=1, label="FMR $\\alpha$")
ax[1, 0].set_xlabel("T (K)"); ax[1, 0].set_ylabel(r"$\alpha$ (Gilbert-equivalent)"); ax[1, 0].legend(fontsize=7)
ax[1, 0].set_title("(c) number relaxation: theory vs what the data need", fontsize=9)
for (T, (sg, gg, G)), cc in zip(grids.items(), (COLOR["spin"], COLOR["heat"])):
    sc = max(1.0, fits[T]["joint"].chi2 / max(fits[T]["joint"].dof, 1))
    D2 = (G - np.nanmin(G)) / sc
    if len(sg) > 3:
        ax[1, 1].contour(sg, gg, D2.T, levels=[2.30, 6.18], colors=[cc], linestyles=["-", "--"], linewidths=1.2)
    ax[1, 1].plot(fits[T]["joint"].params["sigma_m"], fits[T]["joint"].params["g_s"], "+", color=cc, ms=9,
                  label=f"joint fit {T:g} K (68/95 %)")
    ax[1, 1].plot(sig_data(T), fits[T]["gs_smr"], "D", color=MUTED, ms=5)
    ax[1, 1].axvline(fits[T]["s_th"], color=cc, ls=":", lw=1)
ax[1, 1].plot([], [], "D", color=MUTED, ms=5, label="authors (g_s from SMR)")
ax[1, 1].plot([], [], ":", color=INK, lw=1, label="theory $\\sigma_m$ (tutorial 68)")
ax[1, 1].set_xscale("log"); ax[1, 1].set_yscale("log")
ax[1, 1].set_xlabel(r"$\sigma_m$ (S/m)"); ax[1, 1].set_ylabel(r"$g_s$ (S/m$^2$)"); ax[1, 1].legend(fontsize=7)
ax[1, 1].set_title("(d) joint confidence region (2D FEM)", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_71_yig_number_relaxation_and_extraction", out)
stamp("done")
r.finish()
