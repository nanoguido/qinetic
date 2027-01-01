"""Tutorial 69: ab initio phonon transport in silicon from phono3py force constants.
  1. Harmonic phonons (inputs.phonopy.load_phono3py, lattice gauge): frequencies at Gamma, X and L against
     inelastic neutron scattering (Dolling 1963).
  2. kappa(300 K) with three-phonon (Chaput's symmetric form of the golden rule), isotope (Tamura) scattering:
     RTA on grids up to 24^3 and the 1/N extrapolation (Esfarjani et al. 2011), the full linearized Boltzmann
     equation; same-grid comparison with phono3py on the same force constants, then experiment.
  3. Mean-free-path accumulation against Henry and Chen (2008) / Esfarjani et al. (2011).
  4. Transient thermal grating in a 400 nm membrane (Fuchs-Sondheimer, as tutorial 66): kappa_eff(L) / kappa_eff(25 um)
     against J. A. Johnson et al., PRL 110, 025901 (2013), with the first-principles spectrum instead of the MHS card.
Quick mode: the fixture data/si_pbesol_fc3_cut.npz (fc3 cut to 3.9 A) and 4^3-6^3 grids (smoke test + golden values).
Writes docs/images/tutorial_69_ab_initio_phonons_silicon.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style  # noqa: E402

from qinetic.inputs import phonopy as PH                           # noqa: E402
from qinetic.engines import phonon_abinitio as AI                  # noqa: E402
from qinetic.experiments import transient_grating as TG            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_69")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 69: ab initio phonon transport in silicon")
fig = {}


def stamp(what):
    print(f"[{time.time() - t0:7.1f} s] {what}", flush=True)


# ====================================================================== force constants
dat = cfg["data"]
FIXTURE = bool(dat["use_fixture"])
if FIXTURE:
    cr = PH.AnharmonicCrystal.load(os.path.join(HERE, dat["fixture"]))
else:
    folder = os.path.expanduser(os.environ.get("QKT_SI_PHONO3PY", dat["phono3py_dir"]))
    yml = os.path.join(folder, "phono3py_disp.yaml")
    if not (os.path.isfile(yml) and os.path.isfile(os.path.join(folder, "fc3.hdf5"))):
        sys.exit(f"full mode needs {folder}/phono3py_disp.yaml, fc2.hdf5, fc3.hdf5 (README, Run); "
                 "quick mode (QKT_QUICK=1) runs on the bundled fixture")
    cr = PH.load_phono3py(yml)
    print(f"phono3py data: {folder}; fc2 sum-rule violation before the correction {cr.asr_violation:.2e} eV/A^2, "
          f"max |sum_k fc3| {cr.fc3_asr_violation:.2e} eV/A^3")
    r.close("fc2 acoustic sum rule as read (max |sum_t Phi_it|, eV/A^2)", cr.asr_violation, 0.0, atol=1e-6,
            source="phono3py symmetrized force constants", golden=False)
print(f"crystal {cr.name}: {cr.n_atoms} atoms, a = {np.linalg.norm(cr.lattice[0]) * np.sqrt(2):.4f} A (conventional)")

# ====================================================================== 1. dispersion
a0 = np.linalg.norm(cr.lattice[0]) * np.sqrt(2)
pts = {"G": np.array([[1e-6, 0, 0]]), "X": np.array([[2 * np.pi / a0, 0, 0]]), "L": np.array([[np.pi / a0] * 3])}
dp = cfg["dispersion"]
nus = {k: cr.frequencies_THz(v)[0] for k, v in pts.items()}
for p, m, lab, ex, tol in zip(dp["points"], dp["modes"], dp["labels"], dp["nu_exp"], dp["rtol"]):
    r.close(f"dispersion: nu({lab}) (THz) vs INS", float(nus[p][m]), ex, rtol=tol, source="Dolling 1963 (Ioffe NSM)")
path = [("G", np.zeros(3)), ("X", np.array([2 * np.pi / a0, 0, 0])), ("K", np.array([1.5, 1.5, 0]) * np.pi / a0),
        ("G", np.zeros(3)), ("L", np.array([1, 1, 1]) * np.pi / a0)]
qs, xs, ticks, x0 = [], [], [0.0], 0.0
for (_, qa), (_, qb) in zip(path[:-1], path[1:]):
    s = np.linspace(0, 1, 40)[:, None]
    seg = qa + s * (qb - qa)
    qs.append(seg); xs.append(x0 + s[:, 0] * np.linalg.norm(qb - qa))
    x0 += np.linalg.norm(qb - qa); ticks.append(x0)
fig["disp"] = dict(x=np.concatenate(xs), nu=cr.frequencies_THz(np.concatenate(qs) + 1e-7), ticks=ticks,
                   labels=[p for p, _ in path], exp=[(dict(G=0, X=1, L=4)[p], e) for p, e in zip(dp["points"],
                                                                                              dp["nu_exp"])])
stamp("1 dispersion")

# ====================================================================== 2. kappa(300 K)
kc = cfg["kappa"]
T = kc["T"]
runs = {}
for N in kc["meshes"]:
    tn = time.time()
    bte = AI.PhononBTE(cr, N, isotopes=PH.SILICON_ISOTOPES)
    rt = bte.rates(T)
    k_iso = bte.kappa_rta(T)[0, 0]
    k_pure = bte.kappa_rta(T, rates=rt["normal"] + rt["umklapp"])[0, 0]
    runs[N] = dict(bte=bte, k_iso=k_iso, k_pure=k_pure, rates=rt)
    print(f"RTA {N}^3 (adaptive): kappa = {k_pure:.2f} W/mK (isotopically pure), {k_iso:.2f} (natural Si); "
          f"{rt['n_irreducible']} irreducible points, {time.time() - tn:.1f} s", flush=True)
N1, N2 = kc["extrapolate"]
extra = {k: (N2 * runs[N2][k] - N1 * runs[N1][k]) / (N2 - N1) for k in ("k_iso", "k_pure")}
print(f"1/N extrapolation from {N1}^3, {N2}^3: kappa_inf = {extra['k_pure']:.1f} (pure), {extra['k_iso']:.1f} W/mK "
      f"(natural)")
big = runs[max(kc["meshes"])]
rf = cfg["refine"]
REF = (int(rf["n_sub"]), int(rf["shells"]))
tn = time.time()
st = big["bte"].states(T, REF)
big["k_iso_ref"] = big["bte"].kappa_rta(T, refine=REF)[0, 0]
big["k_pure_ref"] = big["bte"].kappa_rta(T, rates=st["rates"]["normal"] + st["rates"]["umklapp"], refine=REF)[0, 0]
print(f"Gamma refinement of {max(kc['meshes'])}^3 (cells of Gamma + {REF[1]} neighbour shells, {REF[0]}^3 sub-points "
      f"each: {st['n_fine']} points, {st['n_irreducible']} irreducible, {time.time() - tn:.1f} s): kappa_RTA = "
      f"{big['k_pure_ref']:.2f} (pure), {big['k_iso_ref']:.2f} W/mK (natural)", flush=True)
r.close(f"kappa_RTA({max(kc['meshes'])}^3 + Gamma refinement) / kappa_RTA({max(kc['meshes'])}^3), natural Si",
        big["k_iso_ref"] / big["k_iso"], 1.0, rtol=rf["rtol"],
        source="convergence: the acoustic modes of the Gamma cell are dropped on the grid",
        golden_rtol=1e-6)
r.close(f"kappa_RTA({max(kc['meshes'])}^3, natural Si) / kappa_RTA(pure) (isotope reduction)",
        big["k_iso"] / big["k_pure"], kc["phono3py_19_tetra_rta_iso"] / kc["phono3py_19_tetra_rta"],
        rtol=0.03, source="phono3py 19^3 tetrahedron, same force constants")
if not FIXTURE:
    r.close(f"kappa_RTA(24^3, adaptive, pure) / phono3py (19^3, tetrahedron)", runs[24]["k_pure"],
            kc["phono3py_19_tetra_rta"], rtol=0.05, source="phono3py 4.16, same force constants (Gaussian vs tetrahedron)")
    r.close("kappa extrapolated (natural Si, RTA) vs experiment", extra["k_iso"], kc["experiment"], rtol=0.2,
            source="Glassbrenner and Slack 1964 (~150 W/mK)")
# same grid, same fixed Gaussian as phono3py: RTA and the full solution
Nf = kc["mesh_full"]
tn = time.time()
bf = AI.PhononBTE(cr, Nf, sigma=kc["sigma_full_THz"])
k_rta_f = bf.kappa_rta(T)[0, 0]
cm = bf.collision_matrix(T)
k_full, info = bf.kappa_full(T)
print(f"{Nf}^3, sigma = {kc['sigma_full_THz']} THz (pure): RTA {k_rta_f:.3f}, full {k_full[0, 0]:.3f} W/mK "
      f"(full / RTA = {k_full[0, 0] / k_rta_f:.4f}); Omega asymmetry {cm['asymmetry']:.1e}, CG {info['iterations']}, "
      f"{time.time() - tn:.1f} s")
r.close(f"full / RTA kappa ({Nf}^3)", k_full[0, 0] / k_rta_f,
        kc["phono3py_11_sigma01_lbte"] / kc["phono3py_11_sigma01_rta"], rtol=0.01,
        source="phono3py --lbte (Chaput 2013 direct solution), same grid", golden_rtol=1e-6)
# Omega is symmetric to machine precision for permutation-symmetric fc3 (tests/test_phonon_abinitio.py); the
# phono3py fc3 of the example is symmetrized only approximately (the pair-wise images of j and k differ), which
# leaves an asymmetry of a few 1e-3: stated tolerance 1e-2
r.close(f"Omega symmetric before symmetrization (relative asymmetry)", cm["asymmetry"], 0.0, atol=1e-2,
        source="Chaput's symmetric form; fc3 permutation symmetry of the input", golden=False)
if not FIXTURE:
    r.close("kappa_RTA(11^3, sigma 0.1 THz) vs phono3py, same grid and broadening", k_rta_f,
            kc["phono3py_11_sigma01_rta"], rtol=2e-3, source="phono3py 4.16 --br --sigma 0.1")
    r.close("kappa_full(11^3, sigma 0.1 THz) vs phono3py --lbte", k_full[0, 0], kc["phono3py_11_sigma01_lbte"],
            rtol=5e-3, source="phono3py 4.16 --lbte --sigma 0.1")
fig["kappa"] = dict(N=np.array(kc["meshes"]), k_pure=np.array([runs[N]["k_pure"] for N in kc["meshes"]]),
                    k_iso=np.array([runs[N]["k_iso"] for N in kc["meshes"]]), extra=extra, Nf=Nf,
                    full=k_full[0, 0], rta_f=k_rta_f)
stamp("2 kappa")

# ====================================================================== 3. mean-free-path accumulation
mf = cfg["mfp"]
lam, acc = big["bte"].accumulation(T, refine=REF)
ktot = acc[-1]
f1 = 1.0 - float(np.interp(1e-6, lam, acc)) / ktot
med = float(np.interp(0.5 * ktot, acc, lam))
print(f"MFP spectrum ({max(kc['meshes'])}^3 + Gamma refinement, natural Si): Lambda > 1 um carries {f1:.3f} of kappa; median MFP "
      f"{med * 1e6:.3f} um")
r.close("MFP: fraction of kappa from Lambda > 1 um (Henry-Chen 0.40, Esfarjani ~0.5; +-0.1)", f1,
        0.5 * sum(mf["fraction_above_1um"]), atol=0.5 * abs(mf["fraction_above_1um"][1] - mf["fraction_above_1um"][0]) + 0.1,
        source="Henry and Chen 2008 (via Johnson 2013); Esfarjani et al. 2011", golden_rtol=1e-6)
r.close("MFP: median MFP (um) (Johnson: ~0.5-1 um; +-0.1)", med * 1e6, 0.5 * sum(mf["median_um"]),
        atol=0.5 * abs(mf["median_um"][1] - mf["median_um"][0]) + 0.1, source="Johnson et al. 2013 (refs. 13, 14, 16 there)",
        golden_rtol=1e-6)
fig["mfp"] = dict(lam=lam, acc=acc / ktot)
stamp("3 accumulation")

# ====================================================================== 4. transient thermal grating
tg = cfg["ttg"]
L = np.asarray(tg["periods_um"], float) * 1e-6
iref = int(np.argmin(np.abs(L - tg["reference_um"] * 1e-6)))
J = tg["johnson"]
data = []
for key in ("m1", "m2"):
    LJ, kJ = np.asarray(J[key + "_L"], float), np.asarray(J[key + "_k"], float)
    data.append((LJ, kJ / kJ[LJ >= J["plateau_from_um"]].mean()))
meas = np.array([np.mean([np.interp(x, dL, dk) for dL, dk in data]) for x in J["compare_um"]])
bte = big["bte"]
ttg = {}
for d in tg["directions"]:
    res = bte.ttg(T, L, membrane=tg["membrane"], direction=d, refine=REF)
    ttg[tuple(d)] = res
    print(f"TTG {max(kc['meshes'])}^3, 400 nm, q || {d}: kappa_eff(L) = " +
          ", ".join(f"{a * 1e6:g}: {b:.1f}" for a, b in zip(L, res["kappa_eff"])) +
          f"; membrane plateau / bulk RTA {res['kappa_eff'][-1] / big['k_iso_ref']:.3f}")
main = ttg[tuple(tg["directions"][0])]
ratio = main["kappa_eff"] / main["kappa_eff"][iref]
ratio_j = main["kappa_johnson"] / main["kappa_johnson"][iref]
ours = np.interp(J["compare_um"], L * 1e6, ratio)
ours_j = np.interp(J["compare_um"], L * 1e6, ratio_j)
# the MHS card of tutorial 66 (same membrane, RTA)
pg = TG.phonon_grating(T=T, membrane=tg["membrane"], n_k=tg["mhs_n_k"], n_angles=tg["mhs_n_angles"])
k_mhs, _ = pg.kappa_eff(L)
mhs = np.interp(J["compare_um"], L * 1e6, k_mhs / k_mhs[iref])
for x, a, b, c, m in zip(J["compare_um"], ours, ours_j, mhs, meas):
    print(f"  L = {x:g} um: kappa_eff / kappa_eff(25 um) = {a:.3f} (ab initio, exact RTA), {b:.3f} (Johnson S12 with "
          f"our spectrum), {c:.3f} (MHS card), measured {m:.3f}")
r.close(f"TTG 400 nm: kappa_eff(2.4 um) / kappa_eff(25 um), ab initio RTA", float(ours[0]), float(meas[0]),
        rtol=0.08, source="Johnson et al. 2013, Fig. 3A (digitized)", golden_rtol=1e-6)
r.close(f"TTG 400 nm: kappa_eff(4.9 um) / kappa_eff(25 um), ab initio RTA", float(ours[1]), float(meas[1]),
        rtol=0.08, source="Johnson et al. 2013, Fig. 3A (digitized)", golden_rtol=1e-6)
r.true("TTG: the ab initio suppression at 2.4 um is stronger than the MHS card's", bool(ours[0] < mhs[0]),
       f"{ours[0]:.3f} vs {mhs[0]:.3f}", source="tutorial 66")
r.close("TTG: plateau kappa_eff(100 um, 400 nm) / bulk kappa_RTA (Fuchs-Sondheimer)",
        float(main["kappa_eff"][-1] / big["k_iso_ref"]), 0.62, rtol=0.15,
        source="Johnson et al. 2013, Fig. 3B (400 nm curve, Henry-Chen spectrum)", golden_rtol=1e-6)
# exactness: closed form vs the space-time solver, and the full operator, on a small grid
Ng = tg["mesh_full"]
bs = AI.PhononBTE(cr, Ng, isotopes=PH.SILICON_ISOTOPES)
Ls = np.array([1e-7, 1e-6, 1e-5])
k_closed = bs.ttg(T, Ls, membrane=tg["membrane"])["kappa_eff"]
pr = bs.phonon_grating(T, kind="rta", membrane=tg["membrane"])


def kappa_static(pg, periods):
    """kappa_eff = C D_eff(q) of a PhononGrating (quasi-static; solver units um^2/ns = 1e-3 m^2/s)."""
    q = 2 * np.pi / (np.asarray(periods, float) / pg.length_unit)
    return pg.C * pg.solver.effective_diffusion(pg.w, pg.w, q)["D_eff"] * pg.length_unit ** 2 / pg.time_unit


k_solv = kappa_static(pr, Ls)
r.close(f"TTG closed form (Sherman-Morrison) / space-time solver ({Ng}^3), max |ratio - 1|",
        float(np.max(np.abs(k_closed / k_solv - 1))), 0.0, atol=1e-6, source="engines.spacetime.effective_diffusion",
        golden=False)
pf = bs.phonon_grating(T, kind="full", membrane=tg["membrane"])
k_full_tg = kappa_static(pf, L)
k_rta_tg = kappa_static(pr, L)
fr = (k_full_tg / k_full_tg[iref]) / (k_rta_tg / k_rta_tg[iref])
print(f"TTG {Ng}^3: full operator / RTA of kappa_eff(L)/kappa_eff(25 um) at L (um) " +
      ", ".join(f"{a * 1e6:g}: {b:.3f}" for a, b in zip(L, fr)) +
      f"; energy-conservation defect of the Gaussian-broadened operator {pf.extra['energy_violation']:.2e}")
r.close(f"TTG full / RTA suppression at 2.4 um ({Ng}^3)", float(np.interp(2.4e-6, L, fr)), 1.0, rtol=0.1,
        source="normal processes in the TTG (small grid)", golden_rtol=1e-6)
fig["ttg"] = dict(L=L, ratio=ratio, ratio_j=ratio_j, ratio_110=ttg[tuple(tg["directions"][1])]["kappa_eff"] /
                  ttg[tuple(tg["directions"][1])]["kappa_eff"][iref], mhs=k_mhs / k_mhs[iref], data=data)
stamp("4 transient grating")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
f, ax = plt.subplots(1, 4, figsize=(15, 3.4))
dd = fig["disp"]
ax[0].plot(dd["x"], dd["nu"], "-", color=COLOR["heat"], lw=1.2)
for i, e in dd["exp"]:
    ax[0].plot(dd["ticks"][i], e, "o", color=MUTED, ms=4, mfc="none")
ax[0].set_xticks(dd["ticks"]); ax[0].set_xticklabels(["Γ" if s == "G" else s for s in dd["labels"]])
ax[0].set_xlim(0, dd["ticks"][-1]); ax[0].set_ylabel("ν (THz)")
ax[0].set_title("(a) Si PBEsol phonons vs INS (Dolling)", fontsize=9)
kk = fig["kappa"]
ax[1].plot(1 / kk["N"], kk["k_pure"], "o-", color=COLOR["heat"], ms=4, lw=1.2, label="RTA, pure")
ax[1].plot(1 / kk["N"], kk["k_iso"], "s--", color=COLOR["heat"], ms=4, lw=1.2, label="RTA, natural")
ax[1].plot([0], [kk["extra"]["k_iso"]], "s", color=COLOR["heat"], ms=6)
ax[1].plot([1 / 19], [cfg["kappa"]["phono3py_19_tetra_rta"]], "^", color=MUTED, ms=6, label="phono3py 19³")
ax[1].plot([1 / kk["Nf"]], [kk["full"]], "*", color=COLOR["heat"], ms=8, label=f"full, {kk['Nf']}³ (σ 0.1 THz)")
ax[1].axhline(cfg["kappa"]["experiment"], color=MUTED, lw=1, ls=":", label="experiment")
ax[1].set_xlabel("1/N (grid N³)"); ax[1].set_ylabel("κ (W/mK)"); ax[1].set_xlim(left=-0.005)
ax[1].set_title("(b) κ(300 K)", fontsize=9); ax[1].legend(fontsize=6)
mm = fig["mfp"]
ax[2].semilogx(mm["lam"] * 1e6, mm["acc"], "-", color=COLOR["heat"], lw=1.4)
ax[2].axvline(1.0, color=MUTED, lw=0.8, ls=":")
ax[2].plot([1.0], [1 - 0.40], "o", color=MUTED, mfc="none", label="Henry & Chen: 40 % above 1 µm")
ax[2].set_xlim(1e-3, 1e2); ax[2].set_ylim(0, 1.02)
ax[2].set_xlabel("mean free path Λ (µm)"); ax[2].set_ylabel("κ(Λ' < Λ)/κ")
ax[2].set_title("(c) MFP accumulation, 300 K", fontsize=9); ax[2].legend(fontsize=7)
tt = fig["ttg"]
ax[3].plot(tt["L"] * 1e6, tt["ratio"], "-", color=COLOR["heat"], lw=1.6, label="ab initio, q ∥ [100]")
ax[3].plot(tt["L"] * 1e6, tt["ratio_110"], ":", color=COLOR["heat"], lw=1.2, label="ab initio, q ∥ [110]")
ax[3].plot(tt["L"] * 1e6, tt["ratio_j"], "--", color=COLOR["heat"], lw=1.0, label="Johnson Eq. S12, our spectrum")
ax[3].plot(tt["L"] * 1e6, tt["mhs"], "-", color=MUTED, lw=1.0, label="MHS card (tutorial 66)")
for (dL, dk), mk in zip(tt["data"], ("s", "o")):
    ax[3].plot(dL, dk, mk, color=MUTED, ms=4, mfc="none")
ax[3].plot([], [], "s", color=MUTED, mfc="none", label="Johnson et al. 2013")
ax[3].set_xlim(0, 27); ax[3].set_ylim(0.55, 1.05)
ax[3].set_xlabel("grating period L (µm)"); ax[3].set_ylabel(r"$\kappa_{\rm eff}(L)/\kappa_{\rm eff}$(25 µm)")
ax[3].set_title("(d) TTG, 400 nm Si membrane", fontsize=9); ax[3].legend(fontsize=6)
f.tight_layout()
save_figure(f, "tutorial_69_ab_initio_phonons_silicon", out)
stamp("figure")
r.finish()
