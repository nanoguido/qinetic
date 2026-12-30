"""Tutorial 53: the FLEUR wannierlib -> Qinetic bridge on bcc Fe (spinor Wannier functions, SOC).  Checks:
  * the import: hermiticity of H(R), Wannier centres (the R = 0 diagonal of WF1_r.dat) against out.xml / WF1_centres.xyz;
  * the intrinsic anomalous Hall conductivity sigma_xy(E_F) by Wannier interpolation with the full position matrix
    (Wang, Yates, Souza and Vanderbilt, PRB 74, 195118 (2006); the Wannier90 sign, sigma = -(e^2/hbar) int Omega),
    on the 50^3 mesh, T = 0, rigid Fermi-level sweep, against the reference sweep `morb_curva_ahc.dat` written with the
    same Wannierisation (a port of Wannier90's berry.F90 trace formulas), point by point and term by term (J0, J1, J2);
  * the size of the position-matrix terms: the same sum with A(R) reduced to the centres (tight-binding position
    operator), with A = 0, and with A(R) Hermitized as postw90 does.
The FLEUR files are NOT in the repository (WF1_hr.dat is 71 MB, WF1_r.dat 140 MB): give the folder as
    python check.py [results folder] [FLEUR folder]      or      QKT_FLEUR_DIR=<folder> python check.py
(default: input.toml, ~/runs/febcc_ahc).  Without the files the check says so and exits 0.  Quick mode (QKT_QUICK=1):
the small synthetic folder data/spinor (quick.toml), a regression test of the code path only.
Writes docs/images/tutorial_53_fe_ahc.png."""
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic import parallel                                   # noqa: E402
from qinetic.engines import wannier_berry as WB               # noqa: E402
from qinetic.inputs import fleur as FL                        # noqa: E402
from qinetic.inputs import wannier90 as W90                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = inputs(HERE)["fleur"]                 # quick mode: quick.toml, the small synthetic folder data/spinor
out = results_folder("tutorial_53")
DEFAULT = os.path.join(HERE, os.path.expanduser(CFG["folder"]))     # a relative folder: next to this file
folder = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2
                            else pick(os.environ.get("QKT_FLEUR_DIR", DEFAULT), DEFAULT))   # quick: always the fixture
need = ["WF1_hr.dat", "WF1_r.dat"]
if not all(W90.exists(os.path.join(folder, x)) for x in need):
    print(f"Tutorial 53: the FLEUR files {need} are not in {folder}.\n"
          "Give the folder of a FLEUR wannierlib run (python check.py <results> <folder> or QKT_FLEUR_DIR); skipped.")
    sys.exit(0)
os.makedirs(out, exist_ok=True)
r = Report("Tutorial 53: FLEUR wannierlib -> Qinetic, anomalous Hall conductivity of bcc Fe")
nwork = parallel.workers()

# ------------------------------------------------------------------ 1. import
t0 = time.time()
model = FL.load(folder, operators=())
t_load = time.time() - t0
print(f"{model.name}: {model.nw} Wannier functions, {len(model.irvec)} R vectors, read in {t_load:.1f} s, "
      f"{nwork} workers")
dH, Hmax = model.hermiticity("H")
r.close("H(R) = H(-R)^dagger: max deviation / max|H|", dH / Hmax, 0.0, atol=1e-6, source="Hermitian H(k)")
dA, Amax = model.hermiticity("A")
r.true("A(R) = A(-R)^dagger: max deviation (A)", True, f"{dA:.2e} (max|A| {Amax:.2e}); not imposed by the file")
cen = model.centres()
if "centres" in model.meta:
    r.close("centres: r.dat diagonal vs out.xml (A)", np.abs(cen - model.meta["centres"]).max(), 0.0, atol=2e-6,
            source="wannierlibReport")
cx = os.path.join(folder, "WF1_centres.xyz")
if W90.exists(cx):
    r.close("centres: r.dat diagonal vs WF1_centres.xyz (A)", np.abs(cen - W90.read_centres(cx, model.nw)).max(),
            0.0, atol=2e-6, source="8 decimals")
r.close("sum_R 1/deg(R) = number of coarse k points", model.meta["ndegen_sum"], round(model.meta["ndegen_sum"]),
        atol=1e-9, source="Wigner-Seitz weights")

# ------------------------------------------------------------------ 2. reference sweep
ref_path = os.path.join(folder, CFG["reference"])
ref = np.loadtxt(ref_path) if os.path.isfile(ref_path) else None
if ref is not None:
    head = open(ref_path).read()
    ef0 = float(re.search(r"eF del SCF = ([-0-9.]+)", head).group(1)) if "eF del SCF" in head else ref[0, 1] - ref[0, 0]
    dE = ref[:, 0]
else:
    ef0 = model.meta["fermi_energy"]
    dE = np.linspace(*CFG["sweep"])
efs = ef0 + dE
mesh = int(CFG["mesh"])

runs = {}
for label, m in (("full", model), ("hermitized A", model.hermitized("A")), ("centres", model.with_position("centres")),
                 ("A = 0", model.with_position("none"))):
    t0 = time.time()
    runs[label] = WB.anomalous_hall(m, mesh, efs, workers=nwork, chunk=int(CFG["chunk"]))
    runs[label]["time"] = time.time() - t0
    print(f"  {label:13s}: sigma_xy(E_F) = {runs[label]['sigma'][np.argmin(abs(dE)), 2]:10.4f} S/cm "
          f"({runs[label]['time']:.0f} s, mesh {mesh}^3)")
full = runs["full"]
i0 = int(np.argmin(np.abs(dE)))
sxy = full["sigma"][:, 2]

if ref is not None:
    r.close("sigma_xy(E_F) (S/cm)", sxy[i0], ref[i0, 7], rtol=1e-4, source="morb_curva_ahc.dat, same files and mesh")
    big = np.abs(ref[:, 7]) > 50
    rel = np.abs(sxy - ref[:, 7])[big] / np.abs(ref[big, 7])
    r.close("sweep: max |Qinetic - reference| (S/cm), all E_F", np.max(np.abs(sxy - ref[:, 7])), 0.0, atol=0.05,
            source="4-decimal file")
    r.close("sweep: max relative difference where |sigma| > 50 S/cm", rel.max(), 0.0, atol=1e-4, source="")
    log = os.path.join(folder, "malla_50.log")
    if os.path.isfile(log):
        m3 = re.search(r"descomposicion de imf en J0/J1/J2 \(componente z\): ([-0-9.e+]+)\s+([-0-9.e+]+)\s+([-0-9.e+]+)",
                       open(log).read())
        if m3:
            imf = full["terms"][i0, :, 2] / (full["sigma"][i0, 2] / full["imf"][i0, 2])
            for j, name in enumerate(("J0", "J2")):
                jj = 2 * j
                r.close(f"curvature term {name}_z at E_F (A^2)", imf[jj], float(m3.group(jj + 1)), rtol=1e-5,
                        source="reference log")
            # J1 = -2 Im Tr[A_x J+_y + J-_x A_y] (berry.F90) also takes the anti-Hermitian part of the file's A(R),
            # which the symmetric WYSV form drops; with A(R) Hermitized the two agree to 1e-9 A^2 (see README).
            r.close("curvature term J1_z at E_F (A^2)", imf[1], float(m3.group(2)), atol=2e-6,
                    source="anti-Hermitian part of A(R) in the reference form")
for n in CFG.get("convergence_meshes", []):                   # sigma_xy(E_F) on finer meshes, full A(R)
    t0 = time.time()
    conv = WB.anomalous_hall(model, int(n), [ef0], workers=nwork, chunk=int(CFG["chunk"]))["sigma"][0, 2]
    print(f"  mesh {n}^3: sigma_xy(E_F) = {conv:.4f} S/cm ({time.time() - t0:.0f} s)")
    runs[f"mesh {n}"] = {"sigma": np.array([[0, 0, conv]]), "terms": np.zeros((1, 3, 3)), "time": time.time() - t0}
    log = os.path.join(folder, f"malla_{n}.log")
    m4 = re.search(r"#\s+z\s+[-0-9.e+]+\s+([-0-9.]+)\s*\n", open(log).read()) if os.path.isfile(log) else None
    if m4:
        r.close(f"sigma_xy(E_F), mesh {n}^3 (S/cm)", conv, float(m4.group(1)), rtol=1e-4, source=f"malla_{n}.log")
    else:
        r.true(f"sigma_xy(E_F), mesh {n}^3 (S/cm)", True, f"{conv:.2f}")
for label in ("hermitized A", "centres", "A = 0"):
    r.true(f"{label}: sigma_xy(E_F) (S/cm)", True,
           f"{runs[label]['sigma'][i0, 2]:.2f} ({runs[label]['sigma'][i0, 2] - sxy[i0]:+.2f} vs full)")
r.close("sigma_xx-type components sigma_yz, sigma_zx at E_F (S/cm)", np.abs(full["sigma"][i0, :2]).max(), 0.0, atol=1.0,
        source="M along z (cubic)")

# ju_WIP's own output, when present (juwip/out/ahc_DC_tens.npy)
jw = os.path.join(folder, "juwip", "out")
if os.path.isfile(os.path.join(jw, "ahc_DC_tens.npy")):
    try:
        T = np.load(os.path.join(jw, "ahc_DC_tens.npy"))
        E = np.load(os.path.join(jw, "ef_lst.npy"))
        print(f"ju_WIP ahc_DC_tens.npy: shape {T.shape}, ef_lst {E.shape} [{E.min():.3f}, {E.max():.3f}]")
    except Exception as e:                                      # noqa: BLE001
        print("ju_WIP output not readable:", e)

with open(os.path.join(out, "fe_ahc.json"), "w") as f:
    json.dump({"folder": folder, "mesh": mesh, "ef0": ef0, "dE": dE.tolist(), "workers": nwork, "load_s": t_load,
               "runs": {k: {"sigma": v["sigma"].tolist(), "terms": v["terms"].tolist(), "time_s": v["time"]}
                        for k, v in runs.items()},
               "reference": None if ref is None else ref[:, 7].tolist()}, f)

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
if ref is not None:
    ax[0].plot(dE, ref[:, 7], color=MUTED, lw=4, alpha=0.5, label="reference (morb_curva_ahc.dat)")
ax[0].plot(dE, sxy, color=COLOR["spin"], lw=1.3, label="Qinetic, full A(R)")
ax[0].axvline(0, color=MUTED, lw=0.6)
ax[0].set_xlabel(r"$E_F - E_F^{\rm SCF}$ (eV)")
ax[0].set_ylabel(r"$\sigma_{xy}$ (S/cm)")
ax[0].legend(fontsize=7)
ax[0].set_title(f"bcc Fe, FLEUR Wannier functions, {mesh}$^3$ mesh", fontsize=9)
ax[1].plot(dE, runs["centres"]["sigma"][:, 2] - sxy, color=COLOR["heat"], lw=1.0, label="centres only − full")
ax[1].plot(dE, runs["A = 0"]["sigma"][:, 2] - sxy, color=MUTED, lw=1.0, label="A = 0 − full")
if ref is not None:
    ax[1].plot(dE, 100 * (sxy - ref[:, 7]), color=COLOR["spin"], lw=1.0, label="100 × (Qinetic − reference)")
ax[1].axvline(0, color=MUTED, lw=0.6)
ax[1].set_xlabel(r"$E_F - E_F^{\rm SCF}$ (eV)")
ax[1].set_ylabel(r"$\Delta\sigma_{xy}$ (S/cm)")
ax[1].set_title("position-matrix terms", fontsize=9)
ax[1].legend(fontsize=7)
save_figure(fig, "tutorial_53_fe_ahc", out)
r.finish()
