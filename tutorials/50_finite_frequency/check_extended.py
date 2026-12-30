"""Tutorial 50, extended checks: final-state interactions in the two-magnon continuum, magnetization currents of the
AC thermal Hall response, second order at finite frequency with the thermal drive and a mode-resolved tau_n(k), and
the [ac] table of `qkt run`.  References (closed forms or independent codes):
  1. B1g two-magnon Raman line of the S = 1/2 square-lattice Neel AFM with the ladder (final-state) interaction of
     C. M. Canali and S. M. Girvin, PRB 45, 7127 (1992) and A. V. Chubukov and D. M. Frenkel, PRB 52, 9760 (1995)
     [CF]: ac_response.susceptibility(..., interaction=square_afm_b1g_ladder(...)) on a k grid against
     bethe_salpeter.SquareAFMRaman (2D triangle mesh, exact Hilbert transform) and CF Eq. (47): the peak of the CF
     vertex at wbar = omega/8JS = 0.704620 (1D integral, tutorial 49), i.e. 2.8185 J.
  2. Owerre honeycomb ferromagnet (tutorial 02): the AC heat Hall coefficient of the Luttinger (force) drive plus the
     static magnetization correction equals the Matsumoto-Murakami kappa_xy (R. Matsumoto and S. Murakami, PRL 106,
     197202 (2011); kinetic.linear_MM) at omega -> 0 (prescription at finite omega: ac_response module text,
     after T. Qin, Q. Niu and J. Shi, PRL 107, 236601 (2011)).
  3. Neel honeycomb AFM with Kane-Mele DMI (examples/afm_honeycomb.toml; the zero-field nonlinear heat response):
     second order at 2 omega and 0 with the thermal drive; omega -> 0 against QKTGrid.nonlinear_exact (constant tau)
     and against responses.second_order(..., tau=tau_n(k)) (mode-resolved tau, next order 1/tau); below the gap the
     frequency factors of the DC pieces (method 'series', the Sodemann-Fu structure of the electric case).
  4. input.toml: `qkt run` with its [ac] table equals linear_ac on the same grid.
Writes docs/images/tutorial_50_extended.png.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick, input_file  # noqa: E402

from qinetic.cli.main import main as qkt                    # noqa: E402
from qinetic.engines import ac_response as AC              # noqa: E402
from qinetic.engines import bethe_salpeter as BS           # noqa: E402
from qinetic.engines import responses as R                 # noqa: E402
from qinetic.engines.kinetic import QKTGrid, linear_MM     # noqa: E402
from qinetic.engines.lifetimes import tau_grid             # noqa: E402
from qinetic.engines.responses import _sign                # noqa: E402
from qinetic.inputs import config as C                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
out = results_folder("tutorial_50")
t0 = time.time()
r = Report("Tutorial 50 (extended): final-state interactions, AC thermal Hall transport, thermal second order")


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


# ====================================================================== 1. two magnons with final-state interactions
S, J, kap = 0.5, 1.0, 1e-3


def square_afm(vertex=False):
    ints = ([{"type": "heisenberg", "J": 1.0, "shell": 1, "direction": [1.0, 0.0]},
             {"type": "heisenberg", "J": -1.0, "shell": 1, "direction": [0.0, 1.0]}] if vertex else
            [{"type": "heisenberg", "J": J, "shell": 1}])
    c = {"model": {"name": "square AFM", "S": S, "bdg": True, "quantum_anisotropy": False},
         "lattice": {"type": "square_neel", "spins": [1, -1]}, "interaction": ints}
    if not vertex:
        c["anisotropy"] = {"K": -kap}
    return C.model_from_config(c)


g = QKTGrid(square_afm(), N=pick(300, 40), shift=0.5)
fl = square_afm(vertex=True)
lad = AC.square_afm_b1g_ladder(fl, S, J, kap)
cf_probe = lambda k: 2 * lad["channels"][0](k)                # pair amplitude cos kx - cos ky: CF Eq. (45)
w = np.linspace(1.0, 4.6, pick(721, 145))
gam = 0.02
res = AC.susceptibility(g, w, 0.0, fl, gamma=gam, interaction=lad)
rcf = AC.susceptibility(g, w, 0.0, cf_probe, gamma=gam, interaction=lad)
say("grid ladder done")
pk_lswt = BS.peak(w, np.imag(res["chi_interacting"]))[0]
pk_cf = BS.peak(w, np.imag(rcf["chi_interacting"]))[0]
RL, RC = BS.SquareAFMRaman(S, J, "lswt"), BS.SquareAFMRaman(S, J, "cf")
for R_ in (RL, RC):                                           # the default mesh in full mode
    R_.ladder(n=pick(600, 60), n_nu=pick(1601, 201))
ref_lswt, ref_cf = RL.peak(), RC.peak()
say("mesh ladder done")
r.close("B1g peak with final-state interactions, LSWT (Fleury-Loudon) vertex (J)", pk_lswt, ref_lswt, atol=0.02,
        source="bethe_salpeter.SquareAFMRaman 'lswt' (2D mesh)")
r.close("B1g peak with final-state interactions, CF vertex cos kx - cos ky (J)", pk_cf, 8 * J * S * 0.704620, atol=0.02,
        source="Chubukov-Frenkel Eq. (47), wbar = 0.704620 (S = 1/2)")
r.close("same, mesh ladder of tutorial 49 (J)", ref_cf, 8 * J * S * 0.704620, atol=2e-3, source="CF Eq. (47)")
r.true("B1g peak inside the published range 2.7 J (Parkinson) ... 2.92 J (Canali-Girvin)", 2.7 <= pk_lswt <= 2.92,
       f"{pk_lswt:.3f} J", source="CF Eq. (49): 2.78 J (1/S-expanded ladder)")
pk_bare = w[np.argmax(np.imag(res["chi_bare"]))]
r.close("bare B1g spectrum: maximum at the van Hove edge 8JS (J)", pk_bare, 8 * J * S, atol=0.03,
        source="CF Eq. (40), broadened by gamma = 0.02")
r.close("ladder: weight int chi'' dw/pi conserved by the interaction (interacting / bare)",
        float(np.trapezoid(np.imag(res["chi_interacting"]), w) / np.trapezoid(np.imag(res["chi_bare"]), w)), 1.0,
        rtol=0.03, source="first frequency sum rule of the pair channel (window 1 ... 4.6 J, Lorentzian tails)")
del g
say("final-state interactions done")

# ====================================================================== 2. AC thermal Hall: magnetization currents
gO = QKTGrid(C.model_from_config(C.load(os.path.join(ROOT, "tutorials", "02_thermal_hall", "input.toml"))), N=pick(90, 24),
             shift=0.5)
TH = (0.2, 0.5, 1.0)
for T in TH:
    o = AC.linear_ac(gO, [0.0], T, tau=1e4, observable="heat", drive="force", gamma=1e-6, vacuum=False,
                     magnetization=True)
    mm = linear_MM(gO, T)[0] * gO.cell_area
    r.close(f"Owerre FM, T = {T:g}: AC kappa_xy^transport(omega -> 0) / Matsumoto-Murakami",
            float(np.real(o["hall_transport"][0])) / mm, 1.0, rtol=1e-4, source="kinetic.linear_MM")
    r.close(f"Owerre FM, T = {T:g}: AC kappa_xy^Kubo(omega -> 0) / responses.linear hall_local",
            float(np.real(o["hall"][0])) / R.linear(gO, T, "heat", "force")["hall_local"], 1.0, rtol=1e-4,
            source="DC local coefficient")
wO = np.linspace(0.0, 3.0, pick(301, 61))
oO = AC.linear_ac(gO, wO, 0.5, tau=50.0, observable="heat", drive="force", gamma=0.02, vacuum=False,
                  magnetization=True)
say("AC thermal Hall done")

# ====================================================================== 3. thermal second order at finite frequency
cfgA = C.load(os.path.join(ROOT, "examples", "afm_honeycomb.toml"))
gA = QKTGrid(C.model_from_config(cfgA), N=pick(60, 18), shift=0.5)
TA, tA = 1.0, 30.0
ex = np.zeros(4)
ours = np.zeros(4)
for i, (c, a) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
    ours[i] = np.real(AC.second_order_ac(gA, 0.0, TA, tA, np.eye(2)[a], "heat", drive="force")["J2w"][c])
    ex[i] = gA.cell_area * _sign("heat") * gA.nonlinear_exact(TA, c, a, tA, kind="heat", form="luttinger") / TA ** 2
r.close("thermal drive: J(2w -> 0), max |AC - exact DC| / max |DC|", float(np.max(np.abs(ours - ex)) / np.max(np.abs(ex))),
        0.0, atol=1e-10, source="QKTGrid.nonlinear_exact (form luttinger)")


def tau_k(k, E):
    """A mode-resolved lifetime: tau_n(k) = tau0 (1 + E_1/E_n)/2 (longer-lived low-energy magnons)."""
    return 0.5 * (1 + np.min(E) / np.maximum(E, 1e-12))


errs = []
for lam in (20.0, 80.0, 320.0):
    tk = lam * tau_grid(gA, tau_k)
    acs = np.real(AC.second_order_ac_tensor(gA, 0.0, TA, tk, "heat", drive="force")["2w"])
    dcs = R.second_order(gA, TA, "heat", "force", transport=False, tau=tk)["tau"]["total"]
    errs.append(float(np.max(np.abs(acs - dcs)) / np.max(np.abs(dcs))))
say("tau_n(k) static limit:", errs)
r.close("thermal drive, tau_n(k) = lambda tau(k): |AC(w -> 0) - DC series| / |DC|, lambda = 320", errs[2], 0.0,
        atol=5e-3, source="responses.second_order(tau=tau_n(k)) (series in 1/tau)")
r.close("same, error ratio lambda = 80 / 320", errs[1] / errs[2], 4.0 ** 4, rtol=0.1,
        source="first neglected order tau^-2, relative to the tau^2 Drude term: lambda^-4")
wt = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0]) / tA
K0 = AC.second_order_ac_tensor(gA, 0.0, TA, tA, "heat", drive="force")["2w"]
iy = tuple(int(i) for i in np.unravel_index(np.argmax(np.abs(K0)), K0.shape))
k2w, k0w, k2s = [], [], []
for om in wt:
    e = AC.second_order_ac_tensor(gA, om, TA, tA, "heat", drive="force")
    s_ = AC.second_order_ac_tensor(gA, om, TA, tA, "heat", drive="force", method="series")
    k2w.append(e["2w"][iy]); k0w.append(np.real(e["0"][iy])); k2s.append(s_["2w"][iy])
k2w, k0w, k2s = np.array(k2w), np.array(k0w), np.array(k2s)
for om, a, b in zip(wt[[1, 3, 4]], k2w[[1, 3, 4]], k2s[[1, 3, 4]]):
    r.close(f"thermal kappa^2w_{iy}: exact / series at omega tau = {om * tA:g}", abs(a) / abs(b), 1.0, rtol=0.03,
            source="frequency factors of the DC pieces")
tkk = 2 * tA * tau_grid(gA, tau_k)                           # tau_n(k) between tau and 2 tau
k2t = np.array([AC.second_order_ac_tensor(gA, om, TA, tkk, "heat", drive="force")["2w"][iy] for om in wt])
say("thermal second order done")

# ====================================================================== 4. the [ac] table of qkt run
outdir = os.path.join(out, "qkt_run_ac")
assert qkt(["run", input_file(HERE, outdir), "-o", outdir]) == 0
res_run = json.load(open(os.path.join(outdir, "ac.json")))
cfg = inputs(HERE)
gG = QKTGrid(C.model_from_config(cfg), N=int(cfg["ac"]["N"]))
p = cfg["ac"]["omega"]
wG = np.linspace(p["start"], p["stop"], int(p["num"]))
ref = AC.linear_ac(gG, wG, cfg["calculation"]["temperatures"][0], 1 / cfg["ac"]["gamma"], gamma=cfg["ac"]["gamma"])
sig = np.array(res_run["linear"][0]["sigma"])
sig = sig[..., 0] + 1j * sig[..., 1]
r.close("qkt run [ac]: max |sigma(ac.json) - linear_ac| / max |sigma|", float(np.max(np.abs(sig - ref["sigma"]))
                                                                             / np.max(np.abs(ref["sigma"]))), 0.0,
        atol=1e-12, source="same engine, same grid")
say("[ac] table done")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
a = ax[0]
nb, ni = np.max(np.imag(res["chi_bare"])), np.max(np.imag(res["chi_interacting"]))
a.plot(w, np.imag(res["chi_bare"]) / nb, color=MUTED, lw=1.0, label="bare (LSWT)")
a.plot(w, np.imag(res["chi_interacting"]) / ni, color=COLOR["light"], lw=1.6, label="final-state interactions")
mesh = RL.intensity(w)
a.plot(w, mesh / np.max(mesh), color=INK, lw=0.8, ls=":", label="mesh ladder (tutorial 49)")
a.axvline(pk_lswt, color=COLOR["light"], lw=0.6, ls="--")
a.set_xlabel("ħω / J"); a.set_ylabel("B1g χ'' (norm.)"); a.set_title(f"(a) two magnons, S = 1/2: peak {pk_lswt:.2f} J")
a.legend(fontsize=7, frameon=False)
a = ax[1]
a.plot(wO, np.real(oO["hall"]), color=COLOR["heat"], lw=1.2, ls="--", label="Re κ_xy Kubo (local)")
a.plot(wO, np.real(oO["hall_transport"]), color=COLOR["heat"], lw=1.6, label="Re κ_xy transport")
a.plot(wO, np.imag(oO["hall"]), color=INK, lw=1.0, label="Im κ_xy")
a.axhline(linear_MM(gO, 0.5)[0] * gO.cell_area, color=MUTED, lw=0.8, ls=":", label="Matsumoto-Murakami (DC)")
a.set_xlabel("ħω / J"); a.set_title("(b) AC thermal Hall, Owerre FM, T = 0.5J")
a.legend(fontsize=7, frameon=False)
a = ax[2]
wc = np.linspace(0, 3.2, 200)
a.plot(wt * tA, np.abs(k2w) / abs(K0[iy]), "o", color=COLOR["heat"], ms=5, label="|κ^2ω| / κ(0), τ")
a.plot(wt * tA, k0w / np.real(K0[iy]), "s", color=COLOR["heat"], ms=4, mfc="none", label="κ^0 (rectified) / κ(0)")
a.plot(wt * tA, np.abs(k2s) / abs(K0[iy]), color=MUTED, lw=1.0, ls=":", label="series (DC pieces)")
a.plot(wt * tA, np.abs(k2t) / abs(k2t[0]), "^", color=COLOR["spin"], ms=5, label="|κ^2ω|, τ_n(k)")
a.set_xlabel("ωτ"); a.set_title(f"(c) thermal second order, Néel AFM, component {iy}")
a.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_50_extended", out)
say("figure written")
r.finish()
