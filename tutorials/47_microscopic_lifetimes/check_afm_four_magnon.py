"""Tutorial 47, four-magnon section: quartic (Holstein-Primakoff) magnon-magnon scattering of collinear
antiferromagnets with Bogoliubov magnons (magnon_interactions.AntiferromagnetQuartic) and its place in the magnon
lifetime tau_mag(k) = impurities + Gilbert + magnon-phonon + four-magnon (channels.FourMagnonChannel).  Checks:
  * square-lattice Heisenberg AFM, Hartree-Fock (order 1/S): Z_c = 1 + r/2S, r = 0.157947 (Oguchi, Phys. Rev. 117,
    117 (1960); Igarashi, PRB 46, 10763 (1992)) and E/N = -2J(S + r/2)^2 (Hamer, Zheng, Arndt, PRB 46, 6276 (1992));
  * the vertex: the one-site ferromagnet limit (M = 4V, the Born rate of FerromagnetQuartic), Hermiticity, the
    Dyson-Maleev form of Harris, Kumar, Halperin and Hohenberg, PRB 3, 961 (1971) [HKHH] equal on shell, Goldstone
    decoupling (finite on-shell M at k -> 0 although u, v ~ k^-1/2);
  * Born rates of the gapless square AFM at low T: Gamma_k = T^3 F(ck/T) (finite on-shell vertex, linear dispersion;
    the 2D analogue of HKHH's tau^3), two-in/two-out only (one-in/three-out closed: Bayrakci et al., PRL 111, 017204
    (2013), find it negligible), F(x) growing with k as in their Fig. 1 (Tyc and Halperin, PRB 42, 2096 (1990));
    the absolute prefactor, F = f_2/rho_s^2 with f_2 the O(3) sigma-model closed form, and its 3D counterpart are
    checked in check_afm_sigma_model.py;
  * Neel honeycomb AFM of input.toml (J1, Kane-Mele D2, K_z): PT symmetry (alpha and beta rates equal), activated
    rates below the gap, the grid collision operator (detailed balance, positivity, S^z; alpha and beta numbers
    in the 2-2 part), and the effect of four-magnon scattering on kappa_xx (RTA and full Boltzmann solution) and on
    the second-order heat coefficients (responses.second_order(tau=...)): Drude (tau^2) over intrinsic (tau^0).
Conventions: hbar = k_B = 1, energies in J, kappa per unit area.  Writes docs/images/tutorial_47_afm_four_magnon.png."""
import os
import sys
import time
import multiprocessing as mp
import pickle

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import channels as CH                     # noqa: E402
from qinetic.engines import impurity as IM                     # noqa: E402
from qinetic.engines import lifetimes as LT                    # noqa: E402
from qinetic.engines import magnon_interactions as MI          # noqa: E402
from qinetic.engines import responses as RS                    # noqa: E402
from qinetic.engines.kinetic import QKTGrid                    # noqa: E402
from qinetic.engines.magnon_interactions import Patch          # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_47")
cfg = inputs(HERE)
WORKERS = int(os.environ.get("QKT_WORKERS") or os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
t0 = time.time()
r = Report("Tutorial 47 (four-magnon): quartic scattering of Bogoliubov magnons in collinear antiferromagnets")
R_OGUCHI = 0.157947


def stamp(msg):
    print(f"[{time.time() - t0:6.0f} s] {msg}", flush=True)


# Heavy parts ("square", "T0.4", "T0.7", "T1", and "K0" ... "K7": row slices of the T = 0.7 collision operator):
# computed here, or one per node as a Slurm array task with AFM4M_PART=<name> (the task caches its part in the results
# folder and stops; a final plain run loads the caches).
PART = os.environ.get("AFM4M_PART")


def heavy(name, key, fn):
    path = os.path.join(out, f"afm4m_{name}.pkl")
    if PART is not None and PART != name:
        return None
    if PART is None and os.path.exists(path):
        with open(path, "rb") as fh:
            k, val = pickle.load(fh)
        if repr(k) == repr(key):
            print(f"{name}: loaded from {path}")
            return val
    val = fn()
    if PART is not None:
        os.makedirs(out, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump((key, val), fh)
        stamp(f"part {name} cached in {path}")
        sys.exit(0)
    return val


def shell_k3(m, bands, k1, k2, direction):
    """k3 = s direction on the shell E1 + E2 = E3 + E4 (bisection)."""
    b1, b2, b3, b4 = bands
    Et = m.energies(k1)[b1] + m.energies(k2)[b2]
    f = lambda s: m.energies(s * direction)[b3] + m.energies(k1 + k2 - s * direction)[b4] - Et
    lo, hi = 1e-12, 5 * (np.linalg.norm(k1) + np.linalg.norm(k2))
    for _ in range(pick(200, 40)):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(lo) * f(mid) <= 0 else (mid, hi)
    return 0.5 * (lo + hi) * direction


# ====================================================================== 1. square AFM: Hartree-Fock and the vertex
S_SQ = 0.5
sq = MI.AntiferromagnetQuartic.square(S=S_SQ)
hf = sq.hartree_fock(0.0, N=pick(96, 24))
kk = np.array([[0.3, 0.1], [1.0, -0.4]])
r.close("square AFM, S = 1/2: Hartree-Fock Z_c", float(np.mean(hf.spectrum(kk) / hf.lswt_spectrum(kk))),
        1 + R_OGUCHI / (2 * S_SQ), rtol=1e-6, source="Oguchi 1960")
r.close("square AFM: E/N, order S^0 (J)", hf.energy / 2, -2 * (S_SQ + R_OGUCHI / 2) ** 2, rtol=1e-6,
        source="-2J(S + r/2)^2, Hamer et al. 1992")
ref = MI.hartree_fock(MI.square_afm(S_SQ), 0.0, N=pick(96, 24))
r.close("square AFM: Hartree-Fock energy vs CollinearHeisenberg", hf.energy, ref.energy, rtol=1e-12,
        source="same Wick decoupling")

fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
fq = MI.AntiferromagnetQuartic([[1, 0], [0, 1]], [1], 1.0, [(0, 0, (1, 0), -1.0, 0.0), (0, 0, (0, 1), -1.0, 0.0)],
                               B=0.1)
rng = np.random.default_rng(7)
k1, k2, k3 = (rng.uniform(-3, 3, (20, 2)) for _ in range(3))
k4 = k1 + k2 - k3
r.close("FM limit: max |M / 4V - 1|", float(np.max(np.abs(fq.amplitude([(0, k1), (0, k2)], [(0, k3), (0, k4)])
                                                            / (4 * fm.vertex(k3, k4, k1, k2)) - 1))), 0.0,
        atol=1e-10, source="FerromagnetQuartic (Dyson vertex)")
kF = np.array([0.3, 0.1])
qp, kp = CH.default_patches(fm, kF, 0.3, n_q=pick(32, 10), n_kp=pick(96, 24))     # full: the defaults
r.close("FM limit: Born rate / FerromagnetQuartic.relaxation_rate",
        fq.relaxation_rate(kF, 0, 0.3, q_patch=qp, kp_patch=kp, bracket="difference")
        / fm.relaxation_rate(kF, 0.3, qp, kp), 1.0, rtol=1e-9, source="(16 pi/N^2) |V|^2, same quadrature")
a = sq.amplitude([(0, k1), (1, k2)], [(0, k3), (1, k4)])
b = sq.amplitude([(0, k3), (1, k4)], [(0, k1), (1, k2)])
r.close("square AFM: max |M(12->34) - M(34->12)^*| / max|M|", float(np.max(np.abs(a - np.conj(b)))
                                                                    / np.max(np.abs(a))), 0.0, atol=1e-12,
        source="Hermitian H_4 (HP)")
dm = MI.AntiferromagnetQuartic.square(S=S_SQ, vertex="dyson")
dev, gold = 0.0, []
for bands in ((0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 1, 0)):
    for _ in range(3):
        p1, p2 = rng.uniform(-1.5, 1.5, (2, 2))
        d = rng.normal(size=2); d /= np.linalg.norm(d)
        p3 = shell_k3(sq, bands, p1, p2, d)
        legs = ([(bands[0], p1), (bands[1], p2)], [(bands[2], p3), (bands[3], p1 + p2 - p3)])
        dev = max(dev, abs(abs(sq.amplitude(*legs)) / abs(dm.amplitude(*legs)) - 1))
r.close("square AFM: on-shell |M| Holstein-Primakoff / Dyson-Maleev - 1 (9 processes)", dev, 0.0, atol=1e-8,
        source="HKHH: the two forms agree on shell")
b1v, b2v, dv = np.array([1.0, 0.3]), np.array([0.4, 0.9]), np.array([np.cos(0.7), np.sin(0.7)])
lams = np.geomspace(1e-1, 1e-3, 5)
for bands in ((0, 0, 0, 0), (0, 1, 0, 1)):
    row = []
    for lam in lams:
        p1, p2 = lam * b1v, lam * b2v
        p3 = shell_k3(sq, bands, p1, p2, dv)
        row.append(abs(sq.amplitude([(bands[0], p1), (bands[1], p2)], [(bands[2], p3), (bands[3], p1 + p2 - p3)])))
    gold.append(row)
gold = np.array(gold)
_, tg = sq.modes(1e-3 * b1v)
r.close("square AFM: on-shell |M(lambda = 1e-3)| / |M(1e-2)| (aa->aa; bare u^4 ratio ~ 100)",
        gold[0, -1] / gold[0, 2], 1.0, rtol=2e-2, source="Goldstone decoupling")
stamp("square AFM: Hartree-Fock and vertex")

# ====================================================================== 2. square AFM: low-temperature Born rates
C_SQ = 2 * np.sqrt(2) * S_SQ                                      # LSWT velocity 2 sqrt2 J S
D_DIR = np.array([np.cos(0.3), np.sin(0.3)])


def _sq_rate(job):
    """Born rate of the alpha magnon at k on patches that scale with T (c q < 10 T; n_q x n_q midpoints, n_kp x n_kp
    triangle cells): the same grid in units of T/c at every T."""
    k, T, nq, nkp = job
    h = 10 * T / C_SQ
    return sq.relaxation_rate(k, 0, T, q_patch=Patch.square((0, 0), h, nq),
                              kp_patch=Patch.square((0, 0), h + 2 * np.linalg.norm(k), nkp), by_process=True)


T_LAW, NQ, NKP = 0.2, pick(32, 8), pick(160, 32)
NQ_FINE, NKP_FINE = pick((48, 200), (12, 40))
X_LAW = np.array([0.1, 0.2, 0.4, 0.8])                            # c k / T
T_SWEEP = np.array([0.1, 0.15, 0.2])                              # at c k / T = 0.4
jobs = ([(x * T_LAW / C_SQ * D_DIR, T_LAW, NQ, NKP) for x in X_LAW]
        + [(0.4 * T / C_SQ * D_DIR, T, NQ, NKP) for T in T_SWEEP[:-1]]
        + [(0.2 * T_LAW / C_SQ * D_DIR, T_LAW, NQ_FINE, NKP_FINE)])         # finer quadrature, one point


def _law():
    with mp.get_context("fork").Pool(WORKERS) as pool:
        return pool.map(_sq_rate, jobs, chunksize=1)


law = heavy("square", jobs, _law)
if law is not None:
    tot = np.array([sum(v.values()) for v in law])
    G_k = tot[:len(X_LAW)]
    G_T = np.r_[tot[len(X_LAW):len(X_LAW) + 2], G_k[2]]
    share13 = max((v["1-3"] + v["3-1"]) / sum(v.values()) for v in law)
    slope_T = np.polyfit(np.log(T_SWEEP), np.log(G_T), 1)[0]
    slope_k = np.diff(np.log(G_k)) / np.diff(np.log(X_LAW))
    print(f"square AFM, T = {T_LAW}: c k/T = {X_LAW}, Gamma_k = {G_k}, local d ln G/d ln k = {np.round(slope_k, 3)}")
    print(f"square AFM, c k/T = 0.4: T = {T_SWEEP}, Gamma = {G_T}, d ln G/d ln T = {slope_T:.3f}; "
          f"finer quadrature / default at c k/T = 0.2: {tot[-1] / G_k[1]:.4f}; largest 1-3 + 3-1 share {share13:.1e}")
    r.close("square AFM: d ln Gamma / d ln T at fixed c k/T = 0.4", slope_T, 3.0, atol=0.15,
            source="Gamma = T^3 F(ck/T): Goldstone M ~ k^0, linear dispersion (HKHH's tau^3)")
    r.close("square AFM: Born rate, (n_q, n_kp) = (48, 200) / (32, 160)", tot[-1] / G_k[1], 1.0, rtol=0.05,
            source="quadrature convergence")
    r.equal("square AFM: one-in/three-out (+ reverse) rate at low T", float(share13), 0.0,
            source="closed for a concave dispersion; Bayrakci 2013: negligible")
    stamp("square AFM: low-T rates")

# ====================================================================== 3. Neel honeycomb AFM (input.toml)
p = cfg["lifetimes"]
afm = C.model_from_config(cfg)
hc = MI.AntiferromagnetQuartic.from_config(cfg)
N_H, SIG = pick(24, 8), p["sigma"]
RATE_OPT = dict(n_q=pick(16, 6), n_kp=pick(48, 16))          # 2-2 rate within 3 % of (24, 64) and (32, 96)
st = LT.grid_states(afm, N_H, (0.0, np.inf), SIG, shift=0.0)     # unshifted: C3-symmetric grid (3x fewer rates)
g = QKTGrid(afm, N=N_H, shift=0.0)
k0 = np.array([1e-4, 0.0])
gap = float(hc.energies(k0)[0])
# activated rate at the band bottom below the gap
T_ACT = np.array([0.1, 0.15, 0.2, 0.3])


def _hc_bottom(T):
    return hc.relaxation_rate(k0, 0, T, n_q=pick(24, 6), n_kp=pick(80, 16))


if PART is None:                                                  # ~1.5 min: not a separate part
    with mp.get_context("fork").Pool(WORKERS) as pool:
        G_act = np.array(pool.map(_hc_bottom, T_ACT, chunksize=1))
    x_act = np.polyfit(1 / T_ACT, np.log(G_act), 1)[0]
    print(f"honeycomb: gap {gap:.5f}; bottom-of-band rate {G_act} at T = {T_ACT}; d ln Gamma / d(1/T) = {x_act:.4f}")
    r.true("honeycomb, T << gap: Gamma_bottom activated, -d ln Gamma/d(1/T) between gap and 2 gap",
           gap < -x_act < 2 * gap, f"{-x_act:.3f} (gap {gap:.3f})", source="one thermal magnon: n ~ e^-gap/T")
kq = np.array([0.4, 0.15])
ra = hc.relaxation_rate(kq, 0, 0.7, **RATE_OPT, by_process=True)
rb = hc.relaxation_rate(kq, 1, 0.7, **RATE_OPT, by_process=True)
r.close("honeycomb: alpha / beta rate at the same k (PT)", sum(ra.values()) / sum(rb.values()), 1.0, rtol=1e-10,
        source="PT: E_alpha(k) = E_beta(k)")
stamp("honeycomb: rates")

# lifetime channels on the grid states
T_MAIN = 0.7
blocks = [(i, j, n1, n2, spring_block(dd, kL=1.5, kT=0.3)) for i, j, n1, n2, dd, rr in afm.lattice.all_bonds(2)
          if abs(rr - 1.0) < 1e-9]
ph_hc = build_phonons(afm.lattice, [1.0, 1.0], blocks, directions="xy")
hc_bonds = [(0, 1, a_, b_) for a_, b_ in ((0, 0), (0, 1), (-1, 1))]
imps = IM.site_impurities(afm, p["impurity_density"], p["V0"])


def channels_at(T, four=True, operator="full"):
    chans = CH.all_channels(afm, st, T, impurities=imps, alpha=p["alpha"],
                            phonons=dict(model=ph_hc, dJ=0.3, S=1.0, bonds=hc_bonds, sigma=0.1, shift=0.0))
    if four:
        chans["four-magnon"] = CH.FourMagnonChannel(hc, T, operator=operator, workers=WORKERS, rate_options=RATE_OPT)
    return chans


T_LIST = pick([0.4, 0.7, 1.0], [0.4, 0.7])                     # contains T_MAIN


def honeycomb_point(T):
    ch4 = channels_at(T)
    life4 = LT.Lifetimes(st, ch4, T=T)
    life0 = LT.Lifetimes(st, {k: v for k, v in ch4.items() if k != "four-magnon"}, T=T)
    rates = life4.rates()
    q = dict(rates=rates)
    for lab, life in (("no4m", life0), ("4m", life4)):
        tau = life.on_grid(full=False)
        lin = RS.linear(g, T, "heat", "gradient", tau=tau)
        s2 = RS.second_order(g, T, "heat", "gradient", tau=tau)
        q[lab] = dict(kxx=lin["drude_xx_tau"] / afm.lattice.cell_area, k2=s2["tau"][2], k0=s2["tau"][0],
                      rta=life.conductivity(T, "heat", full=False)[0, 0])
    return q


N_SLICE = pick(8, 3)
slices = np.array_split(np.arange(st.P), N_SLICE)
K_rows = [heavy(f"K{i}", (T_MAIN, N_H, SIG, i, N_SLICE),
                lambda: hc.process_matrix(st, T_MAIN, SIG, workers=WORKERS, rows=slices[i]))
          for i in range(N_SLICE)]
res = {}
for T in T_LIST:
    res[T] = heavy(f"T{T:g}", (T, N_H, SIG, RATE_OPT), lambda: honeycomb_point(T))
    stamp(f"honeycomb channels and responses at T = {T}")

# full Boltzmann solution at T_MAIN with the grid operator (rows assembled, then symmetrized)
qm = res[T_MAIN]
Kraw = np.vstack(K_rows)
qm["asym"] = float(np.max(np.abs(Kraw - Kraw.T)) / np.abs(Kraw).max())
qm["K"] = 0.5 * (Kraw + Kraw.T)
qm["grid_rate"] = np.diag(qm["K"]) / (st.weights(T_MAIN) * T_MAIN)
ch4 = channels_at(T_MAIN)
four = ch4["four-magnon"]
four._store(st)[1:] = [qm["rates"]["four-magnon"], qm["K"]]     # cached native rates and operator
life4 = LT.Lifetimes(st, ch4, T=T_MAIN)
life0 = LT.Lifetimes(st, {k: v for k, v in ch4.items() if k != "four-magnon"}, T=T_MAIN)
qm["no4m"]["full"] = life0.conductivity(T_MAIN, "heat")[0, 0]
qm["4m"]["full"] = life4.conductivity(T_MAIN, "heat")[0, 0]
stamp(f"honeycomb: full Boltzmann solution at T = {T_MAIN}")

r.close("honeycomb: kappa_xx with tau_mag(k), responses.linear vs Lifetimes (RTA)", qm["4m"]["kxx"], qm["4m"]["rta"],
        rtol=1e-6, source="same Boltzmann sum")
r.close("honeycomb grid operator: |C - C^T| / max|C| before symmetrization", qm["asym"], 0.0, atol=1e-12,
        source="counting factors 1/2, 1/6, 1/2")
ev = np.linalg.eigvalsh(qm["K"])
r.true("honeycomb grid operator positive semidefinite", ev.min() > -1e-12 * ev.max(), f"{ev.min() / ev.max():.1e}",
       source="H theorem")
alpha_m = st.band == 0
r.close("honeycomb grid operator conserves S^z: max |C s| / max|C|",
        float(np.abs(qm["K"] @ np.where(alpha_m, -1.0, 1.0)).max() / np.abs(qm["K"]).max()), 0.0, atol=1e-12,
        source="S^z conservation")
st10 = LT.grid_states(afm, pick(10, 6), (0.0, np.inf), SIG, shift=0.0)        # an exact property: a small grid suffices
K22 = hc.process_matrix(st10, T_MAIN, SIG, processes=("2-2",), workers=WORKERS)
r.close("honeycomb 2-2 operator (N = 10) conserves N_alpha: max |C n_alpha| / max|C|",
        float(np.abs(K22 @ (st10.band == 0)).max() / np.abs(K22).max()), 0.0, atol=1e-12,
        source="alpha alpha -> alpha alpha, alpha beta -> alpha beta")
w = st.weights(T_MAIN) * st.m
nat4 = qm["rates"]["four-magnon"]
ratio_grid = float(np.sum(w * qm["grid_rate"]) / np.sum(w * nat4))
print(f"honeycomb T = {T_MAIN}: thermal average grid / native four-magnon rate {ratio_grid:.3f} (N = {N_H}, "
      f"sigma = {SIG})")
r.true("honeycomb: grid four-magnon rate / native rate (thermal average) within 30 % at N = 24",
       abs(ratio_grid - 1) < 0.3, f"{ratio_grid:.3f}", source="Gaussian delta of width sigma vs triangles")
r.true("honeycomb: four-magnon lowers kappa_xx (RTA)", all(res[T]["4m"]["rta"] < res[T]["no4m"]["rta"] for T in T_LIST),
       ", ".join(f"{res[T]['4m']['rta'] / res[T]['no4m']['rta']:.3f}" for T in T_LIST))
r.true("honeycomb: full Boltzmann / RTA larger with four-magnon (momentum-conserving part)",
       qm["4m"]["full"] / qm["4m"]["rta"] > qm["no4m"]["full"] / qm["no4m"]["rta"],
       f"{qm['4m']['full'] / qm['4m']['rta']:.3f} vs {qm['no4m']['full'] / qm['no4m']['rta']:.3f}")

# the largest tau^2 component; Drude / intrinsic ratio
c2 = np.unravel_index(np.argmax(np.abs(res[T_LIST[0]]["no4m"]["k2"])), (2, 2, 2))
lab2 = "xy"[c2[0]] + ";" + "xy"[c2[1]] + "xy"[c2[2]]
print(f"\nheat coefficients per unit area; kappa^(2)_{lab2}: Drude (tau^2) and intrinsic (tau^0) parts with tau_mag(k)")
print(f"{'T':>5} {'mean 4m rate':>13} {'kxx no4m':>10} {'kxx 4m':>10} {'k2 no4m':>11} {'k2 4m':>11} "
      f"{'k0 no4m':>11} {'k0 4m':>11} {'D/0 no4m':>9} {'D/0 4m':>9}")
for T in T_LIST:
    q = res[T]
    ww = st.weights(T) * st.m
    q["mean4"] = float(np.sum(ww * q["rates"]["four-magnon"]) / np.sum(ww))
    for lab in ("no4m", "4m"):
        q[lab]["D0"] = q[lab]["k2"][c2] / q[lab]["k0"][c2]
    print(f"{T:5.2f} {q['mean4']:13.4e} {q['no4m']['kxx']:10.4e} {q['4m']['kxx']:10.4e} {q['no4m']['k2'][c2]:11.4e} "
          f"{q['4m']['k2'][c2]:11.4e} {q['no4m']['k0'][c2]:11.4e} {q['4m']['k0'][c2]:11.4e} "
          f"{q['no4m']['D0']:9.3f} {q['4m']['D0']:9.3f}")
r.true("four-magnon reduces |Drude / tau^0| of kappa^(2) at every T",
       all(abs(res[T]["4m"]["D0"]) < abs(res[T]["no4m"]["D0"]) for T in T_LIST),
       ", ".join(f"{res[T]['4m']['D0'] / res[T]['no4m']['D0']:.3f}" for T in T_LIST))

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 4, figsize=(16.4, 3.9))
ax = axs[0]
ax.loglog(X_LAW, G_k, "o-", color=COLOR["spin"], ms=4, label=rf"$\Gamma_k$, $T = {T_LAW}J$")
ax.loglog(X_LAW, G_k[1] * X_LAW / X_LAW[1], "--", color=MUTED, lw=0.9, label=r"$\propto k$ (Bayrakci 2013)")
ax.set_xlabel(r"$ck/T$"); ax.set_ylabel(r"$1/\tau_k$ (J)")
ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.yaxis.set_minor_formatter(plt.NullFormatter())
ax.set_title(r"(a) square AFM, $S = 1/2$: Born rate", fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax = axs[1]
o = np.argsort(st.E)
rt = qm["rates"]
imp = sum(v for k_, v in rt.items() if k_.startswith("impurit") or k_.startswith("site impurities"))
parts = {"impurities": (imp, MUTED), "gilbert": (rt["gilbert"], COLOR["light"]),
         "magnon-phonon": (rt["magnon-phonon"], COLOR["heat"]), "four-magnon": (rt["four-magnon"], COLOR["spin"])}
for k_, (v, col) in parts.items():
    ax.semilogy(st.E[o], v[o], ".", ms=2, color=col, label=k_)
ax.semilogy(st.E[o], qm["grid_rate"][o], ".", ms=1, color=COLOR["spin"], alpha=0.3, label="four-magnon, grid")
ax.set_xlabel(r"$E_n(\mathbf{k})$ (J)"); ax.set_ylabel(r"$1/\tau_n(\mathbf{k})$ (J)")
ax.set_title(rf"(b) Neel honeycomb AFM, $T = {T_MAIN}J$", fontsize=9)
ax.legend(fontsize=7, frameon=False, markerscale=4)
ax = axs[2]
Ts = np.array(T_LIST)
ax.plot(Ts, [res[T]["no4m"]["rta"] for T in T_LIST], "o-", color=MUTED, ms=4, label="no four-magnon (RTA)")
ax.plot(Ts, [res[T]["4m"]["rta"] for T in T_LIST], "o-", color=COLOR["heat"], ms=4, label="with four-magnon (RTA)")
ax.plot([T_MAIN], [qm["4m"]["full"]], "s", color=COLOR["heat"], mfc="white", ms=6, label="with four-magnon (full)")
ax.plot([T_MAIN], [qm["no4m"]["full"]], "s", color=MUTED, mfc="white", ms=6)
ax.set_xlabel(r"$T$ (J)"); ax.set_ylabel(r"$\kappa_{xx}$")
ax.set_title(r"(c) $\kappa_{xx}$ with $\tau_{\rm mag}(\mathbf{k})$", fontsize=9)
ax.legend(fontsize=7, frameon=False)
ax = axs[3]
ax.plot(Ts, [abs(res[T]["no4m"]["D0"]) for T in T_LIST], "o-", color=MUTED, ms=4, label="no four-magnon")
ax.plot(Ts, [abs(res[T]["4m"]["D0"]) for T in T_LIST], "o-", color=COLOR["heat"], ms=4, label="with four-magnon")
ax.set_yscale("log")
ax.set_xlabel(r"$T$ (J)"); ax.set_ylabel(rf"$|\kappa^{{(2)}}_{{\tau^2}} / \kappa^{{(2)}}_{{\tau^0}}|$ ({lab2})")
ax.set_title(r"(d) nonlinear heat current: Drude / intrinsic", fontsize=9)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_47_afm_four_magnon", out)
stamp("figure")
r.finish()
