"""Tutorial 37: collisions between species in the Neel honeycomb antiferromagnet (engines/interspecies.py with
Bogoliubov carriers, models/vertices.py), through the Python API.

The magnet of input.toml (Neel honeycomb, J S = 1, easy axis K = -0.01, field Bz = 0.1) has two magnon branches of
opposite spin: alpha (S^z = -1, w0 + Bz) and beta (S^z = +1, w0 - Bz).  Both are Bogoliubov bosons, so a vertex
written in the Holstein-Primakoff fields has normal parts (scattering), anomalous parts (the beta_{-k-q} beta^dag_{-k}
terms) and pair parts (alpha + beta <-> phonon).  Checks:

  (1) modes: the reduced (a, b^dag) basis against the closed-form LSWT (energies, S^z = -1, +1) and against the BdG
      basis (vertices.nambu_doubled and [model] bdg = true);
  (2) magnon-phonon rates (exchange striction J(r) = J + J'(r - 1)) of alpha and beta at k = (0.6, 0) against an
      independent quadrature of the golden rule with an exact delta (the energy shell found by root finding on the
      torus of the zone), with the dispersions, the Bogoliubov amplitudes, the phonon modes and the vertex written
      here from scratch:  T -> 0 (spontaneous Cherenkov emission), finite T, and the equipartition law 1/tau ~ T
      (Streib et al., PRB 99, 184442 (2019), Sec. IV); reduced basis = BdG basis; PT symmetry alpha(k) = beta(k) at
      Bz = 0;
  (3) the collision operator with the pair processes: symmetric, positive semidefinite, conserves S^z and crystal
      momentum but not the magnon number; phonon drag of the magnon spin (zero at Bz = 0 by PT, nonzero at Bz != 0);
  (4) magnon drag of the AFM metal (s-d exchange, both sublattices): the converged drag thermopower with the magnons
      relaxing only on the electrons against the ideal magnon-drag limit S = -F_m/(n e), F_m the crystal
      momentum that grad T puts into the magnons (computed here from the closed-form LSWT); F_m -> s_m, the magnon
      entropy density, when the zone boundary is empty: the 2D form of the (2/3) C_m/(n e) of Watzman et al.,
      PRB 94, 144407 (2016), used for an antiferromagnet by Zheng et al., Sci. Adv. 5, eaat9461 (2019); here
      F_m = 0.97 s_m (zone-boundary terms); its finite-tau_m factor
      1/(1 + tau_em/tau_m); Onsager; spin-resolved drag (alpha and beta drive opposite electron spin currents);
      the energy-window prefilter.
  (5) `qkt run` ([collisions] of input.toml): the rates of alpha and the drag written to collisions.json against the
      Python API.
The partners are built with qinetic.models.partners (the same constructors as the [collisions] table): in-plane
phonons on the nearest-neighbour bonds with the exchange-striction vertex, and electrons on the magnetic sites
(orbitals A up, A down, B up, B down) with the s-d vertex.  Writes docs/images/tutorial_37_afm_collisions.png."""
import copy
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from checks import Report, results_folder, inputs, load, save_figure, style, pick  # noqa: E402

out = results_folder("tutorial_37")
cfg = inputs(HERE)

from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models import vertices as V                       # noqa: E402
from qinetic.models import partners as PTN                     # noqa: E402
from qinetic.engines import interspecies as IS                 # noqa: E402
from qinetic.engines.statistics import bose                    # noqa: E402

S, J = cfg["model"]["S"], cfg["interaction"][0]["J"]
K, BZ = cfg["anisotropy"]["K"], cfg["field"]["Bz"]
CO = cfg["collisions"]                                         # the phonon partner of the [collisions] table
K_L, K_T, MASS, DJ = CO["k_L"], CO["k_T"], CO.get("mass", 1.0), CO["dJ"]
T_HOP, J_SD, K_F = 10.0, 0.2, 0.6                              # electrons: hopping, s-d exchange, Fermi point (K_F, 0)
R_NN = [(0, 0), (0, 1), (-1, 1)]                               # cells of the three B neighbours of A


def magnet(Bz=None, bdg=False):
    """The magnon model of input.toml (reduced (a, b^dag) basis), with another field Bz or in the BdG basis."""
    c = copy.deepcopy(cfg)
    if Bz is not None:
        c["field"]["Bz"] = float(Bz)
    c["model"]["bdg"] = bool(bdg)
    return C.model_from_config(c)


def striction_vertex(m):
    return PTN.striction_vertex(m, ph, DJ, S)


def electron_mu():
    """Chemical potential with the lower spin-split band crossing the Fermi level at k = (K_F, 0)."""
    return -np.sqrt((J_SD * S) ** 2 / 4 + (T_HOP * (1 + 2 * np.cos(K_F * np.sqrt(3) / 2))) ** 2)


mag = magnet()                                                 # reduced (a, b^dag) basis
lat = mag.lattice
ph = PTN.lattice_phonons(mag, k_L=K_L, k_T=K_T, mass=MASS)
v_mp = striction_vertex(mag)
K0 = np.array([0.6, 0.0])                                      # the scattered magnons
N_RATE, A_SMEAR = CO["N_rate"], CO["adaptive"]                  # phonon grid of the single-mode rates; adaptive width
T_MP = [0.02, 0.1, 0.3, 1.0]; T_HI = 10.0
N_OP, T_OP = CO["N"], CO["T_drag"]                          # common grid of the operator
r = Report("Tutorial 37: collisions between species in the Neel honeycomb antiferromagnet")

# ====================================================================== independent closed forms (from scratch)
A1, A2 = np.array(cfg["lattice"]["a1"], float), np.array(cfg["lattice"]["a2"], float)
SITE_B = np.array(cfg["lattice"]["sites"][1], float)
RD = [n1 * A1 + n2 * A2 for n1, n2 in R_NN]                # cells of the three B neighbours of A
ED = [R + SITE_B for R in RD]                                  # bond vectors A -> B (length 1)
BREC = 2 * np.pi * np.linalg.inv(np.array([A1, A2])).T         # reciprocal vectors (rows)
CELL = abs(A1[0] * A2[1] - A1[1] * A2[0])
A0 = 3 * J * S - K * (2 * S - 1)                               # quantum single-ion term -K(2S-1)


def afm(k, Bz=BZ):
    """LSWT of the Neel honeycomb AFM in (a_k, b^dag_-k): H = [[A0 + Bz, h], [h*, A0 - Bz]], h = JS sum e^{ik.R}.
    Returns E_alpha = w0 + Bz, E_beta = w0 - Bz, u_alpha(k) = (cosh t, -e^{-i phi} sinh t) and the hole column
    w_beta(k) = (-e^{i phi(-k)} sinh t, cosh t) at -k (tanh 2t = |h|/A0, phi = arg h)."""
    k = np.atleast_2d(k)
    h = lambda kk: J * S * sum(np.exp(1j * kk @ R) for R in RD)
    hk, hm = h(k), h(-k)
    w0 = np.sqrt(A0 ** 2 - np.abs(hk) ** 2)
    t = 0.5 * np.arctanh(np.abs(hk) / A0)
    ua = np.stack([np.cosh(t), -np.exp(-1j * np.angle(hk)) * np.sinh(t)], -1)
    wb = np.stack([-np.exp(1j * np.angle(hm)) * np.sinh(t), np.cosh(t)], -1)
    return w0 + Bz, w0 - Bz, ua, wb


KD = [K_L * np.outer(e, e) + K_T * np.outer([-e[1], e[0]], [-e[1], e[0]]) for e in ED]


def phonon_freq(q):
    """Honeycomb, nearest-neighbour springs K_d = k_L e e^T + k_T e_perp e_perp^T: dynamical matrix in the periodic
    gauge, D_AA = D_BB = sum K_d / m, D_AB(q) = -sum K_d e^{i q.R_d} / m; frequencies ascending."""
    return np.sqrt(np.maximum(np.linalg.eigvalsh(_dyn(q)), 0.0))


def _dyn(q):
    q = np.atleast_2d(q)
    D = np.zeros((len(q), 4, 4), complex)
    on = sum(KD)
    D[:, :2, :2] = on; D[:, 2:, 2:] = on
    AB = -sum(Kd[None] * np.exp(1j * q @ R)[:, None, None] for Kd, R in zip(KD, RD))
    D[:, :2, 2:] = AB; D[:, 2:, :2] = np.conj(np.swapaxes(AB, 1, 2))
    return D / MASS


def phonon_modes(q):
    """Frequencies (P, 4) and displacement amplitudes eps (P, site, xy, mode) = e / sqrt(2 m w)."""
    w2, U = np.linalg.eigh(_dyn(q))
    w = np.sqrt(np.maximum(w2, 1e-300))
    return w, U.reshape(len(w), 2, 2, 4) / np.sqrt(2 * MASS * w)[:, None, None, :]


def striction(kind, k1, k2, q):
    """|M|^2 (P, 4 phonon modes) of H_mp = S J' sum_bonds [e_d.(u_B(R + R_d) - u_A(R))] c_d^dag c_d,
    c_d = psi_A(R) + psi_B(R + R_d) (the antiferromagnetic bond: a_A^dag a_A + b_B^dag b_B + a_A b_B + h.c.), for
      'aa': alpha(k1) + ph(q) -> alpha(k2 = k1 + q);  'bb': beta(k1) + ph(q) -> beta(k2);
      'ab': alpha(k1) + beta(k2) -> ph(q = k1 + k2)."""
    _, eps = phonon_modes(q)
    vd = lambda kk, R: np.stack([np.ones(len(kk)), np.exp(1j * kk @ R)], -1)
    M = 0.0
    for R, e in zip(RD, ED):
        U = np.exp(1j * q @ R)[:, None] * np.einsum("a,pam->pm", e, eps[:, 1]) - np.einsum("a,pam->pm", e, eps[:, 0])
        if kind == "aa":
            f = np.conj(np.sum(vd(k2, R) * afm(k2)[2], 1)) * np.sum(vd(k1, R) * afm(k1)[2], 1)
        elif kind == "bb":
            f = np.conj(np.sum(vd(-k1, R) * afm(k1)[3], 1)) * np.sum(vd(-k2, R) * afm(k2)[3], 1)
        else:
            f = np.conj(np.sum(vd(k1, R) * afm(k1)[2], 1)) * np.sum(vd(-k2, R) * afm(k2)[3], 1)
        M = M + U * f[:, None]
    return np.abs(S * DJ * M) ** 2


# ------------------------------------------------------------------ exact-delta quadrature on the torus
NQ = pick(1600, 400)
UG = (np.arange(NQ) + 0.5) / NQ - 0.5
QG = (UG[:, None, None] * BREC[0] + UG[None, :, None] * BREC[1]).reshape(-1, 2)
WG = phonon_freq(QG)                                           # phonon frequencies on the torus grid


def shell(F, Fgrid):
    """Points of the energy shell F(q) = 0, q = u1 b1 + u2 b2 on the torus, with weights such that
    int du1 du2 g delta(F) = sum g weight.  Each piece of the contour is integrated along the direction in which F
    varies faster: roots in u2 on rows of fixed u1 (kept where |dF/du2| >= |dF/du1|, weight 1/(NQ |dF/du2|)) and
    roots in u1 on columns of fixed u2 (kept where |dF/du1| > |dF/du2|), so that the 1/|dF| weight stays bounded
    where the contour turns (a single family of rows would leave an O(NQ^-1/2) error there).  Roots bracketed on the
    NQ-point grid and bisected."""
    Fg = Fgrid.reshape(NQ, NQ)
    pts, wts, h = [], [], 1e-7
    for axis in (1, 0):                                        # axis 1: roots in u2; axis 0: roots in u1
        i, j = np.nonzero(np.sign(Fg) * np.sign(np.roll(Fg, -1, axis=axis)) < 0)
        fixed, a, fa = (UG[i], UG[j], Fg[i, j]) if axis == 1 else (UG[j], UG[i], Fg[i, j])
        f = (lambda c, fx=fixed: F(fx, c)) if axis == 1 else (lambda c, fx=fixed: F(c, fx))
        b = a + 1.0 / NQ
        for _ in range(48):
            c = 0.5 * (a + b); fc = f(c); left = np.sign(fc) == np.sign(fa)
            a, fa, b = np.where(left, c, a), np.where(left, fc, fa), np.where(left, b, c)
        c = 0.5 * (a + b)
        u1, u2 = (fixed, c) if axis == 1 else (c, fixed)
        d1 = (F(u1 + h, u2) - F(u1 - h, u2)) / (2 * h)
        d2 = (F(u1, u2 + h) - F(u1, u2 - h)) / (2 * h)
        keep = np.abs(d2) >= np.abs(d1) if axis == 1 else np.abs(d1) > np.abs(d2)
        dn = d2 if axis == 1 else d1
        pts.append(np.c_[u1, u2][keep]); wts.append(1.0 / (NQ * np.abs(dn[keep])))
    u = np.concatenate(pts)
    return u[:, :1] * BREC[0] + u[:, 1:] * BREC[1], np.concatenate(wts)


def q_of(u1, u2):
    return u1[:, None] * BREC[0] + u2[:, None] * BREC[1]


def channels(band, k0):
    """Every channel of the magnon (band, k0) and phonon branch: list of (kind, shell weight x |M|^2, statistical
    factor(T), its classical limit / T)."""
    k0 = k0[None]
    EX = afm(k0)[band][0]
    other = 1 - band
    out = []
    for m in range(4):
        wq = lambda u1, u2, m=m: phonon_freq(q_of(u1, u2))[:, m]
        Eb = lambda kk, b: afm(kk)[b]
        # absorption X(k0) + ph(q) -> X(k0 + q)
        F = lambda u1, u2: Eb(k0 + q_of(u1, u2), band) - EX - wq(u1, u2)
        q, wt = shell(F, Eb(k0 + QG, band) - EX - WG[:, m])
        if len(q):
            w = phonon_freq(q)[:, m]
            g2 = striction("aa" if band == 0 else "bb", np.repeat(k0, len(q), 0), k0 + q, q)[:, m]
            out.append(("absorption", wt * g2, lambda T, w=w: bose(w, T) - bose(EX + w, T),
                        lambda w=w: (1 / w - 1 / (EX + w))))
        # emission X(k0 - q) + ph(q) -> X(k0)
        F = lambda u1, u2: EX - Eb(k0 - q_of(u1, u2), band) - wq(u1, u2)
        q, wt = shell(F, EX - Eb(k0 - QG, band) - WG[:, m])
        if len(q):
            w, Ei = phonon_freq(q)[:, m], Eb(k0 - q, band)
            g2 = striction("aa" if band == 0 else "bb", k0 - q, np.repeat(k0, len(q), 0), q)[:, m]
            out.append(("emission", wt * g2, lambda T, w=w, Ei=Ei: 1 + bose(w, T) + bose(Ei, T),
                        lambda w=w, Ei=Ei: (1 / w + 1 / Ei)))
        # pair X(k0) + Z(q - k0) -> ph(q), Z the other branch
        F = lambda u1, u2: wq(u1, u2) - EX - Eb(q_of(u1, u2) - k0, other)
        q, wt = shell(F, WG[:, m] - EX - Eb(QG - k0, other))
        if len(q):
            Ez = Eb(q - k0, other)
            k0r = np.repeat(k0, len(q), 0)
            g2 = (striction("ab", k0r, q - k0r, q) if band == 0 else striction("ab", q - k0r, k0r, q))[:, m]
            out.append(("pair", wt * g2, lambda T, Ez=Ez: bose(Ez, T) - bose(EX + Ez, T),
                        lambda Ez=Ez: (1 / Ez - 1 / (EX + Ez))))
    return out


def quad_rate(chs, T, kind=None):
    return 2 * np.pi * sum(np.sum(g * fac(T)) for kd, g, fac, _ in chs if kind in (None, kd))


def quad_slope(chs):
    """lim T -> inf (1/tau)/T: every Bose factor n(x) -> T/x."""
    return 2 * np.pi * sum(np.sum(g * cl()) for _, g, _, cl in chs)


# ====================================================================== (1) modes
t0 = time.time()
kk = np.random.default_rng(7).uniform(-2, 2, (50, 2))
E, u, w, v, ok = IS.bogoliubov_modes(mag, kk)
Ea, Eb, _, _ = afm(kk)
r.close("modes: max |E_alpha - (w0 + Bz)|, |E_beta - (w0 - Bz)|", max(np.abs(E[:, 0] - Ea).max(),
                                                                        np.abs(E[:, 1] - Eb).max()), 0.0, atol=1e-12,
        source="closed-form LSWT")
Bm = IS.Bands(mag, 8, shift=0.5)
spin = Bm.charge(mag.species.charges["spin"])
r.close("modes: spin of alpha", float(np.mean(spin[:, 0])), -1.0, atol=1e-12, source="S^z = -1")
r.close("modes: spin of beta", float(np.mean(spin[:, 1])), 1.0, atol=1e-12, source="S^z = +1")
mag_bdg = V.nambu_doubled(mag)
mag_cfg = magnet(bdg=True)
dmax = max(np.abs(np.sort(IS.bogoliubov_modes(m, kk)[0], 1) - np.sort(E, 1)).max() for m in (mag_bdg, mag_cfg))
r.close("modes: BdG basis (nambu_doubled, [model] bdg = true) vs reduced", dmax, 0.0, atol=1e-11,
        source="same spectrum")

# ====================================================================== (2) magnon-phonon rates
Bp = IS.Bands(ph, N_RATE)
rate = {}
for band, name in ((0, "alpha"), (1, "beta")):
    chs = channels(band, K0)
    for T in T_MP:
        q = IS.carrier_rate_at(mag, K0, band, Bp, v_mp, T, sigma=1e-4, adaptive=A_SMEAR)
        rate[name, T] = (q, quad_rate(chs, T))
        print(f"  {name}, T = {T:g}: " + ", ".join(f"{kd} {q[kd]:.5e} / {quad_rate(chs, T, kd):.5e}"
                                                   for kd in ("absorption", "emission", "pair")), flush=True)
        r.close(f"m-p: 1/tau of {name} at k = (0.6, 0), T = {T:g}", q["total"], rate[name, T][1], rtol=0.01,
                source="quadrature, exact delta" + (" (Cherenkov emission)" if T < 0.05 else ""))
    hi = IS.carrier_rate_at(mag, K0, band, Bp, v_mp, T_HI, sigma=1e-4, adaptive=A_SMEAR)["total"]
    rate[name, "slope"] = (hi / T_HI, quad_slope(chs))
    # classical limit: the next term of n(x) = T/x - 1/2 + x/12T cancels in every factor; O((x/T)^2/12) remains
    r.close(f"m-p: (1/tau)/T of {name} at T = {T_HI:g}", hi / T_HI, rate[name, "slope"][1], rtol=0.02,
            source="equipartition 1/tau ~ T (Streib et al. 2019)")
p_share = rate["alpha", 1.0][0]["pair"] / rate["alpha", 1.0][0]["total"]
r.true("m-p: pair channel alpha + beta -> optical phonon is active (T = 1)", p_share > 0.01,
       f"{100 * p_share:.1f} % of the rate", source="anomalous Bogoliubov terms")
print(f"magnon-phonon rates: {time.time() - t0:.0f} s", flush=True)

t0 = time.time()
Bs = IS.Bands(ph, pick(200, 60))
red_r = [IS.carrier_rate_at(mag, K0, b, Bs, v_mp, 0.3, sigma=0.02) for b in (0, 1)]
for mb, label in ((mag_bdg, "nambu_doubled"), (mag_cfg, "[model] bdg = true")):
    vb = striction_vertex(mb)
    # BdG bands are ordered by energy: alpha (w0 + Bz) first
    d = max(abs(IS.carrier_rate_at(mb, K0, b, Bs, vb, 0.3, sigma=0.02)["total"] / red_r[b]["total"] - 1)
            for b in (0, 1))
    r.close(f"m-p: rates in the BdG basis ({label}) / reduced basis - 1", d, 0.0, atol=1e-9,
            source="same physics, other basis")
mag0 = magnet(Bz=0.0)
v0 = striction_vertex(mag0)
ra, rb = (IS.carrier_rate_at(mag0, K0, b, Bs, v0, 0.3, sigma=0.02)["total"] for b in (0, 1))
r.close("m-p: Bz = 0, 1/tau(alpha, k) / 1/tau(beta, k) - 1", ra / rb - 1, 0.0, atol=1e-10,
        source="PT maps alpha(k) to beta(k)")
r.true("m-p: Bz = 0.1 splits them", abs(red_r[0]["total"] / red_r[1]["total"] - 1) > 1e-3,
       f"ratio {red_r[0]['total'] / red_r[1]['total']:.4f}", source="")
print(f"bases and PT: {time.time() - t0:.0f} s", flush=True)

# ====================================================================== (3) the collision operator with pairs
t0 = time.time()
op = {}
for Bz in (BZ, 0.0):
    m_ = magnet(Bz=Bz)
    A, B = IS.Bands(m_, N_OP, shift=0.5), IS.Bands(ph, N_OP)
    c = IS.Interspecies(A, B, striction_vertex(m_), sigma=0.02, adaptive=A_SMEAR, normal_only=True)
    ch = {"spin_m": c.stack(A.charge(m_.species.charges["spin"]), None), "heat_m": c.stack(A.E, None),
          "heat_ph": c.stack(None, B.E)}
    names, L = IS.coupled_response(c, T_OP, CO["tau_A"], CO["tau_B"], ch)
    op[Bz] = (c, A, L)
coll, A, L = op[BZ]
Cop = coll.operator(T_OP).toarray()
sc = np.abs(Cop).max()
r.true("operator: pair processes alpha + beta <-> phonon on the grid", coll.n_pairs > 0,
       f"{coll.n_pairs} pairs, {coll.n_processes} scatterings", source="")
r.close("operator: max |C - C^T| / max |C|", np.abs(Cop - Cop.T).max() / sc, 0.0, atol=1e-15, source="symmetric")
r.true("operator: positive semidefinite (H theorem)", np.linalg.eigvalsh(Cop).min() > -1e-12 * sc,
       f"min eigenvalue {np.linalg.eigvalsh(Cop).min() / sc:.1e}", source="C = sum P e e^T")
p = coll.momenta()
for name, x in (("total S^z", coll.stack(A.charge(mag.species.charges["spin"]), None)),
                ("crystal momentum x", p[:, 0]), ("crystal momentum y", p[:, 1])):
    r.close(f"operator: |C x| / (|C| |x|), x = {name}", np.abs(Cop @ x).max() / (sc * np.abs(x).max()), 0.0,
            atol=1e-13, source="conserved per process")
nres = np.abs(Cop @ coll.stack(1.0, None)).max() / sc
r.true("operator: the magnon number is NOT conserved (pairs)", nres > 1e-6, f"|C N| / |C| = {nres:.1e}",
       source="confluence")
iS, iQ = 0, 2
# exact PT needs a grid without the K points (N not a multiple of 3): there two phonon branches are degenerate and the
# Boltzmann populations of an arbitrary basis of the pair are coupled differently to alpha and beta
lspin = {Bz: op[Bz][2][iS, 0, iQ, 0] / op[Bz][2][1, 0, iQ, 0] for Bz in op}
r.close("phonon drag of the magnon spin, Bz = 0: L^{S_m, Q_ph} / L^{Q_m, Q_ph}", lspin[0.0], 0.0, atol=1e-10,
        source="PT: alpha and beta dragged equally")
r.true(f"phonon drag of the magnon spin, Bz = {BZ:g}", abs(lspin[BZ]) > 1e-4, f"{lspin[BZ]:.3e}",
       source="branch imbalance")
print(f"operator: {time.time() - t0:.0f} s", flush=True)

# ====================================================================== (4) magnon drag of the AFM metal
t0 = time.time()
T_DRAG, TAU_E, TAU_M = 0.3, 1.0, 20.0                          # temperature; electron and magnon relaxation times
N_DRAG = pick((36, 48, 72), (12, 16, 20))                                         # common grids of the scan (Richardson on all three)


def drag(N, Bz=None, window=True, T=T_DRAG):
    """Coupled Boltzmann equation of electrons + Neel magnons (s-d exchange) on an N x N grid (electrons shifted by
    1/2, magnons unshifted), the magnons in the BdG basis.  Energy-window prefilter |E - mu| < 16 T, magnons below
    20 T.  tau_m = inf: the magnons relax only on the electrons (ideal drag); also tau_m = TAU_M.  Spin-resolved
    drive: the heat of one magnon branch at a time."""
    m = V.nambu_doubled(magnet(Bz))
    el, sz, vsd = PTN.sd_electrons(m, t=T_HOP, mu=electron_mu(), J_sd=J_SD, S=S)
    tb = time.time()
    A = IS.Bands(el, N, shift=0.5, resolve=sz)
    B = IS.Bands(m, N, resolve=m.species.charges["spin"])
    kw = dict(window=(-16 * T, 16 * T), boson_max=20 * T) if window else {}
    coll = IS.Interspecies(A, B, vsd, sigma=0.01 * T, adaptive=A_SMEAR, normal_only=True, **kw)
    t_build = time.time() - tb
    alpha = B.charge(m.species.charges["spin"]) < 0
    ch = {"charge": coll.stack(-1.0, None), "sz": coll.stack(A.charge(sz), None), "heat_m": coll.stack(None, B.E),
          "heat_alpha": coll.stack(None, B.E * alpha), "heat_beta": coll.stack(None, B.E * ~alpha)}
    names, L = IS.coupled_response(coll, T, TAU_E, np.inf, ch, solver="cg", tol=1e-12)
    _, Lf = IS.coupled_response(coll, T, TAU_E, TAU_M, {k: ch[k] for k in ("charge", "heat_m")}, solver="cg",
                                tol=1e-12)
    i = {n: names.index(n) for n in names}
    GA, GB = coll.rates(T)
    wA = A.weight(T)
    res = dict(N=N, Bz=BZ if Bz is None else float(Bz), n_processes=int(coll.n_processes), t_build=t_build,
               L_cc=L[i["charge"], 0, i["charge"], 0], L_cQ=L[i["charge"], 0, i["heat_m"], 0],
               L_Qc=L[i["heat_m"], 0, i["charge"], 0], L_s_alpha=L[i["sz"], 0, i["heat_alpha"], 0],
               L_s_beta=L[i["sz"], 0, i["heat_beta"], 0], L_c_alpha=L[i["charge"], 0, i["heat_alpha"], 0],
               L_c_beta=L[i["charge"], 0, i["heat_beta"], 0],
               S_drag_taum=Lf[0, 0, 1, 0] / (T * Lf[0, 0, 0, 0]), tauGamma_e=TAU_E * np.sum(GA * wA) / np.sum(wA))
    res["S_drag"] = res["L_cQ"] / (T * res["L_cc"])
    # Watzman factor Gamma_em / (Gamma_em + 1/tau_m) per magnon mode, weighted by the drag weight w E v_x k_x
    wt = B.weight(T) * B.E * B.v[..., 0] * B.kc[:, :1] * B.valid
    res["watzman_factor"] = float(np.sum(wt * GB / (GB + 1 / TAU_M)) / np.sum(wt))
    print(f"  drag N = {N}, Bz = {res['Bz']:g}, window {window}: {res['n_processes']} processes, build "
          f"{t_build:.1f} s, S_drag = {res['S_drag']:.6e}", flush=True)
    return res


runs = [drag(N) for N in N_DRAG]
N_NW = pick((24, 36), (10, 12))                                               # grids of the prefilter test (full lists are O(N^4))
no_window = {N: drag(N, window=False) for N in N_NW}
windowed = {N_NW[0]: drag(N_NW[0]), N_NW[1]: runs[0]}                   # runs[0]: N = N_NW[1]
field_scan = [drag(N_DRAG[1], Bz=b) for b in (0.0, 0.05)]
field0 = field_scan[0]
T = T_DRAG


def magnon_entropy(Bz, n=pick(1200, 300)):
    """s_m = (1/A_c) < sum_branches [x n - ln(1 - e^{-x})] >_zone, x = E/T (closed-form LSWT, torus mean)."""
    u = (np.arange(n) + 0.5) / n
    q = (u[:, None, None] * BREC[0] + u[None, :, None] * BREC[1]).reshape(-1, 2)
    out_ = 0.0
    for Eb_ in afm(q, Bz)[:2]:
        x = Eb_ / T
        out_ += np.mean(x / np.expm1(x) - np.log(-np.expm1(-x)))
    return out_ / CELL


def magnon_momentum_injection(Bz, n=pick(1200, 300), h=1e-6):
    """F_m/grad T = (1/A_c) < sum_branches k_x v_x (E/T) n (1 + n) / T >_zone: the crystal momentum that grad T puts
    into the magnons per unit time (k in the parallelogram zone u in [-1/2, 1/2)^2 of the grid, v_x by central
    differences of the closed-form LSWT).  Integrating by parts in k gives (u + P)/T = s_m only up to the terms on the
    zone boundary; these carry the weight e^{-w_M/T} of the zone-boundary magnons (w_M = 2.83 at M, 9.4 T here), but
    with their large momentum they still remove 3 % of s_m.  With normal processes only, this is all the momentum the
    electrons receive."""
    u = (np.arange(n) + 0.0) / n
    u = u - np.floor(u + 0.5)
    q = (u[:, None, None] * BREC[0] + u[None, :, None] * BREC[1]).reshape(-1, 2)
    dx = np.array([h, 0.0])
    out_ = 0.0
    for b in (0, 1):
        E_ = afm(q, Bz)[b]
        v = (afm(q + dx, Bz)[b] - afm(q - dx, Bz)[b]) / (2 * h)
        x = E_ / T
        nb = 1 / np.expm1(x)
        out_ += np.mean(q[:, 0] * v * x * nb * (1 + nb)) / T
    return out_ / CELL


def electron_density(n=pick(1200, 300)):
    """n_e = (1/A_c) < sum_{spin, band} f(E - mu) >, E = +-sqrt(D^2/4 + t^2 |f(k)|^2) (both spins alike)."""
    u = (np.arange(n) + 0.5) / n
    k = (u[:, None, None] * BREC[0] + u[None, :, None] * BREC[1]).reshape(-1, 2)
    f = np.abs(sum(np.exp(1j * k @ R) for R in RD))
    D, mu = J_SD * S, electron_mu()
    E = np.sqrt(D ** 2 / 4 + (T_HOP * f) ** 2)
    occ = lambda x: 0.5 * (1 - np.tanh(0.5 * x / T))
    return 2 * np.mean(occ(-E - mu) + occ(E - mu)) / CELL


Ns = np.array([x["N"] for x in runs], float); Sd = np.array([x["S_drag"] for x in runs])
s_m, n_e = magnon_entropy(BZ), electron_density()
S_ideal = -s_m / n_e
if len(runs) >= 3:                                             # Richardson with the observed order
    S1, S2, S3 = Sd[-3:]; N1, N2, N3 = Ns[-3:]
    pord = np.log(abs((S1 - S2) / (S2 - S3))) / np.log(N2 / N1) if (S1 - S2) * (S2 - S3) > 0 else 2.0
    S_inf = S3 + (S3 - S2) / ((N3 / N2) ** pord - 1)
else:
    pord, S_inf = np.nan, Sd[-1]
last = runs[-1]
print(f"drag: s_m = {s_m:.5e}, n_e = {n_e:.5e}, grids {Ns.astype(int).tolist()} -> S = {Sd.tolist()}, "
      f"order {pord:.2f}, extrapolated {S_inf:.5e}; tau_e Gamma_e = {last['tauGamma_e']:.1e}")
r.close(f"drag: Onsager L^{{e, Q_m}} = L^{{Q_m, e}} (N = {last['N']})", last["L_cQ"], last["L_Qc"], rtol=1e-7,
        source="drag thermopower = drag Peltier / T")
# Ideal drag: with normal processes only and tau_m = inf, all the crystal momentum that grad T puts into the magnons
# reaches the electrons, so S = -F_m/(n e) with F_m the magnon momentum injection; F_m = s_m (Watzman et al.) up to the
# zone-boundary terms of magnon_momentum_injection.  The electrons turn momentum into current with v_F/k_F, the same
# ratio as in L^{ee} (circular Fermi surface); what remains is the grid noise of that ratio (0.5 % on 36^2 - 48^2).
F_m = magnon_momentum_injection(BZ)
S_mom = -F_m / n_e
print(f"drag: magnon momentum injection F_m = {F_m:.5e} = {F_m / s_m:.4f} s_m (zone-boundary terms)")
r.close(f"drag: S_drag, grid {int(Ns[-1])}^2 extrapolated (tau_m = inf), k_B/e", S_inf, S_mom, rtol=0.01,
        source="ideal drag -F_m/(n e), lattice momentum")
r.close("drag: lattice momentum injection F_m / s_m", F_m / s_m, 1.0, rtol=0.05,
        source="hydrodynamic limit (u + P)/T = s_m (Watzman et al.)")
r.close(f"drag: S(tau_m = {TAU_M:g}) / S(inf)", last["S_drag_taum"] / last["S_drag"],
        last["watzman_factor"], rtol=0.02, source="Watzman et al.: 1/(1 + tau_em/tau_m), mode-resolved")
# The window drops processes with a carrier outside |E - mu| < 16 T.  On shell their weight is ~e^{-16}, but a process
# is kept on the grid when |E_f - E_i - w| < 5 sigma, and the adaptive width of the fast electrons (v ~ 15, sigma ~ 1
# on these grids) lets a final state outside the window carry an on-shell weight that is not small.  The difference
# therefore vanishes with the width, i.e. with the grid (it is not the e^{-16} tail).
dev = {N: abs(windowed[N]["S_drag_taum"] / no_window[N]["S_drag_taum"] - 1) for N in N_NW}
print("prefilter: |S_window / S_full - 1| (tau_m = %g): " % TAU_M + ", ".join(f"N = {N}: {dev[N]:.2e}" for N in N_NW)
      + "; tau_m = inf: " + ", ".join(f"N = {N}: {abs(windowed[N]['S_drag'] / no_window[N]['S_drag'] - 1):.2e}"
                                      for N in N_NW))
nw, same = no_window[N_NW[1]], windowed[N_NW[1]]
r.close(f"prefilter: S(tau_m = {TAU_M:g}) with the energy window / without (N = 36)",
        same["S_drag_taum"] / nw["S_drag_taum"], 1.0, rtol=1e-3, source="broadened shells at the window edge")
r.true("prefilter: the difference shrinks with the grid (delta width ~ 1/N)", dev[N_NW[1]] < 0.5 * dev[N_NW[0]],
       f"{dev[N_NW[0]]:.1e} (N = {N_NW[0]}) -> {dev[N_NW[1]]:.1e} (N = {N_NW[1]})", source="-> 0 as sigma -> 0")
r.true("prefilter: speed-up of the process list", nw["t_build"] > 2 * same["t_build"],
       f"{nw['t_build'] / same['t_build']:.1f} x ({nw['n_processes']} -> {same['n_processes']} processes)", source="",
       golden=False)                                           # wall-clock timing
f0 = field0
r.close("spin-resolved drag, Bz = 0: charge drag alpha / beta", f0["L_c_alpha"] / f0["L_c_beta"], 1.0, rtol=1e-6,
        source="PT")
r.close("spin-resolved drag, Bz = 0: spin drag alpha / beta", f0["L_s_alpha"] / f0["L_s_beta"], -1.0, rtol=1e-6,
        source="alpha flips up -> down, beta down -> up")
ref = [x for x in runs if x["N"] == f0["N"]][0]                 # the input field on the grid of the field scan
net = (ref["L_s_alpha"] + ref["L_s_beta"]) / abs(ref["L_s_alpha"])
r.true(f"spin-resolved drag, Bz = {BZ:g}: net electron spin current", abs(net) > 1e-3, f"{net:.3e} of the alpha part",
       source="branch imbalance")
print(f"drag: {time.time() - t0:.0f} s")

# ====================================================================== (5) the [collisions] run of input.toml
if os.path.isfile(os.path.join(out, "collisions.json")):
    run = load(out, "collisions.json")
    Bq = Bp                                                    # N_rate, sigma_rate, adaptive as in (2)
    for a_, Tc in enumerate(run["T"]):
        api = rate["alpha", Tc][0] if ("alpha", Tc) in rate else IS.carrier_rate_at(
            mag, CO["points"][0], CO["band"], Bq, v_mp, Tc, sigma=CO["sigma_rate"], adaptive=CO.get("adaptive"))
        r.close(f"qkt run [collisions]: 1/tau of alpha at k = (0.6, 0), T = {Tc:g}", run["rates"]["total"][a_][0],
                api["total"], rtol=1e-10, source="Python API")
        r.close(f"qkt run [collisions]: pair channel, T = {Tc:g}", run["rates"]["pair"][a_][0], api["pair"],
                rtol=1e-10, atol=1e-30, source="Python API")
    d = run["drag"]
    r.close(f"qkt run [collisions]: L^{{Q_m, Q_ph}} on the {N_OP}^2 grid", d["drag"], op[BZ][2][1, 0, 2, 0], rtol=1e-8,
            source="Python API, (3)")
    r.close("qkt run [collisions]: phonon drag of the magnon heat, Onsager", d["drag"], d["drag_reverse"], rtol=1e-8,
            source="L^{Q_m, Q_ph} = L^{Q_ph, Q_m}")
    r.true("qkt run [collisions]: operator symmetric and positive semidefinite",
           d["asymmetry"] < 1e-14 and d["min_eigenvalue"] > -1e-12,
           f"asymmetry {d['asymmetry']:.1e}, min eigenvalue {d['min_eigenvalue']:.1e}", source="H theorem")
else:
    print(f"no {os.path.join(out, 'collisions.json')}: run `qkt run` first for the [collisions] rows")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))
a = ax[0]
Tq = np.geomspace(0.01, 20, 60)
for band, name, mk in ((0, "alpha", "o"), (1, "beta", "^")):
    a.plot(T_MP + [T_HI], [rate[name, t][0]["total"] for t in T_MP] + [rate[name, "slope"][0] * T_HI], mk,
           color=COLOR["spin"], ms=4, mfc=COLOR["spin"] if band == 0 else "white",
           label=rf"Qinetic $\{name}$ ($S^z={'-1' if band == 0 else '+1'}$)")
    a.plot(T_MP, [rate[name, t][1] for t in T_MP], "s", mfc="none", color=INK, ms=7,
           label="quadrature (exact $\\delta$)" if band == 0 else None)
    a.plot(Tq, rate[name, "slope"][1] * Tq, "--", color=MUTED, lw=0.9, label=r"equipartition $\propto T$" if band == 0
           else None)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"$k_BT/JS$"); a.set_ylabel(r"$\hbar/\tau$ at $k=(0.6,0)$")
a.set_title("magnon-phonon (exchange striction)", fontsize=9); a.legend(fontsize=6.5)
a = ax[1]
x = 1 / Ns ** 2
a.plot(x, Sd, "o-", color=COLOR["heat"], ms=4, label=r"Qinetic, $\tau_m=\infty$")
a.plot([0], [S_inf], "*", color=COLOR["heat"], ms=9, label="Richardson")
a.axhline(S_mom, color=INK, ls="-", lw=0.9, label=r"ideal drag $-F_m/ne$ (lattice)")
a.axhline(S_ideal, color=MUTED, ls="--", lw=1, label=r"continuum $-s_m/ne$")
a.set_xlabel(r"$1/N^2$"); a.set_ylabel(r"$S_{\rm drag}$ ($k_B/e$)"); a.set_xlim(left=-0.02 * x.max())
a.set_title("magnon-drag thermopower (s-d)", fontsize=9); a.legend(fontsize=7)
a = ax[2]
fl = sorted(field_scan + [ref], key=lambda z: z["Bz"])
Bzs = [z["Bz"] for z in fl]
nrm = abs(f0["L_s_alpha"])
a.plot(Bzs, [z["L_s_alpha"] / nrm for z in fl], "o-", color=COLOR["spin"], ms=4, label=r"$\alpha$ drive")
a.plot(Bzs, [z["L_s_beta"] / nrm for z in fl], "^--", color=COLOR["spin"], mfc="white", ms=4, label=r"$\beta$ drive")
a.plot(Bzs, [(z["L_s_alpha"] + z["L_s_beta"]) / nrm for z in fl], "s-", color=INK, ms=4, label="net")
a.set_xlabel(r"$B_z/JS$"); a.set_ylabel(r"electron spin drag $L^{s,Q_m}$ (norm.)")
a.set_title("spin-resolved drag", fontsize=9); a.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.02, 0.6))
fig.tight_layout()
save_figure(fig, "tutorial_37_afm_collisions", out)
r.finish()
