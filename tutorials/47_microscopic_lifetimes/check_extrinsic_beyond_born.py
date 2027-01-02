"""Tutorial 47, section: the extrinsic tau^0 second-order heat current beyond Gaussian point disorder
(qinetic.engines.extrinsic_nonlinear).  Companion of check_extrinsic_q0.py (Gaussian site impurities, Born).  Here:
  * non-Gaussian disorder: impurities of one fixed strength (<V^3> = V1^3) skew-scatter the populations with the
    third-order rate omega^(3a) of N. A. Sinitsyn et al., PRB 75, 045315 (2007), Eq. (9) (third=True);
  * extended impurities: a C3-symmetric star defect (a site and its three neighbours, both sublattices), which has
    skew scattering (a single-site impurity has none: rank-1 T matrix);
  * the energy renormalization (principal part of the collision integral, Re Sigma, principal=True);
  * crossed (X, Psi) diagrams of I. A. Ado et al., EPL 111, 37004 (2015): not in the collision integral; their size
    is estimated from the skew-type part of the tau^0 current (variant 'nofeed') and the massive-Dirac ratio.
Literature checks: massive Dirac fermions, V1^3 skew Hall conductivity against Sinitsyn Eq. (72) (dirac_closed_forms
'sk3'); the ladder part of the Gaussian skew (1/3 of Sinitsyn's omega^(4a)) against Eq. (68); a ferromagnet with star
defects against the semiclassical impurity.ImpurityTransport (same rates, independent code).
Conventions: hbar = k_B = 1; per cell, j_c = -sum kappa^(n)_{c;ab} d_aT d_bT (engines.responses); C3 invariant
kappa_xxx = -kappa_xyy = -kappa_yxy.  Writes docs/images/tutorial_47_extrinsic_q0_beyond_born.png."""
import os
import sys
import time

import numpy as np

# the Born-Markov (Redfield) collision integral without the fourth-order rates: the theory these checks document
# (engines.extrinsic_nonlinear, BORN FORMS; README "Born forms")
LEGACY = dict(form="redfield", fourth=False)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick, results_folder, save_figure, style  # noqa: E402

from qinetic.engines import extrinsic_nonlinear as EX            # noqa: E402
from qinetic.engines import impurity as IM                        # noqa: E402
from qinetic.engines import lifetimes as LT                       # noqa: E402
from qinetic.engines.kinetic import QKTGrid                       # noqa: E402
from qinetic.inputs import config as C                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_47")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 47, section: extrinsic tau^0 heat current beyond Gaussian point disorder")

N, SIG = pick(24, 8), 0.3
NI, V = 0.02, 0.4                    # impurities per cell (each kind), strength (J); V1 = V: one fixed strength
TEMPS = [0.4, 0.55, 0.7, 0.85, 1.0, 1.2]
D2S = [0.1, 0.2, 0.3, 0.4]
T0 = 0.7
hall = lambda L: 0.5 * (L[0, 1] - L[1, 0])
big = lambda X: float(np.max(np.abs(X)))


def invariant(k):
    """kappa_xxx = -kappa_xyy = -kappa_yxy = -kappa_yyx (C3), averaged."""
    return (k[0, 0, 0] - k[0, 1, 1] - k[1, 0, 1] - k[1, 1, 0]) / 4


def afm(D=None):
    c = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    c["interaction"] = [dict(x) for x in cfg["interaction"]]
    if D is not None:
        c["interaction"][1]["D"] = D
    return C.model_from_config(c)


# Star defect of the Neel antiferromagnet (reduced basis (a, b^dag)): changed exchange on the three bonds of a site
# plus 2.7 on the centre, profile [[1, 1], [1, 1]] per bond (tests/test_impurity.py); centres on A and on B (PT pairs).
U_STAR = np.array([[3.7, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], float)


def stars(model, density, V0, V1):
    return [IM.cluster_impurity(model, U_STAR, [(0, 0), (0, 0), (0, 1), (-1, 1)], density, V0, V1, "star A",
                                orbitals=[0, 1, 1, 1]),
            IM.cluster_impurity(model, U_STAR, [(0, 0), (0, 0), (0, -1), (1, -1)], density, V0, V1, "star B",
                                orbitals=[1, 0, 0, 0])]


# ------------------------------------------------------------------ 1. literature
Delta, E0, WS, SD = 0.3, 0.7, 0.04, 0.03


class Window:
    name = "fermi"

    @staticmethod
    def occ_dT(L, T):
        return np.exp(-0.5 * ((L - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS), np.zeros_like(L)


H, dH = IM.dirac_hamiltonian(1.0, Delta)
span = 4 * WS + 6 * SD
kd, wd = EX.polar_grid(np.sqrt((E0 - span) ** 2 - Delta ** 2), np.sqrt((E0 + span) ** 2 - Delta ** 2), pick(40, 12), pick(24, 8))
nV2, V1d = 0.05, 0.2
exd = EX.ExtrinsicNonlinear(EX.Bands.continuum(H, dH, kd, wd, stats=Window()),
                            [IM.ImpurityChannel(np.eye(2), 1.0, np.sqrt(nV2), V1d)], SD, third=True, **LEGACY)
lp = {}
for s in (1.0, -1.0):
    exd.set_third_scale(s)
    lp[s] = exd.linear_parts(1.0, "number")
Es = np.linspace(E0 - 6 * WS, E0 + 6 * WS, pick(2001, 201))
wt = np.exp(-0.5 * ((Es - E0) / WS) ** 2) / (np.sqrt(2 * np.pi) * WS) * (Es[1] - Es[0])
cf = {k_: float(np.sum(wt * v_)) for k_, v_ in IM.dirac_closed_forms(Es, Delta, 1.0, nV2, V1d ** 3).items()}
sk3 = 0.5 * (hall(lp[1.0]["drude"]) - hall(lp[-1.0]["drude"]))
r.close("Dirac: V1^3 skew Hall (omega^(3a) in the kinetic equation) / Sinitsyn Eq. (72)", sk3 / cf["sk3"], 1.0,
        rtol=2e-2, source="PRB 75, 045315")
lad = 0.5 * (hall(lp[1.0]["skew"]) + hall(lp[-1.0]["skew"]))
r.close("Dirac: Born ladder skew / Sinitsyn Gaussian skew Eq. (68)", lad / cf["sk4"], 1 / 3, rtol=2e-2,
        source="ladder part (c) of omega^(4a)")
# Ado et al. (2015), Eq. (17): X diagram, e^2/h -> 1/(2 pi); Psi = 0 for massive Dirac
Ek, k2 = np.abs(Es), Es ** 2 - Delta ** 2
X_ado = float(np.sum(wt * 4 * Ek * Delta * k2 / (Ek ** 2 + 3 * Delta ** 2) ** 2 / (2 * np.pi)))
fac = (cf["sk4"] + X_ado) / lad
print(f"\nDirac (E0 = {E0}, Delta = {Delta}): Born ladder skew {lad: .4e}, Sinitsyn sk4 {cf['sk4']: .4e}, "
      f"Ado X {X_ado: .4e}\n  Gaussian skew with crossed diagrams / Born ladder skew = {fac:.2f}"
      f"  (2 - 8 E^2 / k^2 at the shell: {2 - 8 * E0 ** 2 / (E0 ** 2 - Delta ** 2):.2f} beyond the ladder)")
CROSS = abs(fac - 1.0)                # factor applied to the skew-type tau^0 part (estimate, module text)


def fm():
    c = {"model": {"name": "honeycomb FM", "S": 1.0},
         "lattice": {"a1": [1.7320508075688772, 0.0], "a2": [-0.8660254037844386, 1.5],
                     "sites": [[0.0, 0.0], [0.0, -1.0]], "names": ["A", "B"], "spins": [1, 1]},
         "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}, {"type": "dmi", "D": 0.2, "shell": 2}],
         "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}
    return C.model_from_config(c)


mf = fm()
Uf = np.array([[4.0, -1, -1, -1], [-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]])
chf = [IM.cluster_impurity(mf, Uf, [(0, 0), (0, 0), (1, 1), (0, 1)], 0.02, 0.5, 0.5, "star", orbitals=[0, 1, 1, 1])]
N_F = pick(12, 6)                     # one grid for the kinetic and the semiclassical side
exf = EX.ExtrinsicNonlinear(EX.Bands.from_grid(QKTGrid(mf, N=N_F, shift=0.5)), chf, SIG, n_cauchy=10, third=True, **LEGACY)
scf = IM.ImpurityTransport(LT.grid_states(mf, N_F, (0.0, np.inf), SIG, shift=0.5, cutoff=8.0), chf).tensors(T0, "heat")
EPS = 0.01                            # the part linear in V1^3 (the V1^9 remainder is 1e-4 smaller)
rf = {}
for s in (EPS, -EPS):
    exf.set_third_scale(s)
    rf[s] = exf.run([T0], ("heat",), ("boltzmann",))["boltzmann"][T0]["heat"]["first"][-1]
r.close("FM star defect: linear thermal Hall, V1^3 skew: kinetic / semiclassical", -hall(rf[EPS] - rf[-EPS])
        / (2 * EPS) / scf["hall"]["skew3"], 1.0, rtol=1e-4, source="engines.impurity (Sinitsyn 2007)")
print(f"  ({time.time() - t0:.0f} s)")


# ------------------------------------------------------------------ 2. Neel antiferromagnet: tau^0 (and tau^1) heat
def scan(kind, D, temps, principal=False):
    """{T: dict} with the C3 invariants of the heat coefficients: rta0 (intrinsic), full0, nofeed0 (Gaussian part),
    and for stars full0_v3 (with V1^3 = V^3) and k1_v3 (tau^1, odd in V1^3)."""
    m_ = afm(D)
    b_ = EX.Bands.from_grid(QKTGrid(m_, N=N))
    chs = IM.site_impurities(m_, NI, V, V) if kind == "site" else stars(m_, NI, V, V)
    ex_ = EX.ExtrinsicNonlinear(b_, chs, SIG, n_cauchy=8, principal=principal, third=(kind == "star"), **LEGACY)
    if kind == "site" and D == 0.3 and not principal:
        third = EX.BornCollisions(b_, chs, SIG, third=True)
        r.close("site impurities: max |omega^(3a)| / max Born rate (rank-1 profile: no skew)",
                big(third.skew_rates3()) / float(np.max(ex_.rates)), 0.0, atol=1e-12)
    ex_.set_third_scale(0.0)
    res = ex_.coefficients(temps, ("heat",), ("rta", "full", "nofeed"))
    rows = {T_: dict(rta0=invariant(res["rta"][T_]["heat"][0]), full0=invariant(res["full"][T_]["heat"][0]),
                     nofeed0=invariant(res["nofeed"][T_]["heat"][0]), full1=invariant(res["full"][T_]["heat"][1]))
            for T_ in temps}
    if kind == "star":
        rv = {}
        for s in (1.0, -1.0):
            ex_.set_third_scale(s)
            rv[s] = ex_.coefficients(temps, ("heat",), ("full",))["full"]
        for T_ in temps:
            rows[T_]["full0_v3"] = invariant(rv[1.0][T_]["heat"][0])
            rows[T_]["k1_v3"] = invariant(0.5 * (rv[1.0][T_]["heat"][1] - rv[-1.0][T_]["heat"][1]))
    return rows


res = {}
for kind in ("site", "star"):
    res[kind] = scan(kind, 0.3, TEMPS)
    res[kind + "D"] = {D: (res[kind][T0] if D == 0.3 else scan(kind, D, [T0])[T0]) for D in D2S}
    print(f"  {kind} ({time.time() - t0:.0f} s)")
res["siteP"] = scan("site", 0.3, TEMPS, principal=True)

print(f"\nkappa^(0)_xxx per cell (C3 invariant), N = {N}, sigma = {SIG}, n_i = {NI} per cell and kind, V = {V} J")
hdr = (f"  {'T':>5s} {'D2':>5s} | {'intrinsic':>10s} | {'site: ext':>10s} {'ext(ReS)':>10s} {'skew-type':>10s} | "
       f"{'star: int':>10s} {'ext':>10s} {'skew-type':>10s} {'ext+V^3':>10s} | {'kappa1 V^3':>10s}")
print(hdr)


def line(T_, D, a, p, s):
    pe = (p["full0"] - p["rta0"]) if p is not None else np.nan
    print(f"  {T_:5.2f} {D:5.2f} | {a['rta0']:10.3e} | {a['full0'] - a['rta0']:10.3e} {pe:10.3e} "
          f"{a['full0'] - a['nofeed0']:10.3e} | {s['rta0']:10.3e} {s['full0'] - s['rta0']:10.3e} "
          f"{s['full0'] - s['nofeed0']:10.3e} {s['full0_v3'] - s['rta0']:10.3e} | {s['k1_v3']:10.3e}")


for T_ in TEMPS:
    line(T_, 0.3, res["site"][T_], res["siteP"][T_], res["star"][T_])
for D in D2S:
    line(T0, D, res["siteD"][D], res["siteP"][T0] if D == 0.3 else None, res["starD"][D])
print(f"  crossed-diagram estimate: |delta kappa^(0)| ~ {CROSS:.1f} x |skew-type| (massive-Dirac ratio, Ado 2015)")
print(f"  kappa1 V^3: tau^1 heat coefficient at n_i = {NI}, V1 = V0 = {V} J (scales as V1^3 / (n_i V0^4))")
print("  ext(ReS): with the principal part of the collision integral.  Re Sigma ~ n_i shifts the band energies; times"
      "\n  the 1/n_i (and, squared, the 1/n_i^2) parts of the density matrix it lands in tau^0: the disorder"
      "\n  renormalization of the bands, absorbed into the measured dispersion (Ado et al. 2015, Eqs. (5)-(8)); its"
      "\n  square is of the order of the two-loop self energy, beyond the Born theory")

ext_site = np.array([res["site"][T_]["full0"] - res["site"][T_]["rta0"] for T_ in TEMPS])
ext_star = np.array([res["star"][T_]["full0"] - res["star"][T_]["rta0"] for T_ in TEMPS])
intr = np.array([res["site"][T_]["rta0"] for T_ in TEMPS])
r.true("Gaussian star defects: no tau^1 heat current (PT)", max(abs(res["star"][T_]["full1"]) for T_ in TEMPS)
       < 1e-8 * np.max(np.abs(intr)), "", source="odd number of PT-odd factors")
k1 = np.array([res["star"][T_]["k1_v3"] for T_ in TEMPS])
r.true("V1^3 skew x coordinate shift: a tau^1 (1/n_i) heat current is allowed (PT-even) and appears",
       np.max(np.abs(k1)) > 1e-2 * np.max(np.abs(intr)), f"max |kappa1| = {np.max(np.abs(k1)):.2e}",
       source="this section")
r.true("extrinsic tau^0 heat comparable to intrinsic for both impurity types (|ext/int| > 0.3 at some T)",
       max(np.max(np.abs(ext_site / intr)), np.max(np.abs(ext_star / intr))) > 0.3,
       f"site {np.max(np.abs(ext_site / intr)):.2f}, star {np.max(np.abs(ext_star / intr)):.2f}")
print(f"\n({time.time() - t0:.0f} s)")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.4))
ax = axs[0]
ax.plot(TEMPS, intr, "o-", color=MUTED, label="intrinsic (relaxation time)")
ax.plot(TEMPS, ext_site, "s-", color=COLOR["heat"], label="extrinsic, site impurities")
ax.plot(TEMPS, [res["siteP"][T_]["full0"] - res["siteP"][T_]["rta0"] for T_ in TEMPS], "s:", color=COLOR["heat"],
        alpha=0.6, label=r"site, with Re$\Sigma$")
ax.plot(TEMPS, ext_star, "^--", color=COLOR["heat"], mfc="white", label="extrinsic, star defects")
ax.plot(TEMPS, [res["star"][T_]["full0_v3"] - res["star"][T_]["rta0"] for T_ in TEMPS], "^:", color=COLOR["heat"],
        alpha=0.6, label=r"star, with $V^3$ skew")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel(r"$k_BT$ (J)")
ax.set_ylabel(r"$\kappa^{(0)}_{xxx}$ per cell")
ax.set_title(r"(a) $\tau^0$ heat, $D_2 = 0.3$ J", fontsize=9)
ax.legend(fontsize=6.5)
ax = axs[1]
ax.plot(D2S, [res["siteD"][D]["rta0"] for D in D2S], "o-", color=MUTED, label="intrinsic")
ax.plot(D2S, [res["siteD"][D]["full0"] - res["siteD"][D]["rta0"] for D in D2S], "s-", color=COLOR["heat"],
        label="extrinsic, site")
ax.plot(D2S, [res["starD"][D]["full0"] - res["starD"][D]["rta0"] for D in D2S], "^--", color=COLOR["heat"],
        label="extrinsic, star")
ax.axhline(0, color=INK, lw=0.6)
ax.set_xlabel(r"$D_2$ (J)")
ax.set_title(rf"(b) versus $D_2$, $k_BT$ = {T0:g} J", fontsize=9)
ax.legend(fontsize=7)
ax = axs[2]
nis = np.geomspace(1e-3, 0.1, pick(50, 5))
for T_, ls in ((0.4, "--"), (0.7, "-"), (1.0, ":")):
    ax.loglog(nis, np.abs(res["star"][T_]["k1_v3"]) * NI / nis / abs(res["star"][T_]["rta0"]), ls,
              color=COLOR["heat"], label=rf"$k_BT$ = {T_:g} J")
ax.axhline(1, color=MUTED, lw=0.8)
ax.set_xlabel(r"impurities per cell $n_i$ (each kind)")
ax.set_ylabel(r"$|\kappa^{(1)}_{V^3}| \,/\, |\kappa^{(0)}_{\rm int}|$")
ax.set_title(rf"(c) $\tau^1$ heat from $V^3$ skew, star defects, $V$ = {V:g} J", fontsize=9)
ax.legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_47_extrinsic_q0_beyond_born", out)
print(f"\n({time.time() - t0:.0f} s)")
r.finish()
