"""Tutorial 47, channels part: the package's microscopic scattering mechanisms as channels of engines.lifetimes
(qinetic.engines.channels), and the magnon lifetime tau_mag(k) = impurities + Gilbert + magnon-phonon (+ four-magnon)
passed to the responses.  Checks:
  * magnon-phonon (exchange striction, engines.interspecies) on the Neel honeycomb antiferromagnet of input.toml:
    the channel rates of alpha and beta magnons are the native Bogoliubov golden-rule rates (carrier_rate_at, pair
    processes included); the operator is symmetric in the thermal measure and positive semidefinite (detailed
    balance, H theorem: Ziman, Electrons and Phonons (1960), Ch. 7); PT symmetry: equal alpha and beta rates;
  * electron-magnon (s-d exchange, Kasuya 1956) on a square ferromagnet: electron and magnon sides against the native
    rates;
  * four-magnon scattering of a square ferromagnet (Born, Dyson vertex; magnon_interactions.FerromagnetQuartic):
    the channel rates are the native rates; the grid operator conserves magnon number and crystal momentum, its
    diagonal converges to the native rate (adaptive widths, O(1/N)); Matthiessen's rule fails as in the Callaway
    model (J. Callaway, Phys. Rev. 113, 1046 (1959)): with impurities + Gilbert damping the full solution decreases
    only to the drift limit, microscopic and Callaway operators alike, while the Matthiessen value goes to zero;
  * tau_mag(k) from all channels into responses.linear: the engine equals the Boltzmann sum of the Lifetimes.
Conventions: hbar = k_B = 1, kappa per unit area.  Writes docs/images/tutorial_47_channels.png."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, size, style  # noqa: E402
# (checks.size = checks.pick: this script uses `pick` for a list of states)

from qinetic.engines import channels as CH                     # noqa: E402
from qinetic.engines import impurity as IM                     # noqa: E402
from qinetic.engines import interspecies as IS                 # noqa: E402
from qinetic.engines import lifetimes as LT                    # noqa: E402
from qinetic.engines import magnon_interactions as MI          # noqa: E402
from qinetic.engines import responses as RS                    # noqa: E402
from qinetic.engines.kinetic import QKTGrid                    # noqa: E402
from qinetic.inputs import config as C                         # noqa: E402
from qinetic.models.lattice import Lattice                     # noqa: E402
from qinetic.models.phonons import build_phonons, spring_block  # noqa: E402
from qinetic.models.quadratic import build_quadratic           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_47")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 47 (channels): magnon-phonon, electron-magnon and four-magnon scattering as lifetime channels")


def sym_psd(ch, st, T):
    """max |sC - (sC)^T| / max|sC| and min eig(sC) / max|sC|, s = m (-df0/dE)."""
    S = (st.m * st.weights(T))[:, None] * ch.operator(st)
    sc = np.abs(S).max()
    return np.abs(S - S.T).max() / sc, np.linalg.eigvalsh(0.5 * (S + S.T)).min() / sc


def rta_engine_vs_boltzmann(model, N, shift, life, T, label):
    g = QKTGrid(model, N=N, shift=shift)
    tau = life.on_grid(full=False)
    kx = RS.linear(g, T, "heat", "gradient", tau=tau)["drude_xx_tau"] / model.lattice.cell_area
    r.close(f"{label}: kappa_xx with tau_mag(k), responses.linear vs Lifetimes (Matthiessen)", kx,
            life.conductivity(T, "heat", full=False)[0, 0], rtol=1e-6, source="same Boltzmann sum")
    return kx


# ====================================================================== 1. Neel honeycomb AFM: magnon-phonon
p = cfg["lifetimes"]
afm = C.model_from_config(cfg)
lat = afm.lattice
T_A, N_A, SIG_MP = 0.7, size(30, 12), 0.1
blocks = [(i, j, n1, n2, spring_block(d, kL=1.5, kT=0.3)) for i, j, n1, n2, d, rr in lat.all_bonds(2)
          if abs(rr - 1.0) < 1e-9]
ph_hc = build_phonons(lat, [1.0, 1.0], blocks, directions="xy")
hc_bonds = [(0, 1, a, b) for a, b in ((0, 0), (0, 1), (-1, 1))]
st_A = LT.grid_states(afm, N_A, (0.0, np.inf), p["sigma"], shift=0.5)
mp = CH.magnon_phonon_channel(afm, ph_hc, 0.3, 1.0, hc_bonds, st_A, T_A, SIG_MP, shift=0.5)
rA = mp.rates(st_A)
beta = np.linalg.norm(st_A.u, axis=1) == 0
pick = list(np.flatnonzero(~beta)[::97][:4]) + list(np.flatnonzero(beta)[::97][:4])
dev = max(abs(rA[i] / IS.carrier_rate_at(afm, st_A.k[i], int(beta[i]), mp.coll.B, mp.coll.vertex, T_A,
                                         sigma=SIG_MP)["total"] - 1) for i in pick)
r.close(f"AFM magnon-phonon: channel vs native rate (alpha and beta, {len(pick)} states), max rel. dev.", dev, 0.0,
        atol=1e-9, source="interspecies.carrier_rate_at")
print(f"AFM magnon-phonon: {mp.coll.n_processes} scatterings, {mp.coll.n_pairs} pair processes")
asym, mineig = sym_psd(mp, st_A, T_A)
r.close("AFM magnon-phonon: |sC - (sC)^T| / max|sC| (detailed balance)", asym, 0.0, atol=1e-12, source="symmetry")
r.true("AFM magnon-phonon: sC positive semidefinite", mineig > -1e-10, f"{mineig:.1e}", source="H theorem")
ra, rb = np.sort(rA[~beta]), np.sort(rA[beta])
r.close("AFM magnon-phonon: PT symmetry, sorted alpha vs beta rates, max rel. dev.",
        float(np.max(np.abs(ra / rb - 1))), 0.0, atol=1e-8, source="E_alpha(k) = E_beta(k)")
imps_A = IM.site_impurities(afm, p["impurity_density"], p["V0"])
chans_A = CH.all_channels(afm, st_A, T_A, impurities=imps_A, alpha=p["alpha"])
chans_A["magnon-phonon"] = mp                    # = all_channels(..., phonons=dict(model=ph_hc, dJ=0.3, ...))
life_A = LT.Lifetimes(st_A, chans_A, T=T_A)
rates_A = life_A.rates()
rta_engine_vs_boltzmann(afm, N_A, 0.5, life_A, T_A, "AFM")
kA_full = life_A.conductivity(T_A, "heat")[0, 0]
kA_rta = life_A.conductivity(T_A, "heat", full=False)[0, 0]
print(f"AFM T = {T_A}: kappa_xx full {kA_full:.5g}, Matthiessen {kA_rta:.5g} (ratio {kA_full / kA_rta:.3f})")

# ====================================================================== 2. s-d electron-magnon (square ferromagnet)
sq = Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((1, 2)))
sq2 = Lattice(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.zeros((2, 2)))
fm_sd = build_quadratic(sq, onsite=[(0, 0.82)], hoppings=[(0, 0, 1, 0, -0.2), (0, 0, 0, 1, -0.2)],
                        charges={"spin": [-1]}, statistics="bose")
el = build_quadratic(sq2, onsite=[(0, -0.025), (1, 0.025)],
                     hoppings=[(o, o, a, b, -1.0) for o in (0, 1) for a, b in ((1, 0), (0, 1))],
                     charges={"charge": [-1, -1], "sz": [0.5, -0.5]}, statistics="fermi", mu=-3.0)
SZ = np.diag([0.5, -0.5])
T_E, SIG_E = 0.1, 0.05
st_e = LT.grid_states(el, size(24, 10), (-0.6, 0.6), 0.05, shift=0.5)
em_e = CH.electron_magnon_channel(el, fm_sd, 0.05, 1.0, st_e, T_E, SIG_E, side="electron", resolve=SZ)
re_ = em_e.rates(st_e)
GA, _ = em_e.coll.rates(T_E)
r.close("s-d, electron side: channel vs native grid rate (Interspecies.rates), max |diff|",
        float(np.max(np.abs(re_ - GA.ravel()[st_e.grid[2] * 2 + st_e.band]))), 0.0, atol=0.0,
        source="Interspecies.rates")
# absorption part against the independent single-mode route (carrier_rate_at puts the emitting carrier on shell,
# f(E_k - w), where the grid uses its grid energy: the emission parts agree up to the delta width only)
fi, ff, Nb = em_e.coll._factors(T_E)
absorb = np.bincount(em_e.coll.ia, em_e.coll.W * (Nb + ff), em_e.coll.nA)
idx = em_e.modes(st_e)
dev = max(abs(absorb[idx[i]] - IS.carrier_rate_at(el, st_e.k[i], int(st_e.band[i]), em_e.coll.B, em_e.coll.vertex,
                                                  T_E, sigma=SIG_E, resolve=SZ)["absorption"]) / re_.max()
          for i in range(0, st_e.P, max(1, st_e.P // 6)))
r.close("s-d, electron side: absorption part vs carrier_rate_at, max dev. / max rate", dev, 0.0, atol=1e-10,
        source="interspecies.carrier_rate_at")
st_m = LT.grid_states(fm_sd, size(24, 10), (0.0, np.inf), 0.05, shift=0.0)
em_m = CH.electron_magnon_channel(el, fm_sd, 0.05, 1.0, st_m, T_E, SIG_E, side="magnon", resolve=SZ)
_, GB = em_m.coll.rates(T_E)
r.close("s-d, magnon side: channel vs native boson rate, max |diff|", float(np.max(np.abs(em_m.rates(st_m)
        - GB[st_m.grid[2], 0]))), 0.0, atol=0.0, source="Interspecies.rates")
for lab, ch, st in (("electron", em_e, st_e), ("magnon", em_m, st_m)):
    asym, mineig = sym_psd(ch, st, T_E)
    r.true(f"s-d, {lab} side: sC symmetric and positive semidefinite", asym < 1e-12 and mineig > -1e-10,
           f"{asym:.1e}, {mineig:.1e}", source="detailed balance")

# ====================================================================== 3. four-magnon scattering (square FM)
fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
fmm = CH.ferromagnet_model(fm)
T_F, WIN = 0.3, (0.0, 2.2)
A_FAC, SIG_FLOOR = 1.0, 0.02             # adaptive width per process (factor, floor)
# patches of the native rate (CH.default_patches; its default sizes n_q = 32, n_kp = 96 in full mode)
PATCH = lambda k, T: CH.default_patches(fm, k, T, n_q=size(32, 10), n_kp=size(96, 24))
grids, fixed = {}, {}
NG1, NG2, NG3 = size((32, 48, 64), (12, 16, 20))       # four-magnon grids (the delta widths below)
for Ng, sg in ((NG1, 0.25), (NG2, 0.17), (NG3, 0.13)):
    st = LT.grid_states(fmm, Ng, WIN, sg, shift=0.5, pad=0.0)
    grids[Ng] = (st, CH.FourMagnonChannel(fm, T_F, sigma=SIG_FLOOR, adaptive=A_FAC, patches=PATCH))
    fixed[Ng] = CH.FourMagnonChannel(fm, T_F, patches=PATCH)        # fixed width sg (the states' sigma)
st_F, fourm = grids[NG3]
nat = fourm.rates(st_F)
pick = np.arange(0, st_F.P, max(1, st_F.P // 5))
reps, inv = fourm.representatives(st_F)
print(f"four-magnon: {st_F.P} states, {len(reps)} symmetry-inequivalent momenta (C4v)")
native = lambda k: fm.relaxation_rate(k, T_F, *PATCH(k, T_F))
dev = max(abs(nat[i] / native(reps[inv[i]]) - 1) for i in pick)
r.close("four-magnon: channel vs native rate (FerromagnetQuartic.relaxation_rate), max rel. dev.", dev, 0.0,
        atol=1e-12, source="Born, Dyson vertex")
kf = st_F.momentum()
dev = max(abs(nat[i] / native(kf[i]) - 1) for i in pick)
r.close("four-magnon: C4v-equivalent momenta, max rel. dev. of the native rate", dev, 0.0, atol=1e-2,
        source="symmetry; patch quadrature")
Cp = fourm.process_matrix(st_F)
sc = np.abs(Cp).max()
kk = st_F.momentum()
for lab, x in (("magnon number", np.ones(st_F.P)), ("momentum k_x", kk[:, 0]), ("momentum k_y", kk[:, 1])):
    r.close(f"four-magnon grid operator conserves the {lab}: max |C x| / (max|C| max|x|)",
            float(np.abs(Cp @ x).max() / (sc * np.abs(x).max())), 0.0, atol=1e-12, source="normal processes")
asym, mineig = sym_psd(fourm, st_F, T_F)
r.true("four-magnon: sC symmetric and positive semidefinite", asym < 1e-12 and mineig > -1e-10,
       f"{asym:.1e}, {mineig:.1e}", source="detailed balance")
conv, conv_fixed = {}, {}
wF = st_F.weights(T_F) * st_F.m
ref_avg = float(np.sum(wF * nat) / np.sum(wF))                                 # thermal average of the native rate
for Ng, (st, ch) in grids.items():
    w = st.weights(T_F) * st.m
    conv[Ng] = float(np.sum(w * ch.grid_rates(st)) / np.sum(w)) / ref_avg
    conv_fixed[Ng] = float(np.sum(w * fixed[Ng].grid_rates(st)) / np.sum(w)) / ref_avg
    print(f"four-magnon N = {Ng}: P = {st.P}, <grid rate> / <native rate> = {conv[Ng]:.4f} (adaptive width), "
          f"{conv_fixed[Ng]:.4f} (fixed width {st.sigma})")
r.true("four-magnon: the grid rate converges towards the native rate with N",
       abs(conv[NG3] - 1) < abs(conv[NG2] - 1) < abs(conv[NG1] - 1),
       f"{conv[NG1]:.3f} -> {conv[NG2]:.3f} -> {conv[NG3]:.3f}")
# The Gaussian delta with a width proportional to the grid step converges as O(1/N) (the broadened shell loses the
# weight below the two-magnon threshold 2h, near which the thermal magnons sit): linear extrapolation in 1/N.
extrap = (NG3 * conv[NG3] - NG2 * conv[NG2]) / (NG3 - NG2)
# the native rate's own quadrature (patches): finer patches on three states
fine = lambda k: fm.relaxation_rate(k, T_F, *CH.default_patches(fm, k, T_F, n_q=size(48, 12), n_kp=size(160, 32)))
qdev = [nat[i] / fine(reps[inv[i]]) - 1 for i in pick[1:4]]
print(f"four-magnon: grid / native extrapolated to N -> inf: {extrap:.4f}; native default / fine patches - 1: "
      + ", ".join(f"{x:.1e}" for x in qdev))
r.close("four-magnon: thermal average of grid / native rate, extrapolated N -> inf (48, 64)", extrap, 1.0,
        rtol=0.03, source="O(1/N) broadening; native patch quadrature")

# Matthiessen versus full: four-magnon (momentum conserving) with impurities + Gilbert damping (momentum relaxing)
gil = LT.GilbertDamping(1e-3)
imp_F = IM.site_impurities(fmm, 0.01, 0.5)[0]
res_ch = {"impurities": imp_F, "gilbert": gil}
scales = np.r_[0.0, np.geomspace(1e-2, 1e4, size(13, 4))]
kap = {"full": [], "callaway": [], "matthiessen": []}
for s in scales:
    chs = dict(res_ch)
    if s > 0:
        chs["four-magnon"] = CH.FourMagnonChannel(fm, T_F, sigma=SIG_FLOOR, adaptive=A_FAC, scale=s, patches=PATCH)
        chs["four-magnon"]._cache = fourm._cache                       # same states: reuse rates and processes
    life = LT.Lifetimes(st_F, chs, T=T_F)
    kap["full"].append(life.conductivity(T_F, "heat")[0, 0])
    kap["matthiessen"].append(life.conductivity(T_F, "heat", full=False)[0, 0])
    if s > 0:
        cal = CH.FourMagnonChannel(fm, T_F, operator="callaway", sigma=SIG_FLOOR, adaptive=A_FAC, scale=s,
                                     patches=PATCH)
        cal._cache = fourm._cache
        kap["callaway"].append(LT.Lifetimes(st_F, dict(res_ch, **{"4m": cal}), T=T_F)
                               .conductivity(T_F, "heat")[0, 0])
    else:
        kap["callaway"].append(kap["full"][-1])
kap = {k: np.array(v) for k, v in kap.items()}
R_op = LT.Lifetimes(st_F, res_ch, T=T_F).operator()
drift = CH.drift_conductivity(st_F, R_op, T_F)[0, 0]
i1 = int(np.argmin(np.abs(scales - 1.0)))
print(f"four-magnon at the physical strength: full / Matthiessen = {kap['full'][i1] / kap['matthiessen'][i1]:.3f}; "
      f"no four-magnon: {kap['full'][0]:.4g}; drift limit {drift:.4g}")
r.close("four-magnon, scale 1e4: full kappa_xx / drift limit", kap["full"][-1] / drift, 1.0, rtol=1e-2,
        source="Callaway drift limit, psi = lambda . k")
r.close("four-magnon, scale 1e4: Callaway-projection kappa_xx / drift limit", kap["callaway"][-1] / drift, 1.0,
        rtol=1e-2, source="Callaway 1959")
r.true("four-magnon, scale 1e4: full >> Matthiessen", kap["full"][-1] > 100 * kap["matthiessen"][-1],
       f"{kap['full'][-1] / kap['matthiessen'][-1]:.3g}", source="momentum conservation")
# adding a positive semidefinite operator can only lower L = B.C^-1.B: the full kappa_xx decreases monotonically
# from the momentum-relaxing value to the drift limit, never to zero (Matthiessen: to zero)
r.true("four-magnon lowers the full kappa_xx monotonically to the drift limit, not below",
       np.all(np.diff(kap["full"]) < 1e-9 * kap["full"][0]) and kap["full"][0] > drift
       and kap["full"][-1] > (1 - 1e-2) * drift,
       f"{kap['full'][0] / drift:.3f} -> {kap['full'][-1] / drift:.4f} of the drift limit")
life_g = LT.Lifetimes(st_F, {"gilbert": gil}, T=T_F)
r.close("Gilbert alone: full = Matthiessen (diagonal operator)", life_g.conductivity(T_F, "heat")[0, 0],
        life_g.conductivity(T_F, "heat", full=False)[0, 0], rtol=1e-9, source="C = diag(1/tau)")

# ====================================================================== 4. tau_mag(k) = all channels (FM) -> responses
ph_sq = build_phonons(sq, [1.0], [(0, 0, a, b, spring_block([a, b], kL=1.0, kT=0.3))
                                  for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))], directions="xy")
chans_F = CH.all_channels(fmm, st_F, T_F, impurities=dict(density=0.01, V0=0.5), alpha=1e-3,
                          phonons=dict(model=ph_sq, dJ=0.3, S=1.0, bonds=[(0, 0, 1, 0), (0, 0, 0, 1)], sigma=0.1,
                                       shift=0.5))
chans_F["four-magnon"] = fourm
life_F = LT.Lifetimes(st_F, chans_F, T=T_F)
rates_F = life_F.rates()
rta_engine_vs_boltzmann(fmm, NG3, 0.5, life_F, T_F, "FM")
kF_full = life_F.conductivity(T_F, "heat")[0, 0]
kF_rta = life_F.conductivity(T_F, "heat", full=False)[0, 0]
print(f"FM T = {T_F}: kappa_xx full {kF_full:.5g}, Matthiessen {kF_rta:.5g} (ratio {kF_full / kF_rta:.3f})")
r.true("FM, all channels: full kappa_xx > Matthiessen (four-magnon conserves momentum)", kF_full > kF_rta,
       f"{kF_full / kF_rta:.3f}")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9))
CC = {"impurities": MUTED, "gilbert": COLOR["light"], "magnon-phonon": COLOR["heat"], "four-magnon": COLOR["spin"]}


def rate_panel(ax, st, rates, title):
    o = np.argsort(st.E)
    imp = sum(v for k, v in rates.items() if k.startswith("impurit") or k.startswith("site impurities"))
    parts = {"impurities": imp}
    parts.update({k: v for k, v in rates.items() if k in CC and k != "impurities"})
    for k, v in parts.items():
        ax.semilogy(st.E[o], v[o], ".", ms=2, color=CC[k], label=k)
    ax.semilogy(st.E[o], sum(parts.values())[o], ".", ms=1.5, color=INK, label="Matthiessen sum")
    ax.set_xlabel(r"$E_n(\mathbf{k})$"); ax.set_ylabel(r"$1/\tau_n(\mathbf{k})$")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False, markerscale=4)


rate_panel(axs[0], st_A, rates_A, rf"(a) Neel honeycomb AFM, $T = {T_A}$")
rate_panel(axs[1], st_F, rates_F, rf"(b) square FM, $T = {T_F}$")
ax = axs[2]
xs = scales[1:]
ax.loglog(xs, kap["full"][1:], "-", color=COLOR["heat"], lw=1.6, label="full Boltzmann")
ax.loglog(xs, kap["callaway"][1:], "--", color=COLOR["heat"], lw=1.2, label="Callaway projection")
ax.loglog(xs, kap["matthiessen"][1:], ":", color=INK, lw=1.4, label="Matthiessen")
ax.axhline(drift, color=MUTED, lw=0.8, label="drift limit")
ax.axvline(1.0, color=MUTED, lw=0.5, ls=":")
ax.set_xlabel(r"four-magnon strength $|V|^2 / |V_{\rm Dyson}|^2$"); ax.set_ylabel(r"$\kappa_{xx}$")
ax.set_title("(c) four-magnon (momentum conserving) + impurities + Gilbert", fontsize=9)
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_47_channels", out)
print(f"{time.time() - t0:.0f} s")
r.finish()
