"""Tutorial 50: finite-frequency responses with qinetic.engines.ac_response.  Checks (closed forms written here):
  1. Graphene (input.toml, spinless, mu = 0.25 t, T = 0.025 t): interband Re sigma_xx(omega) against the Dirac result
     sigma_0/2 [tanh((w + 2mu)/4T) + tanh((w - 2mu)/4T)], sigma_0 = e^2/8hbar per spin (L. A. Falkovsky and
     A. A. Varlamov, Eur. Phys. J. B 56, 281 (2007); T. Stauber, N. M. R. Peres and A. K. Geim, PRB 78, 085432
     (2008)), averaged over frequency windows at zero broadening; the Drude weight against the Boltzmann value and
     against the Dirac value (2T/2pi) ln(2 cosh(mu/2T)); the tight-binding f-sum rule (Maldague, PRB 16, 2437
     (1977)); Kramers-Kronig between Re and Im.
  2. Haldane model near the massive-Dirac limit (M = 0, t2 = 0.01, both valleys with mass m = 3 sqrt3 t2): the AC Hall
     conductivity sigma_xy(omega)/sigma_xy(0) = artanh(x)/x, x = (omega + i gamma)/2m, the omega dependence of a massive
     Dirac fermion (W.-K. Tse and A. H. MacDonald, PRL 105, 057401 (2010); V. P. Gusynin, S. G. Sharapov and
     J. P. Carbotte, J. Phys.: Condens. Matter 19, 026222 (2007)); omega -> 0 against TKNN (responses.linear);
     Re sigma_xx = (e^2/8hbar)(1 + 4m^2/omega^2) above the gap 2m.
  3. Square-lattice Neel AFM with easy axis (S = 1, J = 1, kappa = 0.05, field B = 0.2 along z): antiferromagnetic
     resonance omega = sqrt(H_A (2 H_E + H_A)) +- B, H_E = zJS, H_A = 2 kappa S (Kittel, Phys. Rev. 82, 565 (1951);
     Keffer and Kittel, Phys. Rev. 85, 329 (1952)), one circular polarization per branch, no absorption for h along
     the easy axis, chi_perp = 1/(2zJ + 2 kappa) from the oscillator strength; the B1g two-magnon (Fleury-Loudon)
     continuum against its closed form (derived below) and its van Hove edge at 2(zJS + 2 kappa S).
  4. Nonlinear Hall effect of tutorial 19 at finite frequency: omega -> 0 equals the exact static solution
     (kinetic.QKTGrid.nonlinear_exact); below the gap J(2w) = tau chi^(1) / (1 - i w tau) and the rectified current
     tau chi^(1) / (1 + w^2 tau^2) (Sodemann and Fu, PRL 115, 216806 (2015)).
Writes docs/images/tutorial_50_finite_frequency.png.

Two-magnon closed form (section 3).  Holstein-Primakoff on the two sublattices (A up, B down): per bond
S_i.S_j = -S^2 + S (a^dag a + b^dag b + a b + a^dag b^dag).  The B1g operator O = sum_<ij> w_ij S_i.S_j with w = +1 on x
bonds and -1 on y bonds has no number term (sum_delta w_delta = 0) and O = 4S sum_k g~_k (a_k b_-k + h.c.),
g~_k = (cos kx - cos ky)/2.  With H = sum_k [A (a^dag a + b^dag b) + 4JS g_k (a_k b_-k + h.c.)], A = 4JS + 2 kappa S,
the Bogoliubov transformation gives the pair amplitude 4S g~_k cosh(2 theta_k) = 4S g~_k A/Omega_k,
Omega_k = sqrt(A^2 - (4JS g_k)^2):  int_0^inf chi''(w) dw/pi = <(4S g~ A/Omega)^2>_BZ per magnetic cell (T = 0), and
the first moment <2 Omega (4S g~ A/Omega)^2>_BZ.
"""
import os
import sys
import time

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, save_figure, style, pick  # noqa: E402

from qinetic.engines import ac_response as AC              # noqa: E402
from qinetic.engines import responses as R                 # noqa: E402
from qinetic.engines.kinetic import QKTGrid                # noqa: E402
from qinetic.engines.lifetimes import drude_tensor         # noqa: E402
from qinetic.inputs import config as C                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_50")
t0 = time.time()
r = Report("Tutorial 50: finite-frequency (AC) responses")


def say(*a):
    print(f"[{time.time() - t0:6.0f} s]", *a, flush=True)


def lncosh(y):
    y = np.abs(y)
    return y + np.log1p(np.exp(-2 * y)) - np.log(2.0)


# ====================================================================== 1. graphene
cfg = inputs(HERE)
mu = cfg["model"]["mu"]
T, gam = 0.025, 0.02                       # temperature; broadening = 1/tau (Drude and interband)
tau = 1 / gam
g = QKTGrid(C.model_from_config(cfg), N=pick(901, 121))       # 901: no Dirac point exactly on the grid
A = g.cell_area
s0 = A / 8                                 # e^2/8hbar per cell (spinless, two valleys)
say("graphene grid ready")
P = AC.poles(g, T, tau)


def sigma_from_re(z, Rf, pts=(), X=400.0):
    """sigma(z) = (2iz/pi) int_0^inf R(x)/(z^2 - x^2) dx: the response with Re sigma(omega + i0) = R(omega), at the
    complex frequency z = omega + i gamma (the broadened result, see ac_response); tail beyond X ~ -R(X)/X."""
    re = quad(lambda x: np.real(Rf(x) / (z * z - x * x)), 0, X, points=pts, limit=800)[0]
    im = quad(lambda x: np.imag(Rf(x) / (z * z - x * x)), 0, X, points=pts, limit=800)[0]
    return 2j * z / np.pi * (re + 1j * im - Rf(X) / X)


# (i) the lattice Kubo formula, written here for the two-band chiral Hamiltonian H = [[-mu, phi], [phi*, -mu]],
#     phi(k) = -t sum_j e^{i k.delta_j} (bond vectors A -> B; A at the origin, B at (0, -1)): |v^x_cv|^2 =
#     (Im(phi* d_x phi)/|phi|)^2, Re sigma_xx(omega) = (pi/omega) int[dk] (f_v - f_c) |v^x_cv|^2 delta(omega - 2|phi|),
#     averaged over windows of width 0.04 t at zero broadening (same k points as the engine).
dl = np.array([[0.0, -1.0], [-np.sqrt(3) / 2, 0.5], [np.sqrt(3) / 2, 0.5]])
ph = np.exp(1j * g.k @ dl.T)                                       # (N, N, 3)
phi, dphix = -np.sum(ph, -1), -np.sum(1j * dl[:, 0] * ph, -1)
ek = np.abs(phi)
vcv2 = (np.imag(np.conj(phi) * dphix) / ek) ** 2
fermi = lambda E: 0.5 * (1 - np.tanh(0.5 * E / T))
wgt = (fermi(-ek - mu) - fermi(ek - mu)) * vcv2 / (2 * ek)
for w in (0.45, 0.5, 0.55, 0.8, 1.0, 1.2):
    lo, hi = w - 0.02, w + 0.02
    m = P.channels["interband"] & (P.L >= lo) & (P.L < hi)
    q = np.pi * P.pref * np.real(np.sum(P.num[0, m])) / (hi - lo)
    sel = (2 * ek >= lo) & (2 * ek < hi)
    ref = np.pi * np.sum(wgt[sel]) * g.meas * A / (hi - lo)
    r.close(f"graphene Re sigma_xx^inter / sigma_0, window at {w:g} t", q / s0, ref / s0, rtol=1e-8,
            source="lattice Kubo, two-band formula (here)")
# (ii) the Dirac limit with Pauli blocking, at the complex frequency (broadening gamma)
RD = lambda x: s0 * 0.5 * (np.tanh((x + 2 * mu) / (4 * T)) + np.tanh((x - 2 * mu) / (4 * T)))
wl = np.array([0.2, 0.35, 0.45, 0.5])
sl = AC.linear_ac(g, wl, T, tau)["interband"][:, 0, 0]
for w, q in zip(wl, sl):
    ref = sigma_from_re(w + 1j * gam, RD, pts=(w, 2 * mu))
    r.close(f"graphene Re sigma_xx^inter / sigma_0, omega = {w:g} t (2mu = {2 * mu:g})", np.real(q) / s0,
            np.real(ref) / s0, atol=0.02, source="Dirac, Falkovsky-Varlamov (lattice: +0.14 (w/t)^2)")
D = AC.optical_weights(g, T)["drude"] * 2 / np.pi          # Drude weight D_ab (int Re sigma_D = pi D/2)
Db = drude_tensor(g, T, 1.0, "charge") * A
r.close("graphene Drude weight D_xx (per cell)", D[0, 0], Db[0, 0], rtol=1e-8, source="Boltzmann sum (-f') v^2")
Dd = A * 2 * T * np.log(2 * np.cosh(mu / (2 * T))) / (2 * np.pi)
r.close("graphene Drude weight / Dirac value (2T/2pi) ln(2cosh(mu/2T))", D[0, 0] / Dd, 1.0, atol=0.02,
        source="Dirac cone (lattice corrections ~ (mu/t)^2)")
wsum = AC.optical_weights(g, T)["total"][0, 0]
fs = AC.fsum_rule(g, T, 0)
r.close("graphene f-sum rule: int_0^inf Re sigma_xx / (pi/2)<d^2H/dk^2>", wsum / fs, 1.0, rtol=2e-3,
        source="Maldague 1977 (Fermi-surface sampling, T = 0.025)")
# curves and Kramers-Kronig
wf = np.concatenate([np.linspace(0.0, 2.0, pick(501, 101)), np.linspace(2.05, 20.0, pick(360, 72))])
sg = AC.linear_ac(g, wf, T, tau)
sxx = sg["sigma"][:, 0, 0]
ev = np.array([0.3, 0.6, 1.0])
im_kk = AC.kramers_kronig(wf, np.real(sxx), ev)
for w, x in zip(ev, im_kk):
    r.close(f"graphene Kramers-Kronig Im sigma_xx(omega = {w:g}) / sigma_0", x / s0,
            float(np.interp(w, wf, np.imag(sxx))) / s0, atol=0.01, source="KK of Re sigma (grid to 20 t)")
del P
say("graphene done")

# ====================================================================== 2. Haldane model near the Dirac limit
hcfg = {"model": {"name": "Haldane", "hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.0},
        "lattice": {"type": "honeycomb"},
        "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]},
                    {"bonds": [[0, 0, 1, 0, 0.0, 0.01], [0, 0, -1, 1, 0.0, 0.01], [0, 0, 0, -1, 0.0, 0.01],
                               [1, 1, 1, 0, 0.0, -0.01], [1, 1, -1, 1, 0.0, -0.01], [1, 1, 0, -1, 0.0, -0.01]]}],
        "charges": {"charge": [1, 1]}}
mD = 3 * np.sqrt(3) * 0.01                                 # Dirac mass of both valleys
Th, gh = 0.005, 0.015
gH = QKTGrid(C.model_from_config(hcfg), N=pick(960, 120))
say("Haldane grid ready")
dc = R.linear(gH, Th, "charge", "electric")["hall"]
r.close("Haldane sigma_xy^DC / (e^2/h) (responses.linear)", dc / A * 2 * np.pi, np.sign(dc), atol=2e-3,
        source="TKNN, |C| = 1")
wH = np.linspace(0.0, 0.3, 121)
oH = AC.linear_ac(gH, wH, Th, tau=1 / gh)
ratio = oH["hall"] / dc
x = (wH + 1j * gh) / (2 * mD)
tm = np.arctanh(x) / x                                     # Tse-MacDonald, at the complex frequency
for w in (0.0, 0.05, 0.1, 0.15, 0.2):
    i = int(np.argmin(np.abs(wH - w)))
    r.close(f"Haldane Re sigma_xy(omega)/sigma_xy(0), omega = {w:g} t (2m = {2 * mD:.3f})", np.real(ratio[i]),
            np.real(tm[i]), atol=5e-3, source="Tse-MacDonald artanh(x)/x")
    if w > 0:
        r.close(f"Haldane Im sigma_xy(omega)/sigma_xy(0), omega = {w:g} t", np.imag(ratio[i]), np.imag(tm[i]),
                atol=5e-3, source="Tse-MacDonald")
RM = lambda x: s0 * np.where(x > 2 * mD, 1 + 4 * mD ** 2 / np.maximum(x, 1e-12) ** 2, 0.0)
for w in (0.1, 0.15, 0.2):
    i = int(np.argmin(np.abs(wH - w)))
    ref = sigma_from_re(wH[i] + 1j * gh, RM, pts=(wH[i], 2 * mD))
    r.close(f"Haldane Re sigma_xx / sigma_0, omega = {w:g} t", np.real(oH["sigma"][i, 0, 0]) / s0, np.real(ref) / s0,
            atol=0.01, source="(1 + 4m^2/w^2) theta(w - 2m), Gusynin-Sharapov-Carbotte")
wsH = AC.optical_weights(gH, Th)["total"][0, 0]
r.close("Haldane f-sum rule (insulator)", wsH / AC.fsum_rule(gH, Th, 0), 1.0, rtol=1e-8, source="Maldague 1977")
del gH
say("Haldane done")

# ====================================================================== 3. antiferromagnetic resonance, two magnons
S, kap, B, J = 1.0, 0.05, 0.2, 1.0


def square_afm(B=0.0, vertex=False):
    ints = ([{"type": "heisenberg", "J": 1.0, "shell": 1, "direction": [1.0, 0.0]},
             {"type": "heisenberg", "J": -1.0, "shell": 1, "direction": [0.0, 1.0]}] if vertex else
            [{"type": "heisenberg", "J": J, "shell": 1}])
    c = {"model": {"name": "square AFM", "S": S, "bdg": True, "quantum_anisotropy": False},
         "lattice": {"type": "square_neel", "spins": [1, -1]}, "interaction": ints}
    if not vertex:
        c["anisotropy"] = {"K": -kap}
        if B:
            c["field"] = {"Bz": B}
    return C.model_from_config(c)


HE, HA = 4 * J * S, 2 * kap * S
w0 = np.sqrt(HA * (2 * HE + HA))
afm = square_afm(B)
Lr, _ = AC.resonance_weights(afm)
Lr = np.sort(Lr)
r.close("AFMR lower branch (B = 0.2)", Lr[0], w0 - B, rtol=1e-10, source="Kittel/Keffer-Kittel sqrt(H_A(2H_E+H_A)) - B")
r.close("AFMR upper branch (B = 0.2)", Lr[1], w0 + B, rtol=1e-10, source="... + B")
pol = {"sigma+": np.array([1, 1j, 0]) / np.sqrt(2), "sigma-": np.array([1, -1j, 0]) / np.sqrt(2)}
for name, h in pol.items():
    L_, wt = AC.resonance_weights(afm, h=h)
    r.true(f"{name} absorbed by one branch only", np.sum(wt > 1e-8 * wt.max()) == 1,
           f"omega = {L_[np.argmax(wt)]:.4f}", source="selection rule")
_, wz = AC.resonance_weights(afm, h=(0, 0, 1))
r.close("h along the easy axis: one-magnon weight", float(np.max(np.abs(wz))), 0.0, atol=1e-12,
        source="S^z conserved")
chi0, _ = AC.magnetic_susceptibility(square_afm(), [0.0], gamma=1e-9)
r.close("chi_perp from the AFMR oscillator strength (per spin)", np.real(chi0[0, 0, 0]), 1 / (2 * 4 * J + 2 * kap),
        rtol=1e-8, source="Kittel: chi_perp = 1/(2zJ + 2 kappa)")
wA = np.linspace(0.3, 1.5, pick(601, 121))
Pp = AC.magnetic_absorption(afm, wA, pol["sigma+"], gamma=0.01)
Pm = AC.magnetic_absorption(afm, wA, pol["sigma-"], gamma=0.01)

gA = QKTGrid(square_afm(), N=pick(160, 40))
kx, ky = gA.k[..., 0], gA.k[..., 1]
gk, gt = 0.5 * (np.cos(kx) + np.cos(ky)), 0.5 * (np.cos(kx) - np.cos(ky))
Aon = 4 * J * S + 2 * kap * S
Om = np.sqrt(Aon ** 2 - (4 * J * S * gk) ** 2)
amp2 = (4 * S * gt * Aon / Om) ** 2
w2 = np.linspace(0.0, 9.5, pick(951, 191))
tm2 = AC.susceptibility(gA, w2, 0.02, square_afm(vertex=True), gamma=0.03)
r.close("two-magnon B1g weight int chi'' dw/pi (per magnetic cell)", tm2["weight"]["pair"], float(np.mean(amp2)),
        rtol=1e-9, source="closed form <(4S g~ A/Omega)^2>")
r.close("two-magnon first moment / weight (units of J)", tm2["moment1"]["pair"] / tm2["weight"]["pair"],
        float(np.mean(2 * Om * amp2) / np.mean(amp2)), rtol=1e-9, source="closed form <2 Omega amp^2>/<amp^2>")
r.close("two-magnon thermal channel at T = 0.02", tm2["weight"]["thermal"], 0.0, atol=1e-8 * tm2["weight"]["pair"],
        source="no thermal magnons")
wpk = w2[np.argmax(np.imag(tm2["pair"]))]
r.close("two-magnon peak (van Hove edge 2A = 2(zJS + 2 kappa S))", wpk, 2 * Aon, atol=0.1,
        source="bare B1g divergence (Chubukov-Frenkel Eq. 40), broadened by gamma = 0.03")
say("AFM done")

# ====================================================================== 4. nonlinear Hall at 2 omega
ncfg = C.load(os.path.join(os.path.dirname(HERE), "19_nonlinear_hall", "input.toml"))
gN = QKTGrid(C.model_from_config(ncfg), N=pick(240, 48))
Tn, tn = 0.05, 100.0                                        # semiclassical regime: 1/tau, omega << interband energies
chi1 = R.second_order(gN, Tn, "charge", "electric")[1]
ref1 = tn * chi1[1, 0, 0]                                   # j_y for E along x: tau chi^(1)_{y;xx}
st = AC.second_order_ac(gN, 0.0, Tn, tn, (1.0, 0.0))
ex = gN.cell_area * gN.nonlinear_exact(Tn, 1, 0, tn, kind="charge", form="electric")
r.close("chi^{2w}_{y;xx}(omega -> 0) vs exact static solution", np.real(st["J2w"][1]), ex, rtol=1e-10,
        source="QKTGrid.nonlinear_exact")
r.close("static: exact / tau chi^(1)_{y;xx} (tau expansion)", ex / ref1, 1.0, rtol=2e-3,
        source="tutorial 19 (BCD); next order ~ 1/(tau x interband energy)")
wt_ = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]) / tn
nl = [AC.second_order_ac(gN, w, Tn, tn, (1.0, 0.0)) for w in wt_]
J2 = np.array([v["J2w"][1] for v in nl]) / ref1
J0 = np.array([v["J0"][1] for v in nl]) / (2 * ref1)
for w, a, b in zip(wt_[[1, 3, 5]], J2[[1, 3, 5]], J0[[1, 3, 5]]):
    sf = 1 / (1 - 1j * w * tn)
    r.close(f"|chi^2w| / tau chi^(1), omega tau = {w * tn:.2g}", abs(a), abs(sf), rtol=1e-2,
            source="Sodemann-Fu 1/(1 - i w tau)")
    r.close(f"phase of chi^2w (rad), omega tau = {w * tn:.2g}", np.angle(a), np.angle(sf), atol=1e-2,
            source="arctan(w tau)")
    r.close(f"rectified chi^0 / tau chi^(1), omega tau = {w * tn:.2g}", b, np.real(sf), rtol=1e-2,
            source="1/(1 + w^2 tau^2)")
say("nonlinear Hall done")

# ====================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(2, 2, figsize=(10, 7.4))
a = ax[0, 0]
a.plot(wf, np.real(sxx) / s0, color=COLOR["light"], lw=1.6, label="Re σ_xx (Drude + interband)")
a.plot(wf, np.real(sg["interband"][:, 0, 0]) / s0, color=COLOR["light"], lw=1.0, ls="--", label="interband")
a.plot(wf, np.imag(sxx) / s0, color=INK, lw=1.0, label="Im σ_xx")
xs = np.linspace(0.01, 2.0, 400)
a.plot(xs, 0.5 * (np.tanh((xs + 2 * mu) / (4 * T)) + np.tanh((xs - 2 * mu) / (4 * T))), color=MUTED, lw=1.0,
       ls=":", label="Dirac (Falkovsky-Varlamov)")
a.axvline(2 * mu, color=MUTED, lw=0.6)
a.set_xlim(0, 1.5); a.set_ylim(-1.0, 3.0)
a.set_xlabel("ħω / t"); a.set_ylabel("σ / σ₀"); a.set_title("(a) graphene, μ = 0.25 t: Pauli blocking at 2μ")
a.legend(fontsize=7, frameon=False)
a = ax[0, 1]
a.plot(wH / mD, np.real(ratio), color=COLOR["light"], lw=1.6, label="Re σ_xy(ω)/σ_xy(0)")
a.plot(wH / mD, np.imag(ratio), color=COLOR["spin"], lw=1.6, label="Im σ_xy(ω)/σ_xy(0)")
a.plot(wH / mD, np.real(tm), color=MUTED, lw=1.0, ls=":", label="Tse-MacDonald")
a.plot(wH / mD, np.imag(tm), color=MUTED, lw=1.0, ls=":")
a.axvline(2.0, color=MUTED, lw=0.6)
a.set_xlabel("ħω / m"); a.set_title("(b) Haldane model: AC Hall conductivity")
a.legend(fontsize=7, frameon=False)
a = ax[1, 0]
a.plot(wA, Pp / Pp.max(), color=COLOR["spin"], lw=1.6, label="one magnon, σ+")
a.plot(wA, Pm / Pp.max(), color=COLOR["spin"], lw=1.6, ls="--", label="one magnon, σ−")
for L_ in Lr:
    a.axvline(L_, color=MUTED, lw=0.6, ls=":")
a.set_xlabel("ħω / J"); a.set_ylabel("absorption (norm.)")
a.set_title("(c) Néel AFM: AFMR (B = 0.2 J), two-magnon B1g (inset)")
a.legend(fontsize=7, frameon=False, loc="upper right")
ins = a.inset_axes([0.04, 0.50, 0.24, 0.38])
ins.plot(w2, np.imag(tm2["pair"]) / np.max(np.imag(tm2["pair"])), color=COLOR["light"], lw=1.2)
ins.axvline(2 * Aon, color=MUTED, lw=0.6, ls=":")
ins.set_xlim(0, 9.5); ins.set_xlabel("ħω / J", fontsize=7); ins.set_yticks([])
ins.text(0.05, 0.85, "two-magnon χ''", transform=ins.transAxes, fontsize=7); ins.tick_params(labelsize=7)
a = ax[1, 1]
wc = np.linspace(0, 3.2, 200)
a.plot(wc, 1 / np.sqrt(1 + wc ** 2), color=MUTED, lw=1.0, ls=":", label="Sodemann-Fu")
a.plot(wc, 1 / (1 + wc ** 2), color=MUTED, lw=1.0, ls=":")
a.plot(wt_ * tn, np.abs(J2), "o", color=COLOR["light"], ms=5, label="|J(2ω)| / τχ⁽¹⁾")
a.plot(wt_ * tn, J0, "s", color=COLOR["spin"], ms=5, label="J(0) rectified / τχ⁽¹⁾")
a.set_xlabel("ωτ"); a.set_title("(d) nonlinear Hall (tutorial 19 model)")
a.legend(fontsize=7, frameon=False)
fig.tight_layout()
save_figure(fig, "tutorial_50_finite_frequency", out)
say("figure written")
r.finish()
