"""Tutorial 57: lab spectra of bound states and of a superconductor.  Checks:
  1. Optical absorption (qinetic.experiments.optical, excitons of engines.bethe_salpeter.IsotropicExcitons):
     * parabolic two-band model with Coulomb interaction against the 2D Elliott formula written below: lines
       |psi_n(0)|^2 = 1/(pi a*^2 (n - 1/2)^3) at E_g - Ry*/(n - 1/2)^2 and the continuum (mu/2pi) S, S the 2D
       Sommerfeld factor e^{pi/kappa}/cosh(pi/kappa) (Shinada and Sugano, J. Phys. Soc. Jpn. 21, 1936 (1966)), both
       broadened with the same Lorentzian;
     * the absolute absorbance of one massive Dirac valley without interaction, 4 pi alpha (1/16)(1 + Delta/omega)^2
       for sigma^tau light (pi alpha / 4 per valley and spin in the massless limit), and its circular dichroism
       (Yao, Xiao and Niu, PRB 77, 235406 (2008));
     * a MoS2-like valley (Delta = 1.66 eV, hbar v = 3.51 eV A, Xiao et al., PRL 108, 196802 (2012); Rytova-Keldysh
       r0 = 41.47 A, Berkelbach, Hybertsen and Reichman, PRB 88, 045318 (2013)) as a lab spectrum (figure only).
  2. Two-magnon Raman (B1g, square-lattice AFM, S = 1/2, ladder): the lab spectrum in cm^-1 for J = 130 meV
     (illustrative), anti-Stokes / Stokes = exp(-hbar omega / k_B T), the peak of the broadened lab spectrum at the
     peak of SquareAFMRaman (units of J).
  3. STM of the BCS superconductor of input.toml (models.meanfield, U = -1.5): 2 Delta(0) / k_B T_c against 2 pi e^-gamma
     = 3.528 (BCS 1957); the lattice tunnelling DOS (every Bogoliubov level broadened by Gamma) against the Dynes formula
     (Dynes, Narayanamurti and Garno, PRL 41, 1509 (1978)); the zero-bias conductance against the closed form
     2 (Delta/T) sum (-1)^{n+1} n K_1(n Delta/T) and the dI/dV coherence peak at eV = Delta.
Writes docs/images/tutorial_57_optics_stm.png."""
import math
import os
import sys

import numpy as np
from scipy.integrate import quad

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style, pick  # noqa: E402

from qinetic.engines import bethe_salpeter as BS                  # noqa: E402
from qinetic.experiments import optical as OP                     # noqa: E402
from qinetic.experiments import stm as ST                         # noqa: E402
from qinetic.inputs import config as C                            # noqa: E402
from qinetic.models import meanfield as MF                        # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 57: optical absorption, two-magnon Raman and STM spectra")
cfg = inputs(HERE)

# ================================================================== 1. absorption
# 1a. 2D Elliott formula (parabolic, Coulomb): Eg = 0, mu = 1/2, eps = 1 -> Ry* = 1/4, a* = 2
X = BS.IsotropicExcitons("parabolic", Eg=0.0, mu=0.5, eps=1.0)
Ry, ab, mu = X.rydberg, X.bohr, X.mu
gam = 0.2 * Ry                                                    # half width of every line


def elliott(w):
    """sum_n |psi_n(0)|^2 L(w - E_n) + int dE (mu/2pi) S(E) L(w - E), L of half width gam."""
    L = lambda x: (gam / math.pi) / (x * x + gam * gam)
    n = np.arange(1, 4001)
    lines = float(np.sum(L(w + Ry / (n - 0.5) ** 2) / (math.pi * ab ** 2 * (n - 0.5) ** 3)))
    S = lambda E: 2.0 / (1.0 + math.exp(-2 * math.pi / math.sqrt(E / Ry))) if E > 0 else 2.0
    cont = quad(lambda E: S(E) * L(w - E), 0, np.inf, limit=400, epsabs=1e-12, epsrel=1e-10)[0]
    return lines + mu / (2 * math.pi) * cont


E_X, P2 = OP.oscillator_lines(X, +1, N=pick(400, 160), ms=(0,))
for w, lab in ((-4 * Ry, "1s"), (-Ry / 2.25, "2s"), (1.0 * Ry, "edge + 1 Ry"), (4.0 * Ry, "edge + 4 Ry")):
    ours = float(np.sum(P2 * (gam / math.pi) / ((w - E_X) ** 2 + gam ** 2)))
    r.close(f"Elliott spectrum at {lab}", ours / (mu / (2 * math.pi)), elliott(w) / (mu / (2 * math.pi)),
            rtol=pick(2e-2, 5e-2), source="Shinada-Sugano 1966 (2D hydrogen + Sommerfeld)")

# 1b. free massive Dirac valley: absolute absorbance
D = BS.IsotropicExcitons("dirac", Delta=1.0, v=1.0, eps=1e8, valley=1)
wD = np.array([1.5, 2.5])
gD = 0.04
for pol in (+1, -1):
    A, sig = OP.absorbance(D, wD, pol, gD, N=pick(600, 240), kscale=0.5, ms=(0, -2))
    for w, s in zip(wD, sig):
        ref = quad(lambda x: float(OP.dirac_free_conductance(x, 1.0, pol)) * (gD / math.pi) / ((w - x) ** 2 + gD ** 2),
                   1.0, 60.0, points=[w], limit=400)[0]
        r.close(f"Re sigma/(e^2/hbar), free Dirac, sigma{'+' if pol > 0 else '-'}, omega = {w:g} Delta", s, ref,
                rtol=pick(1e-2, 3e-2), source="(1/16)(1 +- Delta/omega)^2, Yao-Xiao-Niu 2008")
r.close("massless limit: absorbance per valley and spin", 4 * math.pi * OP.ALPHA * OP.dirac_free_conductance(1e6, 0.0),
        math.pi * OP.ALPHA / 4, rtol=1e-12, source="pi alpha / 4 (graphene: pi alpha for 4 flavours)")

# 1c. MoS2-like valley in lab units (figure)
Dau, vau = OP.a_u(1.66, 3.51)
M = BS.IsotropicExcitons("dirac", Delta=Dau, v=vau, eps=1.0, r0=41.47 / OP.BOHR_A, valley=1)
w_eV = np.linspace(1.0, 2.6, pick(400, 100))
A_mos2, _ = OP.absorbance(M, w_eV / OP.HARTREE_EV, +1, 0.05 / OP.HARTREE_EV, N=pick(300, 80))
E1s = float(np.min(OP.oscillator_lines(M, +1, N=pick(200, 80), ms=(0,))[0]))
r.close("MoS2-like valley: 1s binding energy Delta - E_1s (eV)", (Dau - E1s) * OP.HARTREE_EV, 0.54, rtol=0.1,
        source="Berkelbach et al. 2013 (parabolic, mu = 0.25): 0.54 eV")

# ================================================================== 2. two-magnon Raman
J_MEV, T_RAMAN = 130.0, 300.0
R = BS.SquareAFMRaman(S=0.5, J=1.0)
kw = dict(n=pick(300, 100), n_nu=pick(1201, 401))
sh = np.linspace(200.0, 5600.0, pick(1081, 271))
IS0, IAS0 = OP.raman_spectrum(R, sh, J_MEV, T_RAMAN, **kw)
T_cm = T_RAMAN * ST.kelvin_to_meV(1.0) * OP.CM_PER_MEV
ok = IS0 > 1e-6 * IS0.max()
r.close("Raman: max |I_AS/I_S e^{hw/kT} - 1|", float(np.max(np.abs(IAS0[ok] / IS0[ok] * np.exp(sh[ok] / T_cm) - 1))),
        0.0, atol=1e-12, source="detailed balance")
wJ = np.linspace(2.0, 3.6, pick(1601, 401))
peak_J, _ = BS.peak_fit(wJ, R.intensity(wJ, **kw), frac=0.1)
IS, IAS = OP.raman_spectrum(R, sh, J_MEV, T_RAMAN, fwhm=40.0, **kw)
x, _ = BS.peak_fit(sh, IS, frac=0.05)
J_cm = J_MEV * OP.CM_PER_MEV
r.close("Raman: peak of the lab spectrum (cm^-1)", x, peak_J * J_cm, rtol=pick(1e-2, 2e-2),
        source=f"SquareAFMRaman peak {peak_J:.3f} J x J")

# ================================================================== 3. STM
U = -1.5
kin = C.model_from_config(cfg)
N_MF = pick(240, 60)
bcs = MF.solve(kin, U, 0.0, "bcs", N=N_MF, hartree=False, mixing=1.0, tol=1e-11)
Delta = float(bcs.delta[0])
Tc = MF.critical_temperature(kin, U, "bcs", 0.2 * Delta, Delta, N=N_MF, hartree=False)
r.close("2 Delta(0) / k_B T_c", 2 * Delta / Tc, ST.BCS_RATIO, rtol=0.01, source="BCS 1957: 3.528")

Gam = 0.2 * Delta
NK = pick(900, 300)
kg = MF.k_grid(kin.lattice, NK)
E = np.linspace(-4 * Delta, 4 * Delta, pick(321, 81))
N_s = ST.bdg_dos(bcs.model, E, Gam, kg)
N_n = ST.bdg_dos(kin, E, Gam, kg, electrons=np.arange(2))
ratio = N_s / N_n
for e in (0.0, 1.0, 2.0):
    i = int(np.argmin(np.abs(E - e * Delta)))
    r.close(f"lattice N_s/N_n at E = {e:g} Delta", ratio[i], float(ST.dynes_dos(E[i], Delta, Gam)),
            rtol=pick(3e-2, 6e-2), source="Dynes et al. 1978")

T_stm = 0.1 * Tc
r.close("G(0)/G_N, BCS DOS (closed form) at T = Delta/3", ST.zero_bias_bcs(1.0, 1 / 3),
        2 * quad(lambda u: math.cosh(u) * float(ST.thermal_window(math.cosh(u), 1 / 3)), 0, 40, epsrel=1e-12)[0],
        rtol=1e-9, source="2 (Delta/T) sum (-1)^{n+1} n K_1(n Delta/T)")
Eg = np.linspace(-8 * Delta, 8 * Delta, pick(16001, 4001))
V = np.linspace(0.0, 3 * Delta, pick(301, 76))
G = ST.conductance(V, Eg, ST.dynes_dos(Eg, Delta, 0.02 * Delta), T_stm)
for v in (0.5, 1.0, 1.5):
    ref = quad(lambda e: float(ST.dynes_dos(e, Delta, 0.02 * Delta) * ST.thermal_window(e - v * Delta, T_stm)),
               -8 * Delta, 8 * Delta, points=[-Delta, Delta, v * Delta], limit=800, epsabs=1e-12)[0]
    r.close(f"dI/dV at eV = {v:g} Delta (T = 0.1 T_c, Gamma = 0.02 Delta)", float(np.interp(v * Delta, V, G)), ref,
            rtol=pick(2e-3, 2e-2), source="quad of the Dynes DOS x thermal window")
r.true("dI/dV coherence peak just above Delta (thermal smearing)", 1.0 <= V[np.argmax(G)] / Delta < 1.15,
       f"eV/Delta = {V[np.argmax(G)] / Delta:.3f}", source="Tinkham Eq. (3.82)")

# ================================================================== figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
ax[0].plot(w_eV, 100 * A_mos2, color=COLOR["light"])
ax[0].set(xlabel=r"$\hbar\omega$ (eV)", ylabel=r"absorbance $\sigma^+$ (%)", title="(a) MoS$_2$-like valley, excitons")
ax[1].semilogy(sh, IS / IS.max(), color=COLOR["spin"], label="Stokes")
ax[1].semilogy(sh, IAS / IS.max(), color=COLOR["heat"], label=f"anti-Stokes, {T_RAMAN:g} K")
ax[1].set(ylim=(1e-8, 2), xlabel=r"Raman shift (cm$^{-1}$)", ylabel="intensity (norm.)", title=f"(b) two-magnon B1g, J = {J_MEV:g} meV")
ax[1].legend(fontsize=7)
ax[2].plot(E / Delta, ratio, color=COLOR["spin"], label="lattice BCS (mean field)")
ax[2].plot(E / Delta, ST.dynes_dos(E, Delta, Gam), "--", color=MUTED, label="Dynes")
ax[2].plot(V / Delta, G, color=COLOR["heat"], label=r"dI/dV, $T = 0.1T_c$")
ax[2].set(xlabel=r"$E/\Delta$, $eV/\Delta$", ylabel=r"$N_s/N_n$, $G/G_N$", title="(c) STM of the BCS superconductor")
ax[2].legend(fontsize=7)
fig.tight_layout()
save_figure(fig, "tutorial_57_optics_stm", out)
r.finish()
