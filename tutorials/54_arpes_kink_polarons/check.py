"""Tutorial 54: virtual ARPES with qinetic.experiments.arpes.  Checks:
  1. The band of input.toml: m* = (hbar^2/2m_e) / (t a^2), E_F from mu.
  2. Electron-phonon kink (Einstein phonon omega_0, Engelsberg-Schrieffer coupling lambda): the self-energy built
     from engines.electron_phonon.frohlich_monolayer_rate by Kramers-Kronig against the closed form of a flat band
     [-E_F, W] at T = 0 (written below), the mass enhancement lambda_eff = -dRe Sigma/d omega and its
     infinite-band limit lambda (Engelsberg and Schrieffer, Phys. Rev. 131, 993 (1963)), Im Sigma = -(pi/2) lambda
     omega_0 beyond the phonon energy; the self-energy read off the simulated ARPES map (MDC analysis, Damascelli,
     Hussain and Shen, RMP 75, 473 (2003)) against the input one, with and without the analyser resolution.
  3. Polaron replica bands (Franck-Condon / independent boson): replicas every omega_0, Poisson weights
     I_n+1/I_n = a/(n+1), quasiparticle weight e^{-a}; anatase TiO2 line shape of Moser et al., PRL 110, 196403
     (2013): omega_0 = 108 meV (their LO mode), Voigt FWHM 90 meV, satellite observed ~100 meV below the
     quasiparticle (numbers from the text of the arXiv version 1303.5640; the coupling a = 1 is illustrative).
Writes docs/images/tutorial_54_arpes.png."""
import math
import os
import sys

import numpy as np
np.seterr(divide="ignore")                      # the closed form is log-singular at omega = -+omega_0

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from checks import Report, inputs, save_figure, style, pick  # noqa: E402

from qinetic.experiments import arpes as AR                       # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else None
r = Report("Tutorial 54: virtual ARPES, electron-phonon kink and polaron replicas")
cfg = inputs(HERE)

# ------------------------------------------------------------------ parameters (eV, 1/A, K)
OMEGA0, LAM, W_TOP, T_K, G_IMP = 0.050, 0.6, 2.0, 10.0, 0.004     # kink part
DE, DK = 0.010, 0.004                                              # analyser resolution (FWHM)
MOSER_W0, MOSER_FWHM, MOSER_A, MOSER_EF = 0.108, 0.090, 1.0, 0.030

# ------------------------------------------------------------------ 1. the band of input.toml
t = -cfg["hopping"][0]["bonds"][0][4]
a = cfg["lattice"]["a1"][0]
mass = AR.HBAR2_2ME / (t * a * a)
E_F = cfg["model"]["mu"] + 4 * t
r.close("m* = (hbar^2/2m_e)/(t a^2) (m_e)", mass, 0.60, rtol=1e-4, source="anatase-like in-plane mass")
r.close("E_F = mu + 4t (eV)", E_F, 0.5, rtol=1e-4, source="input.toml")
band = AR.Band(mass, E_F)


# ------------------------------------------------------------------ 2. kink: closed form (T = 0, flat band [-E_F, W])
def es_sigma(w, lam, w0, EF, W):
    """Engelsberg-Schrieffer Re Sigma for a band [-E_F, W] (Re Sigma(0) = 0) and Im Sigma (T = 0)."""
    p = 0.5 * lam * w0
    f = lambda x: p * (np.log(np.abs((x - w0) / (x - w0 - W))) + np.log(np.abs((x + w0 + EF) / (x + w0))))
    im = -np.pi * p * (((w > w0) & (w < w0 + W)) | ((w < -w0) & (w > -w0 - EF)))
    return f(w) - f(0.0), im


se = AR.PhononSelfEnergy(band, OMEGA0, LAM, T_K=T_K, W=W_TOP, gamma_imp=G_IMP, n_grid=pick(8000, 2000))
for w in (-0.3, -0.1, -0.03, 0.02, 0.12):
    re, im = es_sigma(np.array(w), LAM, OMEGA0, E_F, W_TOP)
    r.close(f"Re Sigma({w * 1e3:+.0f} meV) (meV)", 1e3 * np.real(se(w))[0], 1e3 * float(re), rtol=2e-3, atol=0.02,
            source="Engelsberg-Schrieffer, finite band")
lam_eff = LAM * (1 - 0.5 * OMEGA0 * (1 / (OMEGA0 + W_TOP) + 1 / (OMEGA0 + E_F)))
r.close("lambda_eff = -dRe Sigma/d omega at E_F", se.mass_enhancement(), lam_eff, rtol=2e-3,
        source="ES, finite band")
r.close("  vs infinite-band lambda", se.mass_enhancement(), LAM, rtol=0.1, source="ES 1963: m*/m = 1 + lambda")
r.close("Im Sigma_ep(-3 omega_0) (meV)", 1e3 * (np.imag(se(-3 * OMEGA0))[0] + G_IMP / 2),
        -1e3 * 0.5 * np.pi * LAM * OMEGA0, rtol=2e-3, source="-(pi/2) lambda omega_0")

# the measurement: map, MDC dispersion, self-energy read off
k = np.linspace(0.2 * band.k_F, 1.3 * band.k_F, pick(2401, 801))
om = np.linspace(-0.25, 0.05, pick(1201, 301))
I0 = AR.photocurrent(band, se, k, om, T_K)
Ires = AR.photocurrent(band, se, k, om, T_K, dE=DE, dk=DK)
occ = om < -3 * AR.kelvin_to_eV(T_K)
sig_in = np.real(se(om))
sig0 = om - band.xi(AR.mdc_peaks(k, I0))
sigr = om - band.xi(AR.mdc_peaks(k, Ires))
win = occ & (om > -0.006)
r.close("MDC: max |Re Sigma_read - Re Sigma| (meV), no resolution", 1e3 * np.max(np.abs(sig0 - sig_in)[occ]), 0.0,
        atol=pick(0.3, 1.0), source="Damascelli et al. 2003, MDC analysis")
slope = np.polyfit(band.xi(AR.mdc_peaks(k, I0))[win], om[win], 1)[0]
r.close("MDC: v_F*/v_F near E_F", slope, 1 / (1 + lam_eff), rtol=pick(1e-2, 3e-2), source="1/(1 + lambda_eff)")
w_kink = om[occ][np.argmax(sigr[occ])]
r.close("kink (maximum of Re Sigma) with resolution (meV)", 1e3 * w_kink, -1e3 * OMEGA0, atol=1e3 * DE,
        source="kink at -omega_0 within dE")

# ------------------------------------------------------------------ 3. polaron replicas
wf = np.linspace(-1.0, 0.2, pick(24001, 6001))
A = AR.franck_condon(wf, 0.0, MOSER_A, MOSER_W0, 0.002)
x, h = AR.edc_peaks(wf, A)
r.close("replica spacing, narrow lines (meV)", 1e3 * (x[0] - x[1]), 1e3 * MOSER_W0, rtol=1e-4, source="omega_0")
r.close("I_1 / I_0", h[1] / h[0], MOSER_A, rtol=2e-3, source="Poisson: a")
r.close("I_2 / I_1", h[2] / h[1], MOSER_A / 2, rtol=2e-3, source="Poisson: a/2")
QP = AR.franck_condon(wf, 0.0, MOSER_A, MOSER_W0, 0.002, n_max=0)
TRAPZ = getattr(np, "trapezoid", None) or np.trapz
r.close("quasiparticle weight Z", TRAPZ(QP, wf) / TRAPZ(A, wf), math.exp(-MOSER_A), rtol=5e-3,
        source="e^{-a} (Lorentzian tails cut at the window)")
shallow = AR.Band(mass, MOSER_EF)
kk = np.linspace(-0.2, 0.2, pick(401, 101))
ww = np.linspace(-0.5, 0.1, pick(601, 151))
M = AR.replica_map(shallow, kk, ww, MOSER_A, MOSER_W0, MOSER_FWHM, T_K, dE=0.03, dk=0.01)
edc = M[np.argmin(np.abs(kk))]
xm, hm = AR.edc_peaks(ww, edc, min_rel=0.05)
sp = 1e3 * (xm[0] - xm[1]) if len(xm) > 1 else float("nan")
r.true("anatase line shape: apparent satellite spacing < omega_0 (overlap of 90 meV lines)", sp < 1e3 * MOSER_W0,
       f"{sp:.1f} meV (Moser: ~100 meV seen, 108 meV fitted)", source="Moser et al. 2013")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.3))
ax[0].pcolormesh(k, 1e3 * om, Ires.T, shading="auto", cmap="Greens")
ax[0].plot(k, 1e3 * band.xi(k), "--", color=MUTED, lw=1, label="bare band")
ax[0].plot(AR.mdc_peaks(k, Ires)[occ], 1e3 * om[occ], color=COLOR["heat"], lw=1.2, label="MDC peaks")
ax[0].set(xlim=(k[0], k[-1]), ylim=(1e3 * om[0], 1e3 * om[-1]), xlabel=r"$k$ (1/Å)", ylabel=r"$\omega$ (meV)",
          title="(a) kink at the phonon energy")
ax[0].legend(fontsize=7, loc="lower left")
ax[1].plot(1e3 * om, 1e3 * es_sigma(om, LAM, OMEGA0, E_F, W_TOP)[0], color=MUTED, lw=2.5,
           label="Engelsberg–Schrieffer")
ax[1].plot(1e3 * om[occ], 1e3 * sig0[occ], color=COLOR["heat"], lw=1.2, label="read from the map")
ax[1].plot(1e3 * om[occ], 1e3 * sigr[occ], ":", color=COLOR["spin"], lw=1.2, label="with resolution")
ax[1].set(xlabel=r"$\omega$ (meV)", ylabel=r"Re $\Sigma$ (meV)", title="(b) self-energy", ylim=(-40, 60))
ax[1].legend(fontsize=7)
ax[2].pcolormesh(kk, 1e3 * ww, M.T, shading="auto", cmap="Greens")
ax[2].set(xlabel=r"$k$ (1/Å)", ylabel=r"$\omega$ (meV)", title="(c) polaron replicas (anatase-like)")
fig.tight_layout()
save_figure(fig, "tutorial_54_arpes", out)
r.finish()
