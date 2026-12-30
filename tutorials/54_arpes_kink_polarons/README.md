# 54 · Virtual ARPES: electron–phonon kink and polaron replica bands

**Goal:** turn an electron band and its self-energy into what a photoemission analyser records, and read the
self-energy back from the map as an experimentalist would.

**Physics** (`qinetic.experiments.arpes`).
* **Photocurrent.** I(k, ω) = |M|² A(k, ω) f(ω), convolved with the energy and momentum resolution
  (sudden approximation). A = −(1/π) Im 1/(ω − ξ_k − Σ(ω)).
* **Kink.** One Einstein (LO) phonon ω₀ with coupling λ. The decay rate −2 Im Σ comes from the Fröhlich rate of
  `engines.electron_phonon` (`frohlich_monolayer_rate`); Re Σ follows by an exact Kramers–Kronig transform. Below ω₀
  the band is flatter by 1 + λ; at ω₀ it bends (the kink) and broadens.
* **Polaron replicas.** At low density (E_F < ω₀) a strongly coupled electron drags a phonon cloud. Its spectrum is
  a Franck–Condon series: copies of the band every ω₀ below it, with Poisson weights e^−a aⁿ/n!.

**References:**
* S. Engelsberg and J. R. Schrieffer, Phys. Rev. **131**, 993 (1963)
* A. Damascelli, Z. Hussain and Z.-X. Shen, RMP **75**, 473 (2003)
* S. Moser *et al.*, PRL **110**, 196403 (2013) (anatase TiO₂); Z. Wang *et al.*, Nat. Mater. **15**, 835 (2016) (SrTiO₃)

## Run

```bash
qkt check tutorials/54_arpes_kink_polarons/input.toml
python tutorials/54_arpes_kink_polarons/check.py results/tutorial_54      # ~20 s
```

## Input

`input.toml` holds the band: a square lattice with a = 3.78 Å and t chosen so that the band bottom has
m* = 0.60 mₑ, filled to E_F = 0.5 eV. Phonon energy, coupling, temperature and resolution are set in `check.py`.
From Python:

```python
from qinetic.experiments import arpes as AR
band = AR.Band(mass=0.6, E_F=0.5)                                   # eV, 1/Å
se = AR.PhononSelfEnergy(band, omega0=0.05, lam=0.6, T_K=10, W=2.0, gamma_imp=0.004)
I = AR.photocurrent(band, se, k, omega, T_K=10, dE=0.010, dk=0.004)   # (n_k, n_omega)
k_peak = AR.mdc_peaks(k, I)                                         # MDC dispersion -> Re Sigma = omega - xi(k_peak)
A = AR.franck_condon(omega, E_qp, a=1.0, omega0=0.108, fwhm=0.09)   # polaron replicas
```

## Reference figure

![ARPES kink and polaron replicas](../../docs/images/tutorial_54_arpes.png)

(a) ARPES map with 10 meV and 0.004 Å⁻¹ resolution. The MDC peaks (orange) leave the bare band (dashed) and bend at
−ω₀ = −50 meV. (b) Re Σ read off the map, without and with resolution, against Engelsberg–Schrieffer.
(c) Shallow band (E_F = 30 meV) of polarons with anatase-like line shapes (ω₀ = 108 meV, 90 meV FWHM): replica
bands below the quasiparticle band.

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Re Σ at −300, −100, −30, +20, +120 meV | to 0.2 % | Engelsberg–Schrieffer, band [−E_F, W] at T = 0 (10 K here) |
| λ_eff = −∂Re Σ/∂ω at E_F | 0.5660 | 0.5654 (finite band); λ = 0.6 for an infinite band |
| Im Σ beyond ω₀ | −47.124 meV | −(π/2)λω₀ |
| Re Σ read from the MDC peaks (no resolution) | within 0.005 meV | input Σ |
| v_F*/v_F from the map | 0.637 | 1/(1 + λ_eff) = 0.639 |
| kink position with 10 meV resolution | −54 meV | −ω₀ = −50 meV (within ΔE) |
| replica spacing, weights I₁/I₀, I₂/I₁, Z | 108 meV, 1.000, 0.500, 0.3677 | ω₀, a, a/2, e^−a |
| apparent satellite spacing with 90 meV lines | 100.7 meV | Moser *et al.*: ~100 meV observed, ħω₀ = 108 meV fitted |

The last row is the one link to the measurement. Moser *et al.* fit ħω₀ = 108 meV (an LO mode seen in Raman) with
90 meV wide peaks, and see the first satellite about 100 meV below the quasiparticle. Broad, overlapping peaks pull
the apparent spacing below ω₀; with a = 1 (our choice, not fitted to their data) the virtual spectrum gives
100.7 meV. The numbers are taken from the text of their arXiv version (1303.5640).

## Try next

* Raise λ or ω₀ and watch the kink move and the high-energy band broaden.
* `huang_rhys(FrohlichMonolayer(...).g2, omega0, q_max)`: a for a polar monolayer, then the replica intensities.
