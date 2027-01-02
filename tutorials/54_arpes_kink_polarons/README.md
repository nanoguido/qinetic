# 54 · Virtual ARPES: electron–phonon kink and polaron replica bands

> **Lesson 3.12** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (⚡ electrons, 🎵 phonons)
> **Before:** [lesson 3.11](../55_brillouin_light_scattering) (Brillouin light scattering) · **Next:** [lesson 3.13](../56_eels_plasmons) (virtual EELS)

## 🎯 What you will learn

* what a photoemission analyser records: the spectral function A(k, ω), times the Fermi function, blurred by the
  resolution;
* how coupling to one optical phonon bends the band at −ω₀ (the kink) and flattens it by 1 + λ near E<sub>F</sub>;
* to read the self-energy back from the map with momentum distribution curves (MDCs), as experimentalists do;
* why a strongly coupled electron at low density shows replica bands every ω₀, with Poisson weights.

**References:** S. Engelsberg and J. R. Schrieffer, Phys. Rev. **131**, 993 (1963); A. Damascelli, Z. Hussain and
Z.-X. Shen, RMP **75**, 473 (2003); S. Moser *et al.*, PRL **110**, 196403 (2013) (anatase TiO₂); Z. Wang *et al.*,
Nat. Mater. **15**, 835 (2016) (SrTiO₃).

## 📐 The physics, from the self-energy to the photocurrent

**1. The photocurrent.** In the sudden approximation (Damascelli *et al.*) the analyser counts

$$
I(\mathbf k,\omega) = |M|^2\,A(\mathbf k,\omega)\,f(\omega)\ \otimes\ (\Delta E,\Delta k),\qquad
A(\mathbf k,\omega) = -\frac1\pi\,\mathrm{Im}\,\frac{1}{\omega-\xi_{\mathbf k}-\Sigma(\omega)} ,
$$

with ω measured from E<sub>F</sub>, f the Fermi function, M the matrix element (constant here) and ⊗ a Gaussian
convolution with the energy and momentum resolutions.

**2. The band.** A parabolic band ξ<sub>k</sub> = ħ²k²/2m* − E<sub>F</sub> with m* = 0.60 m<sub>e</sub> and E<sub>F</sub> = 0.5 eV (the
bottom of the square-lattice band of `input.toml`, m* = (ħ²/2m<sub>e</sub>)/(ta²)).

**3. The electron–phonon self-energy.** One Einstein (LO) phonon ω₀ with a constant coupling λ. At T = 0, for a flat
density of states on [−E<sub>F</sub>, W] (Engelsberg and Schrieffer 1963; G. D. Mahan, *Many-Particle Physics*, 3rd ed.
(2000), chapter on electron–phonon interactions), with p = λω₀/2:

$$
\mathrm{Im}\,\Sigma(\omega) = -\pi p\quad\text{for } \omega_0<\omega<\omega_0+W \text{ or } -\omega_0-E_F<\omega<-\omega_0,\quad 0\ \text{otherwise},
$$

$$
\mathrm{Re}\,\Sigma(\omega) = p\left[\ln\left|\frac{\omega-\omega_0}{\omega-\omega_0-W}\right| + \ln\left|\frac{\omega+\omega_0+E_F}{\omega+\omega_0}\right|\right] - (\omega\to0) .
$$

Re Σ peaks at ±ω₀: the kink. Its slope at E<sub>F</sub> is the mass enhancement

$$
\lambda_{\rm eff} = -\frac{\partial\,\mathrm{Re}\,\Sigma}{\partial\omega}\Big|_0 = \lambda\left[1-\frac{\omega_0}{2}\left(\frac{1}{\omega_0+W}+\frac{1}{\omega_0+E_F}\right)\right]
\xrightarrow{W,E_F\to\infty}\lambda ,\qquad v_F^* = \frac{v_F}{1+\lambda_{\rm eff}} .
$$

The package builds −2 Im Σ from the Fröhlich rate of `engines.electron_phonon` at finite T (10 K) and gets Re Σ by
an exact Kramers–Kronig transform, plus a constant impurity rate; the closed form above is the check.

**4. Reading Σ back (MDC analysis).** At fixed ω, a cut I(k) is a Lorentzian in k centred at the k where
ω − ξ<sub>k</sub> − Re Σ(ω) = 0. So, from the MDC peak k<sub>m</sub>(ω), Re Σ(ω) = ω − ξ(k<sub>m</sub>) (Damascelli *et al.*).

**5. Polaron replicas.** At low density (E<sub>F</sub> < ω₀) a strongly coupled electron drags a phonon cloud. In the
independent-boson picture (Mahan, chapter on exactly solvable models) its spectrum is a Franck–Condon series, copies of the band every ω₀ below
it:

$$
A(\omega) = \sum_{n\ge0} e^{-a}\,\frac{a^n}{n!}\,\delta(\omega-E_{qp}+n\omega_0),\qquad Z = e^{-a} ,
$$

with a the Huang–Rhys factor. So I₁/I₀ = a and I₂/I₁ = a/2. The formulas with the package's conventions are in
`src/qinetic/experiments/arpes.py`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `hamiltonian = "quadratic"`, `statistics = "fermi"`, `mu = -1.27764` | μ = −4t + E<sub>F</sub> with E<sub>F</sub> = 0.5 eV |
| `[lattice]` | square, a = 3.78 Å | only the band bottom matters: parabolic |
| `[[hopping]]` | t = 0.44441 eV (entered as −t) | m* = 3.80998/(ta²) = 0.60 m<sub>e</sub> |

The phonon (ω₀ = 50 meV, λ = 0.6, W = 2 eV, 10 K, impurity rate 4 meV), the resolution (ΔE = 10 meV,
Δk = 0.004 Å⁻¹) and the polaron part (ω₀ = 108 meV, 90 meV lines, a = 1, E<sub>F</sub> = 30 meV) are set in `check.py`.

## ▶️ Run it

```bash
qkt check tutorials/54_arpes_kink_polarons/input.toml
python tutorials/54_arpes_kink_polarons/check.py results/tutorial_54      # about 20 s
```

**What `qkt check` tells you:**

```
fermions   : mu = -1.27764; energies measured from mu (bottom of the bands -0.5)
bands      : -0.5 to 3.05528 from mu; mu crosses a band (metal)
```

The band bottom is 0.5 eV below μ: E<sub>F</sub> = 0.5 eV.

**What to look at in the figure:** (a) the ARPES map with 10 meV and 0.004 Å⁻¹ resolution. The MDC peaks (orange)
leave the bare band (dashed) and bend at −ω₀ = −50 meV. (b) Re Σ read off the map, without and with resolution,
against Engelsberg–Schrieffer. (c) A shallow band (E<sub>F</sub> = 30 meV) of polarons with anatase-like line shapes
(ω₀ = 108 meV, 90 meV FWHM): replica bands below the quasiparticle band.

![ARPES kink and polaron replicas](../../docs/images/tutorial_54_arpes.png)

## 🐍 The same from Python

```python
from qinetic.experiments import arpes as AR

band = AR.Band(mass=0.6, E_F=0.5)                                   # eV, 1/Å
se = AR.PhononSelfEnergy(band, omega0=0.05, lam=0.6, T_K=10, W=2.0, gamma_imp=0.004)
print(band.k_F, se.mass_enhancement())                              # 0.28061 1/Å, 0.5660
I = AR.photocurrent(band, se, k, omega, T_K=10, dE=0.010, dk=0.004)   # (n_k, n_omega) for your k, omega grids
k_peak = AR.mdc_peaks(k, I)                                         # MDC dispersion -> Re Sigma = omega - xi(k_peak)
A = AR.franck_condon(omega, E_qp, a=1.0, omega0=0.108, fwhm=0.09)   # polaron replicas
```

## 📏 Convergence and common mistakes

* **Resolution moves the kink.** With ΔE = 10 meV the maximum of the read-off Re Σ is at −54 meV, not −50 meV.
  Resolve the kink before fitting ω₀.
* **λ<sub>eff</sub> is not λ.** A finite band and E<sub>F</sub> lower the slope: 0.566 for λ = 0.6 here. Comparing an ARPES
  slope with an infinite-band λ overestimates the coupling by 6 %.
* **MDC vs EDC.** MDCs give clean Lorentzians when Σ does not depend on k; EDCs (cuts at fixed k) mix Σ(ω) with the
  Fermi cutoff and the resolution.
* **Broad replicas overlap.** The apparent spacing of 90 meV wide peaks is smaller than ω₀ (exercise 4).

## 🧪 From the model to a real experiment

Moser *et al.* fit ħω₀ = 108 meV (an LO mode seen in Raman) with 90 meV wide peaks in anatase TiO₂ and see the first
satellite about 100 meV below the quasiparticle. Broad, overlapping peaks pull the apparent spacing below ω₀; with
a = 1 (our choice, not fitted to their data) the virtual spectrum gives 100.7 meV. Kinks at a few tens of meV are
the classic ARPES signature of electron–phonon coupling in metals; the matrix element, ignored here, changes
intensities but not the peak positions used in the MDC analysis.

## 📊 Comparison (`check.py`)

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

```
lambda_eff = -dRe Sigma/d omega at E_F                  0.565997      0.56541  ok   (ES, finite band)
Im Sigma_ep(-3 omega_0) (meV)                           -47.1239     -47.1239  ok   (-(pi/2) lambda omega_0)
MDC: max |Re Sigma_read - Re Sigma| (meV), no resolution  0.0044278         0  ok   (Damascelli et al. 2003, MDC analysis)
MDC: v_F*/v_F near E_F                                  0.637162      0.63881  ok   (1/(1 + lambda_eff))
kink (maximum of Re Sigma) with resolution (meV)             -54          -50  ok   (kink at -omega_0 within dE)
I_1 / I_0                                                1.00003            1  ok   (Poisson: a)
quasiparticle weight Z                                  0.367734     0.367879  ok   (e^{-a} (Lorentzian tails cut at the window))
```

## ✍️ Exercises

1. **Stronger coupling.** Compute λ<sub>eff</sub> and v<sub>F</sub>*/v<sub>F</sub> for λ = 0.3, 0.6 and 1.0 (ω₀ = 50 meV, W = 2 eV,
   E<sub>F</sub> = 0.5 eV).
   <details><summary>Solution</summary><code>mass_enhancement()</code>: λ<sub>eff</sub> = 0.2830, 0.5660, 0.9433, so
   v<sub>F</sub>*/v<sub>F</sub> = 0.7794, 0.6386, 0.5146. The ratio λ<sub>eff</sub>/λ = 0.943 is the same for all three: the
   finite-band factor of step 3 does not depend on λ.</details>
2. **The broadening above the kink.** What is Im Σ below −ω₀ for these three λ?
   <details><summary>Solution</summary>−(π/2)λω₀ = −23.56, −47.12, −78.54 meV (plus the impurity part): the band
   below the kink is broadened by 2|Im Σ|, about 94 meV for λ = 0.6.</details>
3. **Replica weights.** For a = 0.5, 1 and 2, give Z and the weights of the first three replicas.
   <details><summary>Solution</summary>e<sup>−a</sup>aⁿ/n!: a = 0.5: 0.6065, 0.3033, 0.0758, 0.0126. a = 1: 0.3679,
   0.3679, 0.1839, 0.0613. a = 2: 0.1353, 0.2707, 0.2707, 0.1804. For a > 1 the first replica is as strong as or
   stronger than the quasiparticle peak.</details>
4. **Why 100.7 meV and not 108 meV?**
   <details><summary>Solution</summary>With 90 meV wide lines, the quasiparticle peak and the first replica (equal
   weights for a = 1) overlap, and the maxima of the sum are pulled towards each other. <code>check.py</code> finds
   100.7 meV with a = 1, close to the ~100 meV that Moser <em>et al.</em> see. Fit the full series, not the peak
   positions.</details>

## 🔗 What comes next

* [Lesson 3.13](../56_eels_plasmons): electrons losing energy to plasmons.
* [Lesson 4.1](../08_phonons_and_polarons): phonons and magnon polarons.
* [Lesson 4.8](../33_interspecies_collisions): the electron–phonon and electron–magnon rates behind Σ.
