# 12 · NV relaxometry

> **Lesson 3.6** · level 3, nonlinear, light, lab · ⏱ 45 minutes · 🔬 virtual experiment (🧲 magnons)
> **Before:** [lesson 3.5](../43_photogalvanic_shift_injection) (shift and injection currents) · **Next:** [lesson 3.7](../13_nonlocal_and_spin_seebeck) (nonlocal transport and spin Seebeck effect)

## 🎯 What you will learn

* how the thermal magnons of a 2D magnet make a fluctuating magnetic field above it;
* how that field noise, at the NV frequency, flips the spin of an NV centre (golden rule): the relaxation rate
  1/T₁;
* why the NV acts as a filter in momentum (height d) and in energy (frequency f), and what the rate tells about the
  magnon dispersion;
* to run an `[[experiment]] type = "nv"` in SI units and compare it with the spin-wave law of the paper.

**Publication:** S. Chatterjee, J. F. Rodriguez-Nieva and E. Demler, Phys. Rev. B **99**, 104425 (2019), Eq. (16).
Honeycomb ferromagnet, S = 1/2, J = 1 meV, a = 4 Å.

## 📐 The physics, from magnons to the measured rate

**1. The magnet.** A honeycomb ferromagnet, +J S<sub>i</sub>·S<sub>j</sub> with J = −1 meV in Qinetic's sign convention. At
small q the magnon band is parabolic (Chatterjee *et al.*, Sec. IV A):

$$
\varepsilon(\mathbf q) \simeq \rho\,q^2,\qquad \rho = \tfrac34\,|J|S a^2 = 6\ \mathrm{meV\,\AA^2} .
$$

**2. The field of a sheet of moments.** The moments m = −g<sub>s</sub>μ<sub>B</sub>S of the magnet, n<sub>s</sub> per area,
produce at a height h above the sheet (magnetostatics: J. D. Jackson, *Classical Electrodynamics*, 3rd ed. (1999),
Ch. 5; the kernel is that of Chatterjee *et al.*, App. A)

$$
\mathbf B(\mathbf q, h) = -\frac{\mu_0}{2}\,e^{-qh}\,K(\mathbf q)\,\mathbf m(\mathbf q),\qquad
K(\mathbf q) = \begin{pmatrix} q_x^2/q & q_xq_y/q & iq_x\\ q_xq_y/q & q_y^2/q & iq_y\\ iq_x & iq_y & -q\end{pmatrix}.
$$

The factor e<sup>−qh</sup> is the key: an NV at height d only sees magnons with q ≲ 1/d.

**3. Field noise from the spin structure factor.** The field correlations at frequency ω are those of the spins,

$$
N_{ab}(\omega) = \int dt\,e^{i\omega t}\langle B_a(t)B_b(0)\rangle
= 2\pi n_s\Big(\frac{\mu_0 g_s\mu_B}{2}\Big)^2\int\frac{d^2q}{(2\pi)^2}\,e^{-2qh}\,
\big[K(\mathbf q)\,S(\mathbf q,\omega)\,K(\mathbf q)^\dagger\big]_{ab},
$$

with S(q, ω) the dynamical structure factor of lesson 1.6 (LSWT magnon lines of width `linewidth`, thermal factor
1 + n<sub>B</sub>(ω), so that detailed balance is exact). This is the fluctuation–dissipation theorem at work
(Chatterjee *et al.*, Eq. (15)). The full derivation with the package's conventions is at the top of
`src/qinetic/experiments/nv_relaxometry.py`.

**4. The NV as a detector.** The NV is a spin 1 with a splitting D = 2.87 GHz between m<sub>s</sub> = 0 and ±1 (split
further by a field along its axis). The transverse noise at the NV frequency drives 0 ↔ ±1 transitions. By Fermi's
golden rule (J. J. Sakurai and J. Napolitano, *Modern Quantum Mechanics*, 2nd ed. (2011), Ch. 5), with
V = ħγ<sub>NV</sub>B·S<sub>NV</sub> and e<sub>σ</sub> = x′ + iσy′ in the plane perpendicular to the NV axis:

$$
\Gamma_{\rm abs} = \frac{\gamma_{NV}^2}{2}\,e_\sigma^{T}N(-\omega)\,e_\sigma^{*},\qquad
\Gamma_{\rm em} = \frac{\gamma_{NV}^2}{2}\,e_\sigma^{\dagger}N(+\omega)\,e_\sigma,\qquad
\Gamma = \frac{\Gamma_{\rm abs}+\Gamma_{\rm em}}{2}\;\propto\;\coth\frac{\hbar\omega}{2k_BT} .
$$

`rate` in the output is this Γ in 1/s.

**5. The spin-wave law.** For the ferromagnet, the integral over q is dominated by the magnons on resonance,
ε(q<sub>ω</sub>) = ħω, and gives (Chatterjee *et al.*, Eq. (16))

$$
\frac{1}{T_1} \;\propto\; \omega\,\coth\!\Big(\frac{\hbar\omega}{2k_BT}\Big)\,e^{-2q_\omega d},\qquad q_\omega = \sqrt{\hbar\omega/\rho} .
$$

At 2 GHz, ħω = 8.27 μeV, so q<sub>ω</sub> = 0.371 nm⁻¹ and q<sub>ω</sub>a = 0.15: the band is still parabolic. The package
does not use this expansion: it integrates the exact kernel over the full LSWT structure factor, and the law is a
check.

**6. What the experiment records.** The NV is put in m<sub>s</sub> = 0 by a green laser pulse, left in the dark for a time
τ, and read out by its fluorescence. The population relaxes at a rate set by Γ; fitting the decay against τ gives
1/T₁. Comparing heights, frequencies (a field along the NV axis moves the two ESR lines,
f<sub>∓</sub> = D ∓ gμ<sub>B</sub>B/h) and temperatures maps out the magnons. A driven magnon gas with a chemical potential
(C. Du *et al.*, Science **357**, 195 (2017)) changes the thermal factor; see
`benchmarks/du2017_nv_chemical_potential`.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | `S = 0.5`, `bdg = true` | the NV rate uses the LSWT structure factor (BdG basis) |
| `[lattice]` | honeycomb preset with `a = 4.0`, `spins = [1, 1]` | the length unit is 1 Å (see `[units]`) |
| `[[interaction]]` | `J = -1.0`, `shell = 1` | ferromagnetic: Qinetic writes +J S·S |
| `[units]` | `energy_meV = 1.0`, `length_A = 1.0` | the lattice is written in Å; any unit works if `length_A` matches it |
| `[[experiment]] type = "nv"` | `heights_nm`, `frequencies_GHz` (lists), `T` in K | `B_T = 0.01` instead of frequencies gives the two ESR lines of an NV in that field |
| `linewidth`, `nq`, `ntheta` | magnon width as a fraction of hf; radial and angular q grid | heights and frequencies chosen so that q<sub>ω</sub>a ≤ 0.3 and q<sub>ω</sub>d ≲ 3 |

One `[[experiment]]` per temperature (4 K and 300 K here).

## ▶️ Run it

```bash
qkt check tutorials/12_nv_relaxometry/input.toml
qkt run tutorials/12_nv_relaxometry/input.toml -o results/tutorial_12      # about 10 s
python tutorials/12_nv_relaxometry/check.py results/tutorial_12
```

**What `qkt check` tells you:**

```
note       : zero modes at k = 0 (Goldstone or acoustic); k grids are shifted by half a step
magnons    : gap = 0.000713862, top of the band = 2.99929 (energy units of the input)
```

The ferromagnet is gapless (no field); the small "gap" is the first point of the shifted grid.

**What `experiment_1_nv.json` holds** (4 K; `rate[frequency][height]` in 1/s):

```
  heights_m (4,) = [2.e-09 3.e-09 4.e-09 5.e-09]
  frequencies_Hz (3,) = [2.e+09 3.e+09 4.e+09]
  rate (3, 4) = [[18093809.689864  8607449.268952  4094464.062507  1948205.694539]
 [12977039.607494  5221963.030588  2101852.686846   846286.813881]
 [ 9805305.762531  3426508.996862  1197880.853803   418975.108062]]
```

Rates of 10⁶–10⁷ s⁻¹ at 4 K: they fall with height (e<sup>−2q<sub>ω</sub>d</sup>) and with frequency (a larger q<sub>ω</sub>).
At 300 K (`experiment_2_nv.json`) every rate is 75 times larger.

**What to look at in `experiment_1_nv.png`:** log-log rate against height, one line per frequency; the lines bend
down faster for higher f.

![NV relaxation rate vs height, 4 K](../../docs/images/tutorial_12_experiment_1_nv.png)

## 🐍 The same from Python

```python
from qinetic.inputs import config
from qinetic.experiments import nv_relaxometry as NV

m = config.model_from_config(config.load("tutorials/12_nv_relaxometry/input.toml"))
lw = 0.005 * 6.62607015e-34 * 2e9 / 1.602176634e-22                  # 0.5 % of h f, in meV
r = NV.relaxation_rate(m, 2e-9, 2.0e9, 4.0, linewidth=lw)           # height (m), f (Hz), T (K)
print(r[1])      # {"absorption": 1.7884e7, "emission": 1.8318e7, "gamma": 1.8101e7}, 1/s; r[-1] is the same
print(NV.nv_frequencies(0.01))                                   # (2.5897e9, 3.1503e9) Hz at 10 mT
```

`absorption`/`emission` = e<sup>−ħω/k<sub>B</sub>T</sup>: detailed balance.

## 📏 Convergence and common mistakes

* **The q grid.** `nq` radial and `ntheta` angular points, refined around the resonant ring q<sub>ω</sub>. The input's
  `nq = 300`, `ntheta = 8` give 1.8094 × 10⁷ s⁻¹ at 2 nm, 2 GHz, 4 K; the Python call with its defaults
  (600 × 48) gives 1.8101 × 10⁷.
* **Linewidth.** A Lorentzian of full width `linewidth` × hf. It must be small compared with hf, but the grid must
  resolve it.
* **Below the gap there are no magnons.** With a field, a rate at hf below the gap is only the Lorentzian tail
  (exercise 3).
* **Units of the lattice.** `length_A` must match the numbers written in `[lattice]`; a mismatch rescales q<sub>ω</sub>d.

## 🧪 From the model to a real experiment

The temperature, frequency and height dependences are the paper's claim, and the package reproduces them within
1 %. The absolute rate depends on conventions (next section): the package rate is 4πn<sub>s</sub>a² times Eq. (16). In
a real sample, the NV depth below the diamond surface sets d, the field sets f, and an
in-plane magnetized film or an antiferromagnet needs its own LSWT model (exercise 4).

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | Eq. (16) |
|---|---|---|
| Γ(2 nm)/Γ(5 nm), 2 GHz | 9.287 | 9.279 (e^{−2q_ω d}) |
| Γ(300 K)/Γ(4 K) | 74.9964 | 74.9964 (coth) |
| Γ(4 GHz)/Γ(2 GHz), 2 nm | 0.5419 | 0.5406 |
| Γ / [ω coth e^{−2q_ω d}], 24 points | constant within 0.33 % | constant |
| qubit rate / Eq. (16) | 9.68 | 4π n_s a² = 9.67 |

The last line is the absolute value. The package rate is 4π n_s a² times Eq. (16) (n_s spins per area): a factor π
from C″ = δ in their Eq. (15) where −Im of the retarded correlator is πδ, and two factors 2 in the chain from Eq. (8)
to Eq. (16). The derivation is in `benchmarks/chatterjee2019_nv_relaxometry/README.md`. The functional form is the
paper's claim and agrees within 1 %; the remaining difference is the band curvature at q_ω a = 0.3.

```
Gamma(2 nm) / Gamma(5 nm), 2 GHz              9.28742      9.27882  ok   (exp(-2 q_w d))
Gamma(300 K) / Gamma(4 K), 2 GHz              74.9964      74.9964  ok   (coth(w/2T))
spread of Gamma / Eq. (16) form, 24 points  0.0033098            0  ok   (w coth(w/2T) exp(-2 q_w d))
absolute: qubit rate / Eq. (16)               9.67933       9.6736  ok   (= 4 pi n_s a^2, conventions: README)
```

## ✍️ Exercises

1. **The height filter.** Compute q<sub>ω</sub> at 2 GHz from step 5 and predict Γ(2 nm)/Γ(5 nm).
   <details><summary>Solution</summary>ħω = 8.2713 μeV, q<sub>ω</sub> = √(ħω/ρ) = 0.3713 nm⁻¹, and
   e<sup>2q<sub>ω</sub>(5 − 2 nm)</sup> = 9.2788. The run gives 18093809.69/1948205.69 = 9.287.</details>
2. **The thermal factor.** Predict Γ(300 K)/Γ(4 K) at 2 GHz.
   <details><summary>Solution</summary>coth(hf/2k<sub>B</sub>T) = 83.3505 at 4 K and 6250.99 at 300 K: ratio 74.9964.
   The run: 1.356971 × 10⁹ / 1.8093810 × 10⁷ = 74.9964. For hf ≪ k<sub>B</sub>T the factor is 2k<sub>B</sub>T/hf, linear in T.</details>
3. **A gap.** Add `[field] Bz = 0.01` (meV). Which frequencies still relax the NV?
   <details><summary>Solution</summary>0.01 meV = 2.418 GHz. At 2 GHz (below the gap) the rate at 2 nm, 4 K drops
   from 1.81 × 10⁷ to 2.96 × 10⁴ s⁻¹, 600 times less: only the Lorentzian tail of the magnon line. At 3 and 4 GHz
   it stays large (6.93 × 10⁶ and 8.42 × 10⁶ s⁻¹). <code>qkt check</code> now prints gap = 0.01.</details>
4. **An antiferromagnet.** `J = 1.0`, `spins = [1, -1]`, frequencies 10, 20, 40 GHz. How does the rate depend on f?
   <details><summary>Solution</summary>Rates at 2 nm, 4 K: 293.3, 1563.6, 5818.6 s⁻¹, far below the ferromagnet (the fields of the two sublattices nearly cancel). The band is now linear, ε = ħv q with ħv = 4.2426 meV Å (from the BdG spectrum at
   small q), so q<sub>ω</sub> = ħω/ħv grows as ω. The run follows ω⁴ coth(ħω/2k<sub>B</sub>T) e<sup>−2q<sub>ω</sub>d</sup>
   within 2 %: predicted Γ(20)/Γ(10) = 5.436 and Γ(40)/Γ(10) = 20.22 against 5.331 and 19.84 at 2 nm; 3.029 and 3.498
   against 3.014 and 3.485 at 5 nm. At 300 K (coth ≈ 2k<sub>B</sub>T/ħω) this becomes T ω³ e<sup>−2q<sub>ω</sub>d</sup>: 21972,
   116712, 428206 s⁻¹. The ω⁴ law is read off the run here, not derived: a good exercise is to derive it from
   steps 2–4 with the AFM structure factor.</details>
5. **A field along the NV axis.** Replace `frequencies_GHz` by `B_T = 0.01`.
   <details><summary>Solution</summary>The NV lines move to f<sub>∓</sub> = 2.5897 and 3.1503 GHz, and the rates at 2 nm,
   4 K are 1.475 × 10⁷ and 1.241 × 10⁷ s⁻¹: between the 2 and 3 GHz values of the default run, as they should.</details>

## 🔗 What comes next

* [Lesson 3.7](../13_nonlocal_and_spin_seebeck): magnons carry spin over micrometres into Pt contacts.
* [Lesson 1.6](../11_neutron_scattering): the same structure factor S(q, ω), seen by neutrons.
* [Lesson 3.11](../55_brillouin_light_scattering): magnons seen by light.

<!-- figures -->
## Expected figures

Your `results/` folder should contain the same figures (up to the colours of your matplotlib).

**`bands.png`**: magnon / quasiparticle bands along the high-symmetry path

![magnon / quasiparticle bands along the high-symmetry path](../../docs/images/tutorial_12_bands.png)

**`experiment_1_nv.png`**: virtual experiment 1 (nv)

![virtual experiment 1 (nv)](../../docs/images/tutorial_12_experiment_1_nv.png)

**`experiment_2_nv.png`**: virtual experiment 2 (nv)

![virtual experiment 2 (nv)](../../docs/images/tutorial_12_experiment_2_nv.png)
<!-- /figures -->
