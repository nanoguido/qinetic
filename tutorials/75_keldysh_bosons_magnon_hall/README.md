# 75 · Green's functions for magnons: thermal Hall and spin Nernst with broadening

> **Lesson 6.9** · level 6, beyond Boltzmann · ⏱ 60 minutes · 🔮 Green's functions
> **Before:** [lesson 6.8](../73_keldysh_second_order_photocurrents) (second-order photocurrents from Green's functions) · **Next:** this is the last lesson; back to the [index](../README.md)

## 🎯 What you will learn

* to write the retarded Green's function of Bogoliubov magnons, G<sup>R</sup>(ω) = (ωη − H − Σ)<sup>−1</sup>, with the metric η
  of the bosonic Bogoliubov problem;
* to compute the magnon thermal Hall conductivity κ<sub>xy</sub> and the spin Nernst coefficient α<sup>s</sup><sub>xy</sub> from it,
  magnetization correction included, and to recover the kinetic (Matsumoto–Murakami) result as the broadening goes to
  zero;
* where the kinetic and the Green's-function answers part: O(Γ²), 1 % at Γ/gap ≈ 0.05–0.13;
* to build one self-energy (Gilbert damping + impurities) whose on-shell part gives the lifetimes of lesson 4.7,
  whose spectral function gives the FMR and antiferromagnetic linewidths, and to use the same Σ in κ<sub>xy</sub>;
* what the kinetic theory leaves out: the damping-induced mixing of the α and β magnons, and why that part is still
  an open question here.

**Publications:** R. Matsumoto and S. Murakami, Phys. Rev. Lett. **106**, 197202 (2011) and Phys. Rev. B **84**,
184406 (2011) (magnon thermal Hall, Berry curvature); T. Qin, Q. Niu and J. Shi, Phys. Rev. Lett. **107**, 236601
(2011) (energy magnetization); L. Smrčka and P. Středa, J. Phys. C **10**, 2153 (1977) (transport coefficients from
Green's functions); A. Kamra, R. E. Troncoso, W. Belzig and A. Brataas, Phys. Rev. B **98**, 184402 (2018) (Gilbert
damping of two-sublattice magnets); S. Klingler et al., Appl. Phys. Lett. **110**, 092409 (2017) (Gilbert damping of
a YIG sphere).

## 📐 The physics, step by step

*Textbook background:* J. Rammer, *Quantum Field Theory of Non-equilibrium States* (Cambridge University Press,
2007), for the Keldysh functions; J. H. P. Colpa, Physica A **93**, 327 (1978), for the para-unitary diagonalization.

**1. Bogoliubov magnons and their Green's function.** Linear spin-wave theory gives a Hermitian bosonic
Bogoliubov–de Gennes matrix H(**k**) (lesson 1.2), diagonalized by a para-unitary T (Colpa 1978): T<sup>†</sup>HT = diag(E),
T<sup>†</sup>ηT = η, η = diag(1, …, −1, …). The equation of motion is iη∂<sub>t</sub>ψ = Hψ, and its retarded Green's function is

$$
G^R(\omega) = \bigl(\omega\,\eta - H - \Sigma^R(\omega)\bigr)^{-1}
= T\,\mathrm{diag}\!\left(\frac{s_n}{\omega - L_n + i0}\right)T^\dagger \quad(\Sigma = 0),
$$

with L<sub>n</sub> = s<sub>n</sub>E<sub>n</sub> the signed energies (particles s = +1 at +E, holes s = −1 at −E); the second form
follows from (ωη − E)<sub>nn</sub> = s<sub>n</sub>(ω − L<sub>n</sub>). Three self-energies (module text of `engines/keldysh_bosons.py`):

| Σ<sup>R</sup>(ω) | what it is | on-shell rate 1/τ<sub>n</sub> = 2Γ<sub>n</sub> |
|---|---|---|
| −iΓη | wide-band bath, the bosonic constant Γ | 2Γ for every mode |
| −iαω 𝟙 | Gilbert damping: the eigenproblem λ(η + iα)t = Ht | 2αE<sub>n</sub> t<sub>n</sub><sup>†</sup>t<sub>n</sub> (exchange enhanced: t<sup>†</sup>t = cosh 2θ) |
| Σ n V<sub>0</sub>² U G<sub>loc</sub>(ω) U<sup>†</sup> | site impurities in Born approximation | the golden rule of `lifetimes.Lifetimes` |

The on-shell rate is Γ<sub>n</sub> = −Im[s<sub>n</sub> t<sub>n</sub><sup>†</sup>Σ<sup>R</sup>(L<sub>n</sub>)t<sub>n</sub>], first order in Σ. For an antiferromagnet at k = 0 with
A<sub>0</sub> = H<sub>11</sub>(**k** = 0) the Gilbert rate is αA<sub>0</sub>, not αE<sub>0</sub>: the exchange enhancement of Kamra et al. (2018). The spectral
function is A(**k**, ω) = −2 Im tr[η G<sup>R</sup>]. With Gilbert damping A changes sign at ω = 0 (an ohmic bath gives
A ∝ ω), so the figure shows |A|.

**2. Linear response: Kubo–Bastin for bosons.** The thermal Hall current of magnons needs the Bose function and two
pieces: the Kubo current of the wave packets and the energy magnetization, which does not flow through the sample
(Qin, Niu and Shi 2011, Eq. (23): κ<sup>tr</sup> = κ<sup>Kubo</sup> + 2M<sub>Q</sub>/(T V)). In the Green's-function language the two combine
into a Wiedemann–Franz-type integral over the energy-resolved Hall conductivity σ(μ) (their Eq. (25), the
Smrčka–Středa form; Smrčka and Středa 1977):

$$
\kappa_{xy} = \frac{1}{T}\int d\mu\;\mu^2\left(-\frac{\partial n}{\partial\mu}\right)\bigl[\sigma_{xy}(\mu) - \sigma_{xy}(0)\bigr],
\qquad n(\mu) = \frac{1}{e^{\mu/T} - 1},
$$

with σ(μ) the Bastin (zero-temperature) Hall conductivity of the heat vertices at "Fermi level" μ (Crépieux and
Bruno, Phys. Rev. B **64**, 014416 (2001), Eq. (5), for the Bastin formula), times the Nambu factor ½. Three
differences from the fermion case of lesson 6.6:
* **the weight** μ²(−n′) = μ²/(4T sinh²(μ/2T)) is even in μ and finite at μ = 0;
* **the vacuum is subtracted:** σ(0) is the Hall conductivity of the filled hole sea (all L<sub>n</sub> < 0). It is a
  property of the vacuum and carries no heat, so σ(μ) − σ(0) enters;
* **spin Nernst** uses the spin current {Q, v}/2, Q = ηS<sup>z</sup>, and the weight μ(−n′) (p = 1 instead of 2).

For a constant Γ, σ(μ) has closed energy integrals (the J function of `engines/keldysh.py`); the μ integral runs on
Gauss–Legendre panels of width Γ. For a general Σ(ε) the route is the Bastin density s(ε) = dσ/dμ at μ = ε,
with G′ = −G(η − Σ′)G, integrated against Φ<sub>p</sub>(ε) = ∫dμ μ<sup>p</sup>(−n′)[θ(μ − ε) − θ(−ε)].

**3. The clean limit is the kinetic result.** As Γ → 0, s(ε) → Σ<sub>n</sub> δ(ε − L<sub>n</sub>)B<sub>n</sub> and the integral becomes

$$
\kappa_{xy} = -\frac{T}{V}\sum_{n\mathbf{k}} c_2\bigl(n(E_{n\mathbf{k}})\bigr)\,\Omega^{xy}_{n\mathbf{k}},
\qquad c_2(\rho) = \int_0^\rho \Bigl(\ln\frac{1+t}{t}\Bigr)^2 dt ,
$$

the Matsumoto–Murakami formula (PRL 106, 197202, Eq. (5); c<sub>q</sub> and its closed form in the text after their Eq. (4)),
with the Berry curvature of the para-unitary bands (`kinetic.linear_MM`). The spin Nernst coefficient has c<sub>1</sub>. This
is an identity band by band, holes included, and the first check of `check.py`. What the Green's function adds is
everything beyond Γ → 0: the broadening of the Berry curvature by Γ, and the off-shell (interband) parts of Σ.

**4. Where they part.** The Hall part of the Bastin formula has no O(Γ) term for a gapped magnet (no Fermi surface:
the Bose weight is smooth), so the deviation is O(Γ²) and set by Γ over the gap between the bands that carry the
curvature. This is measured below.

**5. The same Σ in transport, and what the kinetic theory keeps.** In the para-unitary basis Σ becomes T<sup>†</sup>ΣT.
Its diagonal holds the rates and level shifts: the kinetic theory keeps only those. A wide-band bath −iΓη is
diagonal. Gilbert damping and site impurities are not, for Bogoliubov magnons: T<sup>†</sup>T ≠ 1 couples the α and β modes
of the same **k** (the cosh 2θ of the exchange enhancement on the diagonal, sinh 2θ off it). `projection=
"quasiparticle"` keeps the diagonal; `"full"` keeps everything. Section 4 of `check.py` shows that the two give
very different κ<sub>xy</sub>, and that the difference does not go away when the damping is reduced.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[[magnet]]` kagome | the kagome ferromagnet of lesson 1.2 (Mook, Henk and Mertig 2014), T = 5 meV, κ<sub>xy</sub>, Γ = 1 … 0.03 meV | number conserving: η = 𝟙 |
| `[[magnet]]` afm_pt | the PT-symmetric Néel honeycomb antiferromagnet (`examples/afm_honeycomb.toml`), T = 0.5 J, spin Nernst | κ<sub>xy</sub> = 0 by PT; α<sup>s</sup> ≠ 0 |
| `[[magnet]]` afm_field | the same with B<sub>z</sub> = 0.2 J, κ<sub>xy</sub> | PT broken: a Bogoliubov magnet with a thermal Hall effect |
| `[gilbert]` | α = 0.02 on the AFM at k = 0, 4001 frequencies | the peak must be resolved: ±8αA<sub>0</sub> |
| `[fmr]` | α = 2.7 × 10⁻⁵ (Klingler et al. 2017, abstract), f = 2 … 20 GHz | the Kittel mode of a sphere, one band |
| `[self_energy]` | Born impurities (density 0.05 per cell, V<sub>0</sub> = 1 J, Gaussian width 0.25 J) + Gilbert α = 0.02, N = 24, panels of 0.01 J, T = 0.3 … 1.2 J | the panel width must stay below the narrowest linewidth |

## ▶️ Run it

```bash
python tutorials/75_keldysh_bosons_magnon_hall/check.py results/tutorial_75     # ~3 min on 12 cores (quick: ~14 s, one core)
```

**What the full run prints** (cluster, 12 cores; selected rows):

```
1. kagome: Keldysh kappa_xy (Gamma -> 0) / Matsumoto-Murakami                                      1            1  ok
1. kagome: kinetic local current alone / transport                                            0.8006               ok
2. kagome: Gamma/gap = 0.0169: Keldysh / kinetic - 1                                       -1.759e-04               ok
2. kagome: order of the deviation in Gamma (two smallest)                                    1.99578            2  ok
2. kagome: Gamma/gap where Keldysh and kinetic part by 1 %                                     0.128               ok
1. afm_pt: kinetic local current alone / transport                                           -4.4847               ok
1. afm_pt: |kappa_xy| / |alpha^s_xy| (PT symmetry)                                        9.1553e-16            0  ok
2. afm_pt: Gamma/gap where Keldysh and kinetic part by 1 %                                    0.0472               ok
1. afm_field: kinetic local current alone / transport                                         4.7154               ok
2. afm_field: Gamma/gap where Keldysh and kinetic part by 1 %                                 0.0868               ok
3. Neel AFM, k = 0, alpha = 0.02: half width of A(w) / (alpha A_0)                          0.999604            1  ok
3. YIG sphere (FMR): d(Delta f_HWHM)/df of the Keldysh spectral function                     2.7e-05      2.7e-05  ok
3. on-shell rates -2 Im Sigma (Born + Gilbert) / lifetimes.Lifetimes, max |ratio - 1|    2.22045e-15            0  ok
4. afm_field, T = 0.5: Keldysh, quasiparticle part of Sigma / kinetic - 1                 -4.213e-02               ok
4. afm_field, T = 0.5: Keldysh, full Sigma / kinetic - 1                                  -1.388e+00               ok
4. afm_field, T = 0.5: (full - kinetic) at Sigma / 4, over the same at Sigma                  0.9946               ok
4. afm_field, T = 0.5: (quasiparticle - kinetic) at Sigma / 4, over the same at Sigma         0.2693               ok
all checks pass
```

**What to look at in the figure:** (a) |Keldysh/kinetic − 1| against Γ/gap for the three magnets: straight lines of
slope 2 on the log–log scale. (b) The energy-resolved Hall conductivity σ(μ) of the AFM in a field, with the window
μ²(−n′) that picks it up at T = 0.5 J. (c) |A(**k**, ω)| along Γ–K–M–Γ with the Born + Gilbert self-energy: particle
bands at ω > 0, their hole images at ω < 0. (d) κ<sub>xy</sub>(T) of the AFM in a field: kinetic, Keldysh with the
quasiparticle part of Σ, and Keldysh with the full Σ (bare bubble), which has the opposite sign.

![Deviation against Gamma/gap; energy-resolved Hall conductivity; spectral function with Born + Gilbert; kappa_xy with the same self-energy](../../docs/images/tutorial_75_keldysh_bosons_magnon_hall.png)

## 🐍 The same from Python

```python
from qinetic.engines import keldysh_bosons as KB, impurity as IM
from qinetic.engines.kinetic import QKTGrid
g = QKTGrid(model, N=40)                                        # any LSWT model of the package (BdG or not)
KB.clean_transport(g, T=0.5, observable="heat")                  # Gamma -> 0: = kinetic.linear_MM
res = KB.transport_hall(g, 0.5, [0.1, 0.03], "heat", workers=4)   # wide-band bath; res["value"] per Gamma
KB.transport_hall(g, 0.5, [0.03], "spin")                        # spin Nernst alpha^s_xy

sigma = KB.SumSelfEnergy(KB.BornSelfEnergy(g, IM.site_impurities(model, 0.05, 1.0), 0.25, kind="analytic"),
                         KB.Gilbert(0.02, g.d))
KB.onshell_rates(g, sigma)                                       # 1/tau on the grid: = lifetimes.Lifetimes
A = KB.spectral_function(model.H(kpath), g.eta, omega, sigma)    # A(k, w) = -2 Im tr[eta G^R]
KB.transport_hall_sigma(g, 0.5, sigma, "heat", width=0.01, projection="quasiparticle")["value"]
```

Every k-sum runs on `parallel.pmap` (`workers=`); the chunks are summed in a fixed order, so 1 and N workers give
the same bits (`tests/test_keldysh_bosons.py`).

## 📏 Convergence and common mistakes

* **Subtract the vacuum.** σ(0) ≠ 0 in general for a Bogoliubov magnet (the hole bands are filled). Without the
  subtraction a T-linear term 2π²Tσ(0)/3 appears. In the three models here it is small (10⁻⁶–10⁻⁷ of κ<sub>xy</sub>)
  because the hole sea carries almost no net curvature; do not rely on that.
* **Panels narrower than Γ.** The μ grid must resolve Lorentzians of half width Γ: panels of width Γ (constant Γ) or
  below the smallest linewidth (Σ(ε); 0.01 J here against rates ≥ 0.1 J). The tail runs to 60T.
* **Born: use `kind="analytic"` in transport.** The on-shell kernel (Gaussian, cut at 5 widths) is what
  `lifetimes` uses and gives the rates; transport needs a Σ<sup>R</sup> analytic in the upper half plane, so the analytic
  kind adds the Kramers–Kronig level shift (Faddeeva function). Their rates agree to 8 × 10⁻⁷, the cutoff.
* **Spectral function sign.** With Gilbert damping A(ω) < 0 for ω < 0; only the peaks at the poles are positive.
* **The full Σ of a Bogoliubov magnet is not yet a prediction** (section 4, exercise 4): it needs the vertex
  corrections that belong to the same Σ.
* **Units:** κ<sub>xy</sub> in k<sub>B</sub>²/ħ per unit area of the model (times the cell area: `responses.linear`); energies in
  the units of the model (meV for kagome, J for the AFM).

## 🧪 From the model to a material

Any LSWT model of the package goes in: `KB.transport_hall` needs only the QKTGrid. For a material, choose Γ from a
measured linewidth: the YIG check of section 3 shows that a Gilbert Σ with α = 2.7 × 10⁻⁵ gives back the
Δf = αf linewidth of Klingler et al. (this is a consistency check of the spectral function, with their α as input).
For an antiferromagnet remember the exchange enhancement: the k = 0 linewidth is αA<sub>0</sub> ≈ 4αE<sub>0</sub> in the honeycomb
model here. Knobs worth turning: B<sub>z</sub> (PT breaking), the impurity density, and `projection`.

## 📊 Comparison with the publication (`check.py`)

| quantity | Qinetic | reference | source |
|---|---|---|---|
| κ<sub>xy</sub> (Γ → 0) / Matsumoto–Murakami, kagome FM, N = 40 | 1 (−0.035183902 both) | 1 | MM PRL 106, 197202, Eq. (5) |
| κ<sub>xy</sub> (Γ → 0) / `responses.linear`, AFM + field | 1 (0.0012857361 both) | 1 | kinetic theory with magnetization (QNS Eq. (23)) |
| α<sup>s</sup><sub>xy</sub> (Γ → 0) / kinetic, PT AFM | 1 (−0.0023684697 both) | 1 | Zyuzin and Kovalev 2016; `linear_MM` |
| κ<sub>xy</sub>/α<sup>s</sup> in the PT AFM | 9.2 × 10⁻¹⁶ | 0 | PT symmetry |
| local current alone / transport | 0.80 (kagome), 4.72 (AFM + field), −4.48 (PT AFM, spin) | — | the rest is the magnetization (QNS) |
| order of the deviation in Γ | 1.996, 1.937, 2.007 | 2 | section 4 above |
| Γ/gap at 1 % | 0.128 (kagome), 0.087 (AFM + field), 0.047 (PT AFM, spin) | — | this work |
| AFM k = 0 half width / (αA<sub>0</sub>), α = 0.02 | 0.9996 | 1 | Kamra et al. 2018 |
| FMR: dΔf<sub>HWHM</sub>/df, YIG sphere | 2.7 × 10⁻⁵ | 2.7(5) × 10⁻⁵ | Klingler et al. 2017 (abstract) |
| on-shell −2 Im Σ / `Lifetimes` (Born + Gilbert) | 1 ± 2.2 × 10⁻¹⁵ | 1 | golden rule |

The Γ sweep (Keldysh/kinetic − 1):

| Γ/gap | kagome (gap 1.772 meV) | Γ/gap | PT AFM, α<sup>s</sup> (gap 1.562 J) | AFM + field, κ<sub>xy</sub> |
|---|---|---|---|---|
| 0.564 | −1.38 × 10⁻¹ | 0.192 | +1.72 × 10⁻¹ | +5.43 × 10⁻³ |
| 0.169 | −1.69 × 10⁻² | 0.064 | +1.89 × 10⁻² | +3.82 × 10⁻³ |
| 0.0564 | −1.94 × 10⁻³ | 0.0192 | +1.67 × 10⁻³ | +4.57 × 10⁻⁴ |
| 0.0169 | −1.76 × 10⁻⁴ | 0.0064 | +1.84 × 10⁻⁴ | +5.44 × 10⁻⁵ |

Thanks to the authors of the cited works for formulas stated clearly enough to be checked to rounding.

## ✍️ Exercises

The answers come from `check.py` (full `input.toml`) and its diagnostic runs, on the cluster.

**1. The order of the deviation.** From the Γ sweep above, estimate the exponent of |Keldysh/kinetic − 1| ∝ Γ<sup>p</sup>
for each magnet, and the Γ/gap at which the two part by 1 %. Why is there no linear term?

<details><summary>Solution</summary>

From the two smallest Γ: p = 1.996 (kagome), 2.007 (PT AFM), 1.937 (AFM + field); 1 % at Γ/gap = 0.128, 0.047, 0.087.
A linear term would need a Fermi surface: the fermionic Bastin formula has an O(Γ) Fermi-surface term in a metal
(lesson 6.6). For bosons the weight μ²(−n′) is smooth and the magnet is gapped, so the first correction is the
broadening of the Berry curvature, O(Γ²). The coefficient is model dependent: the AFM + field deviates by only 5 × 10⁻³ at Γ/gap = 0.19, the PT AFM by
17 %.
</details>

**2. The magnetization correction.** For each magnet, how much of the transport coefficient is the local (Kubo)
current?

<details><summary>Solution</summary>

```
kagome:    local / transport = 0.8006
afm_pt:    local / transport = -4.4847   (spin Nernst)
afm_field: local / transport = 4.7154
```

In the ferromagnet the magnetization correction is 20 %; in the antiferromagnet it is larger than the result and of
the opposite sign. The Smrčka–Středa form of the Green's function gives the transport coefficient directly, with no
separate magnetization term: it is the Wiedemann–Franz-type integral of Qin, Niu and Shi (Eq. (25)).
</details>

**3. Linewidths.** The Gilbert Σ = −iαω gives a Lorentzian of half width αω<sub>0</sub> for a ferromagnetic Kittel mode. Compute
Δf<sub>HWHM</sub> of the YIG sphere at 2, 5, 10, 15, 20 GHz for α = 2.7 × 10⁻⁵, and the k = 0 half width of the Néel AFM at
α = 0.02 in units of αE<sub>0</sub>.

<details><summary>Solution</summary>

```
FMR: Delta f (HWHM) = [0.054, 0.135, 0.27, 0.405, 0.54] MHz at f = [2.0, 5.0, 10.0, 15.0, 20.0] GHz
AFM, k = 0: half width / (alpha A_0) = 0.999604,  A_0 / E_0 = 3.969
```

The slope 2.7 × 10⁻⁵ is the α of Klingler et al. by construction: the check is that the spectral function of the
Gilbert Σ has the Δf = αf form they fit. In the antiferromagnet the half width is αA<sub>0</sub>, four times αE<sub>0</sub>: the
damping acts on both sublattice amplitudes of the squeezed mode, whose norm t<sup>†</sup>t = A<sub>0</sub>/E<sub>0</sub> is large (Kamra et al.).
</details>

**4. The same Σ in transport.** With Born impurities + Gilbert (1/τ = 0.21 – 0.43 J), compute κ<sub>xy</sub> of the AFM in a
field at T = 0.5 J with the quasiparticle part of Σ and with the full Σ, and repeat with both damping strengths
divided by 4.

<details><summary>Solution</summary>

```
T = 0.5: kinetic 0.0012857, quasiparticle Sigma 0.0012316 (-4.2 %), full Sigma -0.00049823 (-1.388 relative)
(full - kinetic) at Sigma / 4, over the same at Sigma: 0.9946
(quasiparticle - kinetic) at Sigma / 4, over the same at Sigma: 0.2693   (PT AFM, spin Nernst: 0.9818 and 0.2681)
```

The quasiparticle part moves κ<sub>xy</sub> by a few per cent, and the shift goes to zero with Σ, linearly (0.27 ≈ 1/4),
not as Γ² like the constant-Γ sweep; presumably the level shifts (the Kramers–Kronig real part of the Born Σ)
and the rates that vary across the bands, which a constant Γ does not have.

The full Σ changes the sign, and the change does not shrink when the damping is divided by 4. A likely reading
(not proven here): the α–β mixing gives left and right eigenvectors that differ by O(α), and an intraband ~1/α
factor lifts that to O(1). In a number-conserving ferromagnet (kagome, η = 𝟙) the same Gilbert Σ gives −1.06 % at
α = 0.02 (N = 16, T = 5 meV), as expected. The kinetic theory has no such term. Whether it survives the vertex corrections
that come with the same Σ (impurity ladder, bath vertex) is an open question; until it is settled, the
quasiparticle number is the one to compare with the kinetic theory.
</details>

## 🔗 What comes next

This is the last lesson of the course. From here:
* [Lesson 6.6](../72_keldysh_kubo_bastin_streda): Kubo–Bastin and Kubo–Středa for electrons, with the Born ladder.
* [Lesson 6.8](../73_keldysh_second_order_photocurrents): second-order responses from Green's functions.
* `docs/verification_keldysh.md`: which kinetic routine each Green's-function calculation checks, and what is pending
  (second order in ∇T, the bosonic ladder).
* The [index](../README.md): every lesson, by level.
