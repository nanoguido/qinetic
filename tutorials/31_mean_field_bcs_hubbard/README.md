# 31 · Self-consistent mean field: BCS, Stoner and Néel

> **Lesson 4.15** · level 4, interactions and collisions · ⏱ 45 minutes · 🌀 interacting electrons
> **Before:** [lesson 4.14](../34_magnon_bec_josephson) (magnon BEC and Josephson effects) · **Next:** [lesson 4.16](../28_kitaev_chain_majoranas) (Kitaev chain and Majoranas)

## 🎯 What you will learn

* the first step beyond quadratic models: an on-site Hubbard U decoupled self-consistently;
* the three ordered states of one model: a BCS superconductor (U < 0), a Stoner ferromagnet and a Néel
  antiferromagnet (U > 0);
* the gap equation, T<sub>c</sub>, and the universal BCS ratio 2Δ(0)/T<sub>c</sub> = 3.528;
* how to find a transition from the linearized self-consistency (the Thouless/Stoner criterion);
* that the converged mean field is an ordinary Qinetic model, so every engine runs on it.

**Publications:** J. Bardeen, L. N. Cooper and J. R. Schrieffer, Phys. Rev. **108**, 1175 (1957); E. C. Stoner,
Proc. R. Soc. A **165**, 372 (1938); J. E. Hirsch, Phys. Rev. B **31**, 4403 (1985); D. R. Penn, Phys. Rev. **142**,
350 (1966).

## 📐 The physics, step by step

*Textbook background:* M. Tinkham, *Introduction to Superconductivity*, 2nd ed. (McGraw-Hill, 1996), Ch. 3 (BCS
theory, gap equation, T<sub>c</sub>, condensation energy); the derivations below are in the docstring of
`src/qinetic/models/meanfield.py`.

**1. The model.** The Hubbard model on the square lattice (t = 1):

$$
H = -t\sum_{\langle ij\rangle,s}\big(c^\dagger_{is}c_{js} + {\rm h.c.}\big) - \mu\sum_{i}n_i + U\sum_i n_{i\uparrow}n_{i\downarrow} .
$$

The last term is quartic: no quadratic engine can handle it directly.

**2. Mean-field decoupling.** Replace each product by its fluctuations around averages and keep the linear part
(Hartree–Fock–Bogoliubov, restricted to S<sup>z</sup>-conserving order):

$$
U n_\uparrow n_\downarrow \to U\langle n_\downarrow\rangle n_\uparrow + U\langle n_\uparrow\rangle n_\downarrow - U\langle n_\uparrow\rangle\langle n_\downarrow\rangle
+ U F\,c^\dagger_\uparrow c^\dagger_\downarrow + U F^* c_\downarrow c_\uparrow - U|F|^2,\qquad F = \langle c_\downarrow c_\uparrow\rangle .
$$

The result is quadratic again: on-site energies shifted by U⟨n<sub>−s</sub>⟩ and an s-wave `[[pairing]]` bond. The averages are
computed from that model on a k grid, put back, and the loop is repeated until nothing changes (with linear mixing
x ← (1 − a)x + a x<sub>out</sub>).

**3. U < 0: BCS.** The gap Δ = |U|⟨c<sub>↓</sub>c<sub>↑</sub>⟩ gives quasiparticles E<sub>k</sub> = √(ξ<sub>k</sub>² + Δ²) and the gap equation
(BCS 1957; Tinkham, Ch. 3)

$$
1 = |U|\,\frac1N\sum_{\mathbf k}\frac{\tanh(E_{\mathbf k}/2T)}{2E_{\mathbf k}} .
$$

In weak coupling, with a constant density of states, it gives

$$
\frac{2\Delta(0)}{k_BT_c} = 2\pi e^{-\gamma} = 3.528,\qquad
\Delta(T\to T_c) = \sqrt{\frac{8\pi^2}{7\zeta(3)}}\,k_BT_c\sqrt{1 - T/T_c} = 3.06\,k_BT_c\sqrt{1 - T/T_c} ,
$$

and a condensation energy −ρ(E<sub>F</sub>)Δ²/2 per site (Tinkham, Ch. 3). Here the "reduced" BCS Hamiltonian is used
(`hartree=False`): the Hartree shift is absorbed into μ.

**4. U > 0: Stoner ferromagnet.** The magnetization m = ⟨n<sub>↑</sub>⟩ − ⟨n<sub>↓</sub>⟩ shifts spin s by −sUm/2. A small m grows if
U times the spin susceptibility χ₀ exceeds one; at T = 0, χ₀ = ρ(E<sub>F</sub>) (density of states per spin and site):

$$
U_c\,\rho(E_F) = 1 \qquad\text{(Stoner criterion; Stoner 1938).}
$$

The square lattice has a van Hove peak at the band centre. Below half filling ρ rises towards it
(3ρ′² < ρρ″), the quartic Landau coefficient is negative, and the transition is **first order**: a ferromagnet
already coexists with the paramagnet just below U<sub>c</sub>.

**5. U > 0 at half filling: Néel.** On a two-site cell the staggered moment m gives Δ<sub>AF</sub> = Um/2, quasiparticles
E<sub>k</sub> = √(ε<sub>k</sub>² + Δ<sub>AF</sub>²), a single-particle gap Um, and the same form of gap equation,
1 = U (1/N) Σ<sub>k</sub> tanh(E<sub>k</sub>/2T)/(2E<sub>k</sub>) (Hirsch 1985; Penn 1966). Perfect nesting makes it order for any U > 0.

**6. Transitions without solving the ordered state.** Linearize the loop around the unordered solution: a small
order parameter φ comes back multiplied by λ = |U|χ<sub>pair</sub> (BCS) or Uχ<sub>spin</sub> (Stoner, Néel). The transition is
λ = 1 (the Thouless criterion, D. J. Thouless, Ann. Phys. **10**, 553 (1960)). `MF.critical_temperature` and
`MF.critical_coupling` do exactly this.

**7. The independent reference.** The square-lattice density of states per spin and site is known exactly,

$$
\rho(\varepsilon) = \frac{1}{2\pi^2 t}\,K\!\Big(1 - \frac{\varepsilon^2}{16t^2}\Big)
$$

(K the complete elliptic integral, parameter m = k²). `check.py` solves every equation above by one-dimensional
quadrature over ρ, with no k grid, and compares.

## 🧾 The input, line by line (`input.toml`)

| table | what it says | watch out |
|---|---|---|
| `[model]` | fermions, `mu = -1.0` (filling about 0.6 electrons per site, for the BCS part) | the Stoner and Néel parts fix the filling instead |
| `[lattice]` | square, one site, two orbitals at the same point: 0 = ↑, 1 = ↓ | each (↑, ↓) pair at one position is a Hubbard site |
| `[[hopping]]` | t = 1 on both spins | — |
| `[charges]` | `charge`, `sz = [0.5, -0.5]` | — |

The interaction itself (U, T, filling, mixing, k grid) is set at the top of `check.py` (there is no `[meanfield]`
table yet): U = −1.5 on a 240² grid for BCS; n = 0.7, T = 0.05 on a 200² grid for Stoner; U = 4 and 2 on a 120²
grid of the two-site cell for Néel.

## ▶️ Run it

```bash
qkt check tutorials/31_mean_field_bcs_hubbard/input.toml        # the kinetic part: a metal
python tutorials/31_mean_field_bcs_hubbard/check.py             # mean field + comparisons (~7 min)
```

**What `qkt check` tells you:** `bands : -3 to 5 from mu; mu crosses a band (metal)`: the kinetic part is a plain
metal with bandwidth 8t. The Chern numbers are `n/a` because the ↑ and ↓ bands coincide.

**What `check.py` prints** (first rows):

```
BCS U = -1.5: converged (89 iterations)                             error 9.4e-12               ok
Delta(0)                                                                0.0705026     0.070503  ok   (gap equation, lattice DOS)
T_c (linearized self-consistency)                                       0.0400106    0.0400106  ok   (1 = |U| int rho tanh(xi/2T)/2xi)
2 Delta(0) / T_c                                                           3.5242      3.52775  ok   (2 pi e^-gamma, BCS 1957)
2 Delta(0) / T_c, same from the lattice DOS                                3.5242      3.52422  ok   (the deviation is the lattice DOS)
Stoner U_c (n = 0.7, T = 0.05)                                            6.32098      6.32098  ok   (1/chi_0(T), DOS)
U = 0.99 U_c (paramagnet stable): ferromagnet coexists, m [410 it.]      0.381865     0.381865  ok   (first order: hysteresis)
Neel U = 4, T = 0: staggered m [64 it.]                                  0.690654     0.690654  ok   (1 = U int rho / 2E)
  single-particle gap at eps_k = 0                                        2.76262      2.76262  ok   (2 Delta_AF = U m)
```

The BCS solution converges in 89 iterations to Δ(0) = 0.0705, with T<sub>c</sub> = 0.0400; the ratio 3.5242 is the one
the exact lattice DOS gives (see the comparison below). The Stoner point is U<sub>c</sub> = 6.32 at n = 0.7, and just below
it a ferromagnet with m = 0.38 still exists: the transition is first order. The full run takes about 7 minutes.

**What to look at in the figure:** the mean-field points sit on the dashed curves from the exact DOS: Δ(T) of the
superconductor vanishing at T<sub>c</sub>, m(U) of the ferromagnet jumping at U<sub>c</sub> (first order), m(T) of the Néel state.

![Self-consistent mean field (points) against the gap equations from the lattice density of states (dashed): BCS gap Δ(T), Stoner magnetization m(U), Néel moment m(T).](../../docs/images/tutorial_31_mean_field.png)

## 🐍 The same from Python

```python
from qinetic import QKTGrid
from qinetic.inputs import config as C
from qinetic.models import meanfield as MF

kin = C.model_from_config(C.load("tutorials/31_mean_field_bcs_hubbard/input.toml"))
res = MF.solve(kin, U=-1.5, T=0.0, order="bcs", N=240, hartree=False, mixing=1.0)
print(res.delta, res.iterations)                          # [0.07050264] 80
Tc = MF.critical_temperature(kin, -1.5, "bcs", 0.01, 0.1, N=240, hartree=False)
g = QKTGrid(res.model, N=60)                              # the converged BdG model, in any engine
```

`res.model`, `res.delta`, `res.m`, `res.omega`, `res.iterations`, `res.error` hold the converged model, the order
parameters, the grand potential and the convergence. `order = "bcs" | "ferro" | "neel" | "para"` only seeds the
symmetry breaking: all channels (⟨n<sub>↑</sub>⟩, ⟨n<sub>↓</sub>⟩, ⟨c<sub>↓</sub>c<sub>↑</sub>⟩ per site) are iterated freely.
`MF.critical_coupling(kin, T, "ferro", U_lo, U_hi, N=..., filling=...)` finds U<sub>c</sub>.

## 📏 Convergence and common mistakes

* **The k grid must resolve Δ.** The gap equation is dominated by a shell of width Δ around the Fermi surface. With
  Δ = 0.07 t the 240² grid is needed; a smaller |U| needs a finer one.
* **Metals converge slowly.** Ω of the normal metal converges only as 1/N² (the Fermi surface is a kink); Ω of
  the gapped states converges exponentially.
* **Mixing.** The BCS map is monotone (mixing = 1 works); the magnetic ones can oscillate: use 0.5.
* **First-order transitions.** The Stoner point U<sub>c</sub> from the linearized loop is where the paramagnet becomes
  unstable, not where the ferromagnet appears: compare free energies (`res.free_energy`) to find the true transition.
* **Mean field is not exact.** In 2D the Néel state cannot order at T > 0 (Mermin–Wagner); T<sub>N</sub> here is the
  mean-field scale of moment formation.

## 🧪 From the model to a material

The BCS part is the textbook picture of conventional superconductors such as Al or Nb, where 2Δ(0)/k<sub>B</sub>T<sub>c</sub> is close
to 3.5 (Tinkham, Ch. 3). The Stoner criterion with first-principles densities of states explains why Fe, Co and Ni
are ferromagnets while most metals are not. The half-filled Hubbard model is the minimal model of the parent
compounds of the cuprates, where mean field gives the Néel state and the charge gap but overestimates T<sub>N</sub>. To use
the mean field on a real band structure, build the kinetic part from a Wannier model (lesson 5.1) with two orbitals
per site and call `MF.solve` on it.

## 📊 Comparison with the references (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| BCS, U = −1.5, μ = −1: Δ(0) | 0.0705026 | 0.0705030 (gap equation, lattice DOS) |
| T<sub>c</sub> | 0.0400106 | 0.0400106 |
| 2Δ(0)/T<sub>c</sub> | 3.5242 | 3.5278 (BCS); 3.5242 from the lattice DOS |
| 2Δ/T<sub>c</sub> from the lattice DOS, \|U\| = 2, 1.5, 1.2, 1 | 3.5123, 3.5242, 3.5272, 3.5277 | → 3.5278 |
| Δ(T)/Δ(0) at T/T<sub>c</sub> = 0.5, 0.8, 0.9 | 0.95681, 0.71085, 0.52617 | 0.95689, 0.71104, 0.52634 (universal BCS) |
| Δ(T) at T/T<sub>c</sub> = 0.5, 0.8, 0.9 | lattice-DOS gap equation within 2 × 10⁻⁶ | |
| condensation energy / (−ρ(E<sub>F</sub>)Δ²/2) | 1.0014 | 1 |
| Bogoliubov energies on the Fermi surface | ±Δ within 10⁻¹⁶ | ±Δ |
| Stoner, n = 0.7, T = 0.05: U<sub>c</sub> | 6.32098 | 1/χ₀(T) = 6.32098; U<sub>c</sub>ρ(E<sub>F</sub>) = 0.9981 |
| ferromagnet at 1.1 U<sub>c</sub>: m | 0.624716 | 0.624716 (Hartree, DOS) |
| ferromagnet at 0.99 U<sub>c</sub> (coexists with the paramagnet: first order) | 0.381865 | 0.381865 (Hartree, DOS) |
| Néel, U = 4, T = 0: m | 0.690654 | 0.690654; gap Um = 2.76262 |
| Néel, U = 2: T<sub>N</sub>; m(T<sub>N</sub>/2) | 0.205588; 0.360196 | 0.205588; 0.360196 |

**Residual deviations, explained.**
* 2Δ(0)/T<sub>c</sub> = 3.524 is 0.1 % below 3.528. The same number comes from the gap equation with the exact lattice DOS,
  and the deviation disappears as |U| → 0 (3.5277 at |U| = 1). It is a lattice-DOS effect of order (Δ/W)², not a
  k-grid error.
* Δ(T)/Δ(0) agrees with the universal curve to 0.03 %.
* U<sub>c</sub>ρ(E<sub>F</sub>) = 0.998: the check runs at T = 0.05, and χ₀(T) differs from ρ(E<sub>F</sub>) by the Sommerfeld term O(T²ρ″).

## ✍️ Exercises

The answers come from `MF.solve`, `MF.critical_temperature` and `MF.critical_coupling`, run as in the Python block.

**1. Stronger attraction.** Solve the BCS state at U = −2 (μ = −1) and find T<sub>c</sub>. Is the ratio closer to 3.528?

<details><summary>Solution</summary>

```
U -2.0 Delta0 0.2262976166673578 Tc 0.12886184207184842 2D/Tc 3.5122517733555743
```

Δ(0) triples (0.0705 → 0.226) and 2Δ/T<sub>c</sub> = 3.512 moves further from 3.528: the gap now samples a wider window
of the lattice DOS, which is not constant. The deviation grows as (Δ/W)², as in the comparison table (3.5123 at
|U| = 2).
</details>

**2. Half filling.** Set μ = 0 and U = −1.5. Why do Δ and the ratio change so much?

<details><summary>Solution</summary>

```
half filling U -1.5: Delta0 0.18923583912307052 Tc 0.10395062693045393 2D/Tc 3.6408792272061032
```

At μ = 0 the Fermi level sits on the van Hove singularity of the square lattice, where ρ(ε) diverges
logarithmically (Section 7). More states near E<sub>F</sub> give a larger gap (0.189 instead of 0.071 at μ = −1), and
the constant-DOS assumption behind 3.528 fails: 2Δ/T<sub>c</sub> = 3.64.
</details>

**3. From weak to strong coupling in the Néel state.** Solve the half-filled two-site cell at U = 4 and U = 8.

<details><summary>Solution</summary>

```
Neel U 4.0 m 0.6906539044064087 gap U m 2.762615617625635
Neel U 8.0 m 0.8927494626219622 gap U m 7.141995700975698
```

The staggered moment approaches 1 (full polarization) and the gap Um approaches U: the large-U limit is a Mott
insulator with one electron per site, where the charge gap is the cost U of double occupation. Mean field gets this
limit, but not the spin physics (the exchange 4t²/U sets T<sub>N</sub> at large U; mean field gives T<sub>N</sub> ∝ U instead).
</details>

**4. Stoner at lower filling.** Find U<sub>c</sub> at n = 0.5 and compare with n = 0.7 (T = 0.05).

<details><summary>Solution</summary>

```
Stoner filling 0.7 U_c 6.320984217114645
Stoner filling 0.5 U_c 8.02959532248288
```

U<sub>c</sub> grows from 6.32 to 8.03. At n = 0.5 the Fermi level is further from the van Hove peak at the band centre, so
ρ(E<sub>F</sub>) is smaller, and U<sub>c</sub> = 1/ρ(E<sub>F</sub>) larger. This is why ferromagnets favour a large density of states at E<sub>F</sub>
(the d bands of Fe, Co, Ni).
</details>

**5. Convergence.** Rerun the Python block with the default tolerance: how many iterations, and how does that compare
with the 89 of `check.py`?

<details><summary>Solution</summary>

```
U=-1.5 mu=-1: Delta [0.07050264] iterations 80 error 8.195753797846095e-11
```

80 iterations to an error of 8 × 10⁻¹¹ with the default `tol = 1e-10`; `check.py` asks for `tol = 1e-11` (error 9.4 × 10⁻¹²)
and needs 89: nine more iterations for one more digit, the linear convergence of a fixed-point map.
</details>

## 🔗 What comes next

* [Lesson 4.16](../28_kitaev_chain_majoranas): superconductors with a topological twist: p-wave pairing and
  Majoranas.
* [Lesson 4.17](../30_majorana_nanowire_josephson): Josephson junctions of BdG models.
* [Lesson 4.11](../49_bethe_salpeter_bound_states): RPA, the fluctuations around the mean field (Stoner and Néel
  instabilities from the susceptibility).
