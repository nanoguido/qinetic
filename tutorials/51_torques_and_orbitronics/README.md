# 51 · Spin-orbit torques, orbital Hall effect and orbital pumping

> **Lesson 4.13** · level 4, interactions and collisions · ⏱ 75 minutes · ⚡ electrons (+ 🧲 magnons in part 5)
> **Before:** [lesson 4.12](../50_finite_frequency) (finite-frequency responses) · **Next:** [lesson 4.14](../34_magnon_bec_josephson) (magnon BEC and Josephson effects)

## 🎯 What you will learn

* one linear-response formula for any operator (spin, orbital angular momentum, their currents) driven by an electric
  field, with a Boltzmann part (∝ τ) and an intrinsic part (τ⁰);
* why, in a Rashba ferromagnet, the Boltzmann part gives the **field-like** torque and the intrinsic part the
  **damping-like** torque, and the Edelstein effect as the Δ → 0 limit;
* the **orbital Hall effect**: an orbital current without spin-orbit coupling;
* how spin and orbital Hall angles decide the sign of an **orbital pumping** voltage (Nb vs Pt, Ni vs FeCoB);
* (parts 4–5) the orbital torque through L·S, and the torque carried by magnons through an insulator.

**Publications:** A. Manchon and S. Zhang, Phys. Rev. B **78**, 212405 (2008); H. Kurebayashi *et al.*, Nat.
Nanotech. **9**, 211 (2014); D. Go, D. Jo, C. Kim and H.-W. Lee, Phys. Rev. Lett. **121**, 086602 (2018); N. Keller
*et al.*, Nano Lett. **25**, 13462 (2025). Full list in the References section at the end.

## 📐 The physics, step by step

*Textbook background:* spin currents, spin Hall and Edelstein effects, spin pumping: S. Maekawa, S. O. Valenzuela,
E. Saitoh and T. Kimura (eds.), *Spin Current*, 2nd ed. (Oxford University Press, 2017), Chs. 8–10 and 19; a review
of spin-orbit torques: A. Manchon *et al.*, Rev. Mod. Phys. **91**, 035004 (2019), Secs. II–III. Definitions and
conventions: the docstring of `src/qinetic/engines/torques.py`.

**1. Linear response of any operator.** An electric field E adds H′ = −qE·r (q = −e for electrons). The density matrix
obeys dρ/dt + i[H, ρ] = −(ρ − ρ₀)<sub>diag</sub>/τ (intraband relaxation). To first order in E (ħ = 1, H<sub>a</sub> = ∂H/∂k<sub>a</sub>),
δ⟨A⟩ = Σ<sub>k</sub> Tr[Aρ₁] has two parts:

$$
\chi^{B}_A = -q\tau\sum_{\mathbf k,n}A_{nn}\,(\mathbf E\cdot\mathbf H)_{nn}\,f'(\varepsilon_n),\qquad
\chi^{I}_A = 2q\sum_{\mathbf k,n}f_n\sum_{m\neq n}\frac{\mathrm{Im}\big[A_{nm}(\mathbf E\cdot\mathbf H)_{mn}\big]}{(\varepsilon_n-\varepsilon_m)^2} .
$$

The **Boltzmann** (Drude) part is odd in τ; the **intrinsic** part is τ-independent, a Berry-curvature-like interband
term (Kurebayashi *et al.* 2014, Methods; Li *et al.* 2015, Eqs. (5)–(6)). With A = qH<sub>x</sub> it is the anomalous Hall
conductivity; with A a spin current ½{s<sub>z</sub>, v<sub>y</sub>} it is the intrinsic spin Hall conductivity (Sinova *et al.* 2004);
with an orbital current ½{L<sub>z</sub>, v<sub>y</sub>} the orbital Hall conductivity (Go *et al.* 2018, Eq. (2)). A constant
broadening Γ (Li *et al.* 2015) tends to both parts as Γ → 0.

**2. Spin-orbit torque.** The exchange coupling Δσ·m makes the electron spin precess, and the angular momentum per
area and time handed to the magnet is (Manchon and Zhang 2008)

$$
\mathbf T = -\Delta\,\mathbf m\times\delta\langle\boldsymbol\sigma\rangle = \tau_{FL}\,\mathbf m\times\mathbf e + \tau_{DL}\,\mathbf m\times(\mathbf e\times\mathbf m),\qquad \mathbf e = \hat z\times\hat{\mathbf E} .
$$

**3. The Rashba ferromagnet.** H = k²/2m + α(σ<sub>x</sub>k<sub>y</sub> − σ<sub>y</sub>k<sub>x</sub>) + Δσ<sub>z</sub>, with E along x. With b(k) = √(α²k² + Δ²) and
k<sub>±</sub> the two Fermi momenta (`TQ.rashba_closed_forms`):

$$
\delta\langle\sigma_y\rangle^{B} = \frac{e\tau\alpha}{4\pi}\sum_{s=\pm}s\,\frac{k_s^2}{b(k_s)}\ \ \text{(field-like)},\qquad
\delta\langle\sigma_x\rangle^{I} = -\frac{e\Delta}{4\pi\alpha}\Big[\frac{1}{b(k_+)} - \frac{1}{b(k_-)}\Big]\ \ \text{(damping-like)} .
$$

Limits: at Δ = 0 the first is the Edelstein spin density −eτmα/2π (Edelstein 1990); for Δ ≫ αk<sub>F</sub> the damping-like
torque Δδ⟨σ<sub>x</sub>⟩ → eαm/2π, independent of Δ (Kurebayashi *et al.* 2014). The same closed form with σ → L gives the
**orbital Edelstein** effect of the orbital Rashba model.

**4. Orbital Hall effect.** In the s + p cubic model of Go *et al.* (2018) the orbital texture of the bands lets an
orbital current ½{L<sub>z</sub>, v<sub>y</sub>} flow even without spin-orbit coupling. Spin-orbit coupling α<sub>so</sub>L·σ converts part of it
into a spin Hall current, of the same or opposite sign depending on the filling.

**5. Orbital pumping.** A precessing ferromagnet pumps a spin current j<sub>s</sub> (Tserkovnyak, Brataas and Bauer 2002) and
an orbital current j<sub>L</sub> = η<sub>L</sub>j<sub>s</sub> (η<sub>L</sub> ≈ 15 % for Ni, 5 % for Fe; Go *et al.* 2025). In the metal the inverse spin
and orbital Hall effects turn both into a voltage, with angles θ<sub>SH</sub> and θ<sub>OH</sub>. Nb has a small negative θ<sub>SH</sub> but a
positive orbital Hall response: with a strong converter (Ni) the orbital term wins and the voltage has the sign of Pt;
with a weak one (FeCoB) it has the sign of Nb's θ<sub>SH</sub>. This is the sign reversal Keller *et al.* observe. AMR
rectification is separated from pumping by its angular dependence (Keller *et al.*, Eq. (1); Harder, Gui and Hu 2016):

$$
V_S(\phi) = V_{\rm pump}\sin\phi + V^{\rm ST\text{-}FMR}_{\rm AMR}\cos\phi\sin2\phi + V^{\rm NL}_{\rm AMR}\sin2\phi .
$$

## 🧾 The input, line by line (`input.toml`)

A square-lattice Rashba ferromagnet as a fermion quadratic model (the lattice version of Section 3: mass 1/2t and
α = λ near the band bottom):

$$
H(\mathbf k) = -2t(\cos k_x + \cos k_y) + \lambda(\sigma_x\sin k_y - \sigma_y\sin k_x) + \Delta\sigma_z .
$$

| table | what it says | watch out |
|---|---|---|
| `[model]` | `statistics = "fermi"`, `mu = -2.5` | both spin-split bands occupied (band bottoms −4.5 and −3.5) |
| `[lattice]` | square, two orbitals on the same site: 0 = spin up, 1 = spin down | the "sites" are spin states |
| `[[onsite]]` | ε = ±0.5: the exchange Δσ<sub>z</sub>, Δ = 0.5 | — |
| first `[[hopping]]` | −t, t = 1, both spins | — |
| second `[[hopping]]` | ±0.15 spin-flip bonds: λ = 0.3 | a bond [i, j, n1, n2, re, im]: the imaginary part makes σ<sub>x</sub> sin k<sub>y</sub> |
| `[charges]` | charge [1, 1], spin [1, −1] (σ<sub>z</sub>) | — |

`check.py` adds the continuum models, the s + p model of Go *et al.*, and the bilayers of the pumping experiment.

## ▶️ Run it

```bash
qkt check tutorials/51_torques_and_orbitronics/input.toml
qkt bands tutorials/51_torques_and_orbitronics/input.toml -o results/tutorial_51
python tutorials/51_torques_and_orbitronics/check.py results/tutorial_51                  # ~1.5 minutes
python tutorials/51_torques_and_orbitronics/check_orbital_torque.py results/tutorial_51   # ~3 minutes
python tutorials/51_torques_and_orbitronics/check_magnon_torque.py results/tutorial_51    # ~8 minutes
```

**What `qkt check` tells you:**

```
species    : fermi, number conserving, charges ['charge', 'spin']
fermions   : mu = -2.5; energies measured from mu (bottom of the bands -2)
bands      : -2 to 7 from mu; mu crosses a band (metal)
chern      : +0, +0  (increasing energy)
```

**What `check.py` prints first** (the pumping stacks, before the table):

```
Go model: OHC peak 0.2218 (code units, a = 1) = 2.25e3 (hbar/2|e|)(Ohm cm)^-1 for a = 4.80 A; electrons per cell at E_F = -0.7 eV: 2.913 (paper: rho = 2.5 at about -0.7 eV; here rho = 2.5 at -0.896 eV)
theta_OH window from the sign pattern: 0.061 .. 0.191; used 0.108 (Nb and Pt)
  Nb(4)/Ni(3): V_pump = -0.003 uV, orbital share 0.081
  Nb(4)/Ni(6): V_pump = +0.120 uV, orbital share 0.125
  Nb(4)/Ni(10): V_pump = +0.136 uV, orbital share 0.145
  Pt(4)/Ni(6): V_pump = +0.498 uV, orbital share 0.125
```

The lattice model of `input.toml` gives `tau_FL/tau = 0.01642, tau_DL = 0.01338`: the field-like torque only from the
Boltzmann part, the damping-like only from the intrinsic part, as in the continuum.

![Rashba ferromagnet: field-like (Boltzmann) and damping-like (intrinsic) torques vs Fermi energy against the closed forms; orbital and spin Hall conductivities of the s+p cubic model vs Go et al.; pumping part of the symmetric voltage vs in-plane angle after removing the fitted AMR terms (Nb/Ni +, Nb/FeCoB −, Pt/Ni +); pumping voltage vs Ni thickness](../../docs/images/tutorial_51_torques_orbitronics.png)

## 🐍 The same from Python

```python
from qinetic.engines import torques as TQ

make = lambda m: TQ.rashba_lattice(t=1.0, lam=0.3, Delta=0.5, m=m)          # or TQ.from_quadratic(model)
g = TQ.bz_grid(make((0, 0, 1)), 300)
tq = TQ.spin_orbit_torque(make, (0, 0, 1), g, mu=-2.5, T=0.01, Delta=0.5)
print(TQ.torque_components(tq["boltzmann"], (0, 0, 1)))     # (0.016417541220488524, -1.296705664602228e-18)
print(TQ.torque_components(tq["intrinsic"], (0, 0, 1)))     # (5.394359613325994e-20, 0.013379251623602963)
```

Each `torque_components` returns (τ<sub>FL</sub>, τ<sub>DL</sub>). Orbital and spin Hall conductivities of any multi-orbital model,
2D or 3D, and the pumping experiment:

```python
m = TQ.go2018_sp_cubic(alpha_so=0.1)                                        # any BlochTable, 2D or 3D
L, S = TQ.p_orbital_operators(), TQ.spin_operators(4)
R = TQ.response(m, TQ.bz_grid(m, 60), {"OH": ("current", L[2], 1), "SH": ("current", S[2], 1)}, mus, 0.01, (1, 0, 0))

from qinetic.experiments import orbital_pumping as OP
hall = OP.load_hall_table("my_wannier_hall.dat")      # E, sigma_SH, sigma_OH in (hbar/e)(Ohm cm)^-1
nb = hall.metal("Nb", sigma=1.1e6, thickness=4e-9, lambda_s=5.9e-9, lambda_L=5e-9, orbital_efficiency=0.2)
sim = OP.simulate(OP.Stack(nb, ni, h_op=5.0, I_nl=1e-3), phis); OP.separate(sim)["decomposition"]
```

## 📏 Convergence and common mistakes

* **Fermi-surface grids.** The Boltzmann part lives on the Fermi line: the continuum checks use polar grids with
  12 000 radial points near k<sub>F</sub>; the lattice uses 300² (700² at low filling) and T = 0.01–0.02 to smooth f′.
* **Sign of the charge.** Electrons have q = −e. Go *et al.*'s Eq. (2) has the opposite overall sign: `check.py`
  multiplies by −1. Ratios and zero crossings do not depend on it.
* **Field-like vs damping-like.** Which part is which depends on the model and on m; use `torque_components`, not the
  raw spin density, and tilt m to see angular corrections.
* **Hall angle, not conductivity.** The pumping voltage needs θ = (2e/ħ)σ<sub>H</sub>/σ<sub>xx</sub> (`HallConductivities`), and a
  first-principles σ<sub>OH</sub> overestimates what reaches the contact (see the θ<sub>OH</sub> window below).

## 🧪 From the model to a material

The pumping part uses material inputs: Nb and Pt spin Hall angles and diffusion lengths from Morota *et al.* (2011),
η<sub>L</sub> from Go *et al.* (2025) (the Fe value for FeCoB); g<sub>r</sub>, damping, AMR, the conversion depth λ<sub>LF</sub> = 5 nm and the
rf drive are typical values, not fits. The one free parameter is the effective orbital Hall angle of the metal: the
observed sign pattern restricts it to 0.06–0.19, and `check.py` uses the geometric mean, 0.11. That is well below
bulk intrinsic estimates of O(1), which points to limited orbital transparency of the interface. For a real metal,
replace the model by a first-principles table with `load_hall_table`.

## 📊 Comparison with the publications (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| Rashba FM (α = 0.3, Δ = 0.5, E<sub>F</sub> = 2): Boltzmann δ⟨σ<sub>y</sub>⟩/τ | −0.0377531 | −0.037753 (Manchon & Zhang, Boltzmann limit) |
| intrinsic δ⟨σ<sub>x</sub>⟩ (damping-like) | −0.0277596 | −0.0277596 (interband closed form) |
| E<sub>F</sub> = 0.3, upper band empty: intrinsic δ⟨σ<sub>x</sub>⟩ | −0.0338855 | −0.0338859 |
| Δ = 4 ≫ αk<sub>F</sub>: torque / (eαm/2π) | 0.99689 | → 1 (Kurebayashi et al.) |
| Δ = 0: Edelstein δ⟨σ<sub>y</sub>⟩/τ | −0.0238732 | −emα/2π = −0.0238732 |
| intrinsic spin Hall conductivity × 8π/e | 1 | 1 (Sinova et al.) |
| orbital Rashba (L = 1): orbital Edelstein δ⟨L<sub>y</sub>⟩/τ | −0.0238732 | −0.0238732 |
| lattice (input.toml): Γ = 0.01 broadened / clean damping-like | 1.0008 | 1 + O(Γ²) (Li et al. 2015) |
| lattice at μ = −4.3 / continuum, τ<sub>DL</sub> and τ<sub>FL</sub> | 0.982, 0.982 | 1 (lattice corrections O(k<sub>F</sub>²a²)) |
| Go et al.: E<sub>F</sub> of the OHC maximum | −1.05 eV | −1.1 eV (Fig. 3(a)) |
| E<sub>F</sub> of the OHC / SHC sign changes | 0.47 / −0.27 eV | 0.45 / −0.22 eV |
| SHC(−1 eV) / OHC max; SHC(+0.3 eV) / OHC max | −0.276; 0.142 | −0.30; 0.124 |
| OHC(α<sub>so</sub> = 0)/OHC(0.1); \|SHC/OHC\| at −0.7 eV | 1.357; 0.198 | 1.27; 0.194 (Fig. 3(c)) |
| sign of V<sub>pump</sub>: Pt/Ni, Pt/FeCoB, Nb/FeCoB, Nb/Ni | +, +, −, + | +, +, −, + (Keller et al.) |
| angular fit of the total signal / each channel alone | 1 | 1 (exact: the analysis is linear) |
| V<sub>pump</sub> / (spin + orbital ISHE voltage at resonance) | 1.0018 | 1 (Lorentzian lineshape) |

<details><summary>Conventions and honest inputs</summary>

* Go et al.'s Eq. 2 differs from our intrinsic formula (electron charge −e) by an overall sign. `check.py`
  multiplies by −1; ratios and positions do not depend on this sign.
* The paper does not give the lattice constant. Matching their OHC maximum implies a = 4.8 Å.
* The paper puts ρ = 2.5 electrons per cell at E<sub>F</sub> ≈ −0.7 eV. In this model ρ = 2.5 falls at −0.90 eV, so we
  compare Fig. 3(c) at E<sub>F</sub> = −0.7 eV.
* For the pumping, the Nb and Pt data come from Morota et al. and η<sub>L</sub> from Go et al. 2025 (the Fe value is used for
  FeCoB). g<sub>r</sub>, damping, AMR, the conversion depth λ<sub>LF</sub> = 5 nm and the rf drive are typical values, not fits.
* The one free parameter is the effective orbital Hall angle of the metal. The observed sign pattern restricts it to
  0.06–0.19; we use the geometric mean, 0.11.
* The Ni-thickness curve is a prediction (V<sub>pump</sub> = 0 at t<sub>Ni</sub> = 2.9 nm, positive for 6–15 nm). It depends on
  λ<sub>LF</sub>, and Keller et al. do not report it.
</details>

## Part 4 · Orbital torque through L·S (`check_orbital_torque.py`, `qinetic.engines.orbital_torque`)

A p-orbital ferromagnet, H = ε(k) + α(L×k)<sub>z</sub> + Δσ·m + λL·σ. The field drives an orbital accumulation, L·S turns it
into spin, and the exchange turns the spin into a torque (Go and Lee 2020; Lee *et al.* 2021).

* λ = 0: no torque at all (H = H<sub>orb</sub> ⊗ 1 + 1 ⊗ Δσ·m, and the field acts only on the orbital factor). Small λ: torque =
  λ × the spin polarization of the orbital accumulation (closed form from the spinless orbital model). In the
  continuum it cancels, so the torque starts at λ².
* Large λ: the j = 1/2 doublet is the spin Rashba ferromagnet with α′ = 2α/3, Δ′ = −Δ/3 (the SOT closed forms).
  The orbital-to-spin conversion η<sub>LS</sub> = δ⟨S<sub>⊥</sub>⟩/δ⟨L<sub>⊥</sub>⟩ tends to the Landé ratio c<sub>S</sub>/c<sub>L</sub>:

$$
c_S = \frac{j(j+1) + s(s+1) - l(l+1)}{2j(j+1)},\qquad c_L = \frac{j(j+1) + l(l+1) - s(s+1)}{2j(j+1)}
$$

  (−1/4 for j = 1/2, +1/2 for j = 3/2 in the p shell), with the sign of ⟨L·S⟩ (Lee *et al.*, Nat. Commun. **12**, 6710
  (2021)).
* Bilayer: σ<sub>net</sub> = σ<sub>SH</sub>f<sub>s</sub> + C<sub>FM</sub>σ<sub>OH</sub>f<sub>L</sub>. With the Go *et al.* source (SHC/OHC = −0.28) the sign flips at C* = 0.37.

![Orbital torque vs λ; conversion and its Landé limits; doublet → Rashba FM; bilayer sign change](../../docs/images/tutorial_51_orbital_torque.png)

* **d shell.** The same model with L = 2 (real d orbitals, cubic 10Dq) has the Landé limits −1/6 (j = 3/2) and
  +1/4 (j = 5/2). In the Fe/Co/Ni-like fillings at λ = 70 meV the damping-like torques have one sign and grow
  Fe < Co < Ni (Ni/Fe ≈ 4.4), as Lee et al. (2021) find for the orbital torque. This is a minimal model, not a fit.
* **First order in λ, damping-like part.** Perturbation theory of the interband formula, evaluated on the
  spinless orbital model (`first_order_intrinsic`). It matches the full numerics to 10⁻⁶ and vanishes in the
  continuum. With a cubic crystal field the grid has spin-flip denominators of ~10⁻³, so the remainder (λ/x<sub>min</sub>)² is
  visible at λ = 10⁻⁴ (5 × 10⁻⁴); at λ = 10⁻⁶ the match is 10⁻⁹ and the remainder scales as λ².
* **Real d bands.** bcc Fe and fcc Ni from the spd Slater–Koster fit of Shi and Papaconstantopoulos, PRB 70, 205101
  (2004) (`engines.slater_koster`), plus ξL·S (ξ = 60 / 100 meV, inputs). Spin moments 2.29 / 0.54 μ<sub>B</sub> (their TB:
  2.21 / 0.56), orbital moments 0.070 / 0.050 μ<sub>B</sub>. The orbital-to-spin conversion η<sub>LS</sub> = χ(S<sub>x</sub>, L<sub>x</sub>)/χ(L<sub>x</sub>, L<sub>x</sub>) is
  positive in both and 4.7× larger in Ni (2.8× at equal ξ), as Lee et al. (2021) find for C<sub>FM</sub>.

![d-shell ferromagnets: damping-like torque and conversion vs λ](../../docs/images/tutorial_51_orbital_torque_d.png)

<details><summary>Output of check_orbital_torque.py (selected rows)</summary>

```
d-shell ferromagnets at lambda = 0.14 t (70 meV):
  FM   tau_DL       tau_FL/tau   eta_LS(I)  <L.S>_FS
  Fe  -1.4220e-02 +2.7293e-02 -0.0149   +0.0521
  Co  -3.4730e-02 +4.1797e-03 -0.0775   +0.2262
  Ni  -6.2103e-02 +3.3009e-03 -0.2198   +0.0678

bcc Fe / fcc Ni (Slater-Koster spd, xi = 60 / 100 meV), m = z, orbital field along x:
       m_spin   m_orb    <L.S>_FS  eta_LS = chi_SxLx / chi_LxLx
  Fe   2.288   0.070   +0.052    +0.0086
  Ni   0.533   0.050   +0.106    +0.0403

lambda = 40, j = 1/2: tau_DL / Rashba FM (alpha' = 2alpha/3, Delta' = -Delta/3)      0.999376        1  ok
  eta_LS (intrinsic), lambda = 40                                                   -0.249998    -0.25  ok   (c_S / c_L = -1/4)
lattice n = 3.0 (j = 1.5): eta_LS (intrinsic), lambda = 20                           0.499468      0.5  ok   (c_S/c_L = +0.50)
d shell, lambda = 20, n = 1.0 (j = 1.5): eta_LS (intrinsic)                         -0.166713 -0.166667  ok
d shell, lambda = 20, n = 5.5 (j = 2.5): eta_LS (intrinsic)                          0.249941     0.25  ok
SHC and OHC of opposite sign: torque sign changes at C_FM* > 0                  C_FM* = 0.367          ok
Fe, Co, Ni (lambda = 70 meV): damping-like torques of one sign, |tau| Fe < Co < Ni  Ni/Fe = 4.37       ok
Fe: spin moment without SOC (mu_B)                                                    2.28833     2.21  ok   (Shi & Papaconstantopoulos 2004 TB)
Ni: spin moment without SOC (mu_B)                                                   0.535987     0.56  ok
```
</details>

## Part 5 · Magnon spin-transfer torque (`check_magnon_torque.py`, `qinetic.experiments.magnon_torque`)

A spin Hall source injects spin through an insulating magnet (NiO) into NiFe, as in Wang *et al.*, Science **366**,
1125 (2019).

* Transmission: closed-form diffusive two-port with interface conductances (Cornelissen *et al.* 2016). It equals
  the drift-diffusion of `engines.accumulation`, tends to the spin-orbit torque when the spacer vanishes, and decays
  as e<sup>−d/λ<sub>m</sub></sup>.
* An FM spacer passes only p·m₁, so the torque goes as sin∠(m₁, m). An AFM spacer filters the transverse spin with λ<sub>⊥</sub>.
* Switching: the LLG–Slonczewski macrospin. In plane, j<sub>c0</sub> is the onset of precession and reversal comes a little
  later. Perpendicular: Lee *et al.*'s formula is the saddle-node of the fixed point.
* Material numbers are inputs. A torque through 25 nm NiO comparable to the direct one needs λ<sub>m</sub> ≳ 30 nm.

![Torque vs NiO thickness; FM/FM angular law; NiFe macrospin; critical current vs NiO thickness](../../docs/images/tutorial_51_magnon_torque.png)

* **Field-like torque.** β = −Im g/Re g (an input, |β| ≲ 0.1). In plane: α(B<sub>K</sub> + B<sub>d</sub>/2)/(1 − αβ), or a saddle at
  |β|B<sub>J</sub> ≈ B<sub>K</sub> when β < 0. Perpendicular: β lowers the threshold, evenly in its sign. β = 0 gives the results above.
* **NiO thickness.** Tunneling electron torque + magnon torque through a film whose Néel order follows finite-size
  scaling: a minimum near the ordering thickness, then a rise and the magnon decay. This is the qualitative picture
  of Wang et al. (decrease to about 10 nm, rise to 25 nm). The inputs are listed in `check_magnon_torque.py`.
  A uniform film rises too steeply (10–90 % within 1.3 nm). A real film is not uniform: averaging the local torque
  over a 3 nm thickness spread and a 10 % spread of T<sub>N</sub> (inputs) widens the rise to ~6 nm and moves the maximum from
  15.5 to ~19.5 nm, closer to the gradual rise Wang et al. report. Below ~3 nm the rough film has pinholes, so the
  torque there approaches the direct one.

![Torque vs NiO thickness; field-like torque and switching thresholds](../../docs/images/tutorial_51_magnon_torque_thickness.png)

<details><summary>Output of check_magnon_torque.py (selected lines)</summary>

```
source: mu_0 = 0.677 mV, G_N = 1.424e+13 S/m^2 at j_c = 1e6 A/cm^2; theta_eff without spacer 0.614 (direct contact 0.963)
  lambda_m =   10 nm: theta_eff(25 nm NiO) = 0.0487 = 0.079 x no spacer;  J_c0(NiFe 6 nm) = 1.50e+08 A/cm^2 (no spacer 1.19e+07)
  lambda_m =   20 nm: theta_eff(25 nm NiO) = 0.1246 = 0.203 x no spacer;  J_c0(NiFe 6 nm) = 5.86e+07 A/cm^2 (no spacer 1.19e+07)
  sigma_m = 1e+06 S/m: torque through 25 nm = 1/2 of no spacer (Wang et al.: comparable) needs lambda_m = 32.3 nm

NiO thickness, homogeneous vs inhomogeneous film (rise = 10-90 % of the increase after the minimum):
  sigma_d (nm)  sigma_TN   minimum (nm)  rise (nm)        maximum (nm)
         0.0     0.00         10.8    10.8- 12.1        15.5
         3.0     0.10          7.7     9.6- 15.8        19.5

closed-form J_d = drift-diffusion (solve_stack), d = 0-50 nm                  max rel. dev. 1.8e-15     ok
no spacer, transparent: J_d / theta j_c (1 - sech(t/lambda_s))                          1          1  ok   (spin-orbit torque limit)
thick spacer: decay length of J_d (nm)                                                 10         10  ok   (lambda_m (input 10 nm))
  source polarization at 60 deg from m_1: transmitted / aligned                       0.5        0.5  ok   (p . m_1)
in-plane NiFe: linear instability B_J / alpha (B_K + B_d/2)                      0.005005   0.005005  ok   (Sun 2000; Liu et al. 2011)
  macrospin: 0.8 j_c0 stays, 1.5 j_c0 reverses                           m.p = -1.000, +1.000     ok
perpendicular (B_K = 0.1 T, B_x = 10 mT): static threshold / Lee et al. formula     1.003          1  ok
```
</details>

## ✍️ Exercises

The answers come from the Python block (the lattice model of `input.toml`, 300² grid, μ = −2.5, T = 0.01), from the
closed forms `TQ.rashba_closed_forms`, and from `check_orbital_torque.py`.

**1. Reverse the magnet.** Compute the torques for m = −z. Do τ<sub>FL</sub> and τ<sub>DL</sub> change?

<details><summary>Solution</summary>

```
FL per tau (Boltzmann) (0.016417541220488524, -1.296705664602228e-18)
DL (intrinsic)         (5.394359613325994e-20, 0.013379251623602963)
m = -z: FL (0.016417541220488538, 2.1464435234454713e-17) DL (6.424472884461964e-20, 0.013379251623602963)
```

Each pair is (τ<sub>FL</sub>, τ<sub>DL</sub>). The coefficients are the same for m = ±z: the torque vectors m × e and m × (e × m) reverse
or not with m by themselves, so the coefficients are even in m. The Boltzmann part gives only τ<sub>FL</sub> and the intrinsic
part only τ<sub>DL</sub> (the other entries are 10⁻¹⁷ or smaller).
</details>

**2. Disorder broadening.** Replace the clean intrinsic formula by the constant-Γ one (`gamma=G`, T = 0) for
Γ = 0.01, 0.05, 0.1.

<details><summary>Solution</summary>

```
Gamma 0.01 DL broadened / clean 1.0008096482012023
Gamma 0.05 DL broadened / clean 0.9955723565376579
Gamma 0.1 DL broadened / clean 0.9794012001218098
```

The damping-like torque changes by 2 % at most up to Γ = 0.1: it is intrinsic, set by the band structure, not by the
scattering (Li *et al.* 2015). The field-like Boltzmann part, by contrast, scales as τ = 1/2Γ.
</details>

**3. The Edelstein effect is linear in α.** Evaluate the Δ = 0 closed form for α = 0.3 and 0.6 (E<sub>F</sub> = 2, m = ½).

<details><summary>Solution</summary>

```
Edelstein closed form alpha 0.3 -0.02387324146379823 -0.0238732414637843
Edelstein closed form alpha 0.6 -0.04774648292758173 -0.0477464829275686
```

The closed form (first number) equals −emα/2π (second) for both: the spin density per τ is linear in α and, as long
as both bands are occupied, independent of E<sub>F</sub> (Edelstein 1990).
</details>

**4. The Kurebayashi limit.** Evaluate the damping-like torque Δδ⟨σ<sub>x</sub>⟩ in units of eαm/2π for Δ = 0.5 … 8
(α = 0.1, E<sub>F</sub> = Δ + 1).

<details><summary>Solution</summary>

```
Delta 0.5 DL torque / (e alpha m / 2pi) 0.9433962264151053
Delta 1.0 DL torque / (e alpha m / 2pi) 0.9803921568623641
Delta 2.0 DL torque / (e alpha m / 2pi) 0.9925558312659843
Delta 4.0 DL torque / (e alpha m / 2pi) 0.9968847352024746
Delta 8.0 DL torque / (e alpha m / 2pi) 0.9985957247620194
```

It tends to 1: for Δ ≫ αk<sub>F</sub> the torque is eαm/2π, whatever the exchange (Kurebayashi *et al.* 2014). A larger
exchange does not make the damping-like torque larger.
</details>

**5. The sign of the orbital torque.** In `check_orbital_torque.py`, which sign does the orbital-to-spin conversion
η<sub>LS</sub> take at strong spin-orbit coupling for 0.5 and 3 electrons per site (p shell)?

<details><summary>Solution</summary>

```
lattice n = 0.5 (j = 0.5): eta_LS (intrinsic), lambda = 20                  -0.250007        -0.25  ok   (c_S/c_L = -0.25)
lattice n = 3.0 (j = 1.5): eta_LS (intrinsic), lambda = 20                   0.499468          0.5  ok   (c_S/c_L = +0.50)
```

Negative (−¼) when the Fermi level is in the j = ½ multiplet (less than half-filled shell, ⟨L·S⟩ < 0), positive (+½)
in the j = 3/2 multiplet (more than half filled, ⟨L·S⟩ > 0): the Landé ratios c<sub>S</sub>/c<sub>L</sub> of Part 4. The sign of the
orbital torque follows ⟨L·S⟩ at the Fermi level (Lee *et al.* 2021): positive for more than half-filled shells such
as the d shell of Ni.
</details>

## 🔗 What comes next

* [Lesson 4.14](../34_magnon_bec_josephson): magnon condensates and Josephson effects.
* [Lesson 4.10](../48_surface_interface_accumulation): the accumulation profiles behind the bilayer and spacer models.
* [Lesson 5.1](../45_first_principles_imports): import first-principles bands, then feed `load_hall_table`.
* Try next: tilt m in `spin_orbit_torque` to see angular corrections beyond the two lowest-order torques; give
  `NormalMetal` a Ru layer (weak SHE, strong OHE).

<details><summary>Known limitations</summary>

* **Magnon torque through NiO (Wang et al. 2019).** The thickness dependence is qualitative: a minimum near the
  ordering thickness, then a rise and the magnon decay. The NiO and interface parameters are inputs, not a fit, and
  the measured curve is not reproduced point by point.
* **Slater–Koster d bands.** Only bcc Fe and fcc Ni (Shi & Papaconstantopoulos 2004); Co is not included. The
  Fe < Co < Ni ordering of the d-shell model comes from the minimal model, not from Co bands.
* **Orbital torque models.** Minimal models (p and d shells, two-band bilayer); they give signs, trends and Landé
  limits, not material values.
</details>

## References

* A. Manchon and S. Zhang, PRB **78**, 212405 (2008); A. Manchon et al., RMP **91**, 035004 (2019)
* H. Kurebayashi et al., Nat. Nanotech. **9**, 211 (2014)
* H. Li, H. Gao, L. P. Zârbo, K. Výborný, X. Wang, I. Garate, F. Doğan, A. Čejchan, J. Sinova, T. Jungwirth and
  A. Manchon, PRB **91**, 134402 (2015)
* V. M. Edelstein, Solid State Commun. **73**, 233 (1990); J. Sinova et al., PRL **92**, 126603 (2004)
* D. Go, D. Jo, C. Kim and H.-W. Lee, PRL **121**, 086602 (2018)
* D. Go, K. Ando, A. Pezo, S. Blügel, A. Manchon and Y. Mokrousov, PRB **111**, L140409 (2025); S. Han, H.-W. Ko,
  J. H. Oh, H.-W. Lee, K.-J. Lee and K.-W. Kim, PRL **134**, 036305 (2025)
* N. Keller, A. Bose, N. Soya, E. Hauth, F. Kammerbauer, R. Gupta, H. Hayashi, H. Kashiki, G. Jakob, S. Krishnia,
  K. Ando and M. Kläui, Nano Lett. **25**, 13462 (2025)
* M. Morota et al., PRB **83**, 174405 (2011) (Nb, Pt); M. Harder, Y. Gui and C.-M. Hu, Phys. Rep. **661**, 1 (2016)
* D. Go and H.-W. Lee, PRR **2**, 013177 (2020); D. Lee, D. Go et al., Nat. Commun. **12**, 6710 (2021); Wang et al. (magnon torque), Science **366**, 1125 (2019);
  Y. P. Shi and D. A. Papaconstantopoulos, PRB **70**, 205101 (2004)
