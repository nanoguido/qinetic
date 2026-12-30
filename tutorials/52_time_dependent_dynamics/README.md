# 52 · Time-dependent dynamics

**Goal:** follow distributions and currents in real time after a pulse. Four cases: relaxation towards equilibrium,
pump-probe temperature dynamics, magnons after a pump, and photocurrents in a light pulse. Each one is checked
against a static or frequency-domain result that Qinetic already has.

**Physics.**
* **Relaxation and Kubo.** Every linearized collision operator of the package can be written as
  W dφ/dt = −Cφ + b F(t), with C symmetric and positive semidefinite. Its eigenmodes relax at rates λ ≥ 0. The zero
  modes are the conserved quantities: particle number, crystal momentum of normal processes, energy, S^z. Entropy
  production φᵀCφ is never negative (H theorem). The Fourier transform of the impulse response is the AC response,
  and its ω → 0 limit is the DC Boltzmann solution.
* **Coherent dynamics.** The linearized density matrix of `ac_response` (Drude, interband and Hall parts) is
  integrated in time for any field. The current divided by the field, both Fourier transformed, gives σ(ω) again.
* **Pump-probe.** In the two-temperature model the electron–lattice power is
  P = 2πN_F ∫dΩ α²F Ω² [n(Ω,T_e) − n(Ω,T_l)]. At high T this gives G = πN_F λ⟨ω²⟩ and Allen's rate
  dT_e/dt = −(3λ⟨ω²⟩/πT_e)(T_e − T_l). The microscopic version starts from the electron–phonon processes
  themselves. For the Holstein model the linear coupling is G = Σ_p P_p ω_p²/T². The nonlinear Boltzmann equation
  with fast electron–electron thermalization reduces to the two-temperature model. The three-temperature model adds
  spins (Beaurepaire 1996). The M3TM adds the magnetization rate dm/dt = R m (T_l/T_C)[1 − m coth(m T_C/T_e)]
  (Koopmans 2010).
* **Magnons after a pump.** Four-magnon scattering conserves the number of magnons. A pumped population therefore
  thermalizes to a Bose distribution with a chemical potential μ, fixed by the conserved number and energy. Phonons
  cool the magnons at fixed number, which pushes μ up towards the band bottom (Demokritov 2006). Gilbert damping
  finally removes magnons. When the other processes are fast, μ relaxes at Γ_μ = Σ w 2αE / Σ w. In the
  antiferromagnet, the 2–2 processes conserve the α and β numbers separately; the 1–3 processes conserve only S^z.
* **Photocurrents in a pulse.** Each k point of a tight-binding crystal follows the optical Bloch equations in the
  velocity gauge. For a pulse with envelope e^{−t²/2τ²}, Fermi's golden rule gives two predictions with the pulse
  spectrum as the delta function (a Gaussian of width 1/(√2 τ)). The injection current left after the pulse is
  η E₀²√π τ. The charge displaced by the shift current is 2σ E₀²√π τ.

**References:**
* P. Résibois and M. De Leener, *Classical Kinetic Theory of Fluids* (1977); J. M. Ziman, *Electrons and Phonons*
  (1960), Ch. 7: eigenmodes and conservation laws of the linearized collision operator
* S. I. Anisimov, B. L. Kapeliovich and T. L. Perel'man, Sov. Phys. JETP **39**, 375 (1974): two-temperature model
* M. I. Kaganov, I. M. Lifshitz and L. V. Tanatarov, Sov. Phys. JETP **4**, 173 (1957); P. B. Allen, PRL **59**, 1460
  (1987): electron–phonon energy transfer, G = πN_F λ⟨ω²⟩
* B. Y. Mueller and B. Rethfeld, PRB **87**, 035139 (2013): thermalization in the relaxation-time approximation
* E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL **76**, 4250 (1996): three-temperature model
* B. Koopmans et al., Nat. Mater. **9**, 259 (2010): microscopic three-temperature model
* S. O. Demokritov et al., Nature **443**, 430 (2006); L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine
  and B. J. van Wees, PRB **94**, 014412 (2016): magnon chemical potential
* J. E. Sipe and A. I. Shkrebtii, PRB **61**, 5337 (2000): shift and injection currents

## Run

```bash
qkt check tutorials/52_time_dependent_dynamics/input.toml
python tutorials/52_time_dependent_dynamics/check.py results/tutorial_52     # ~8 min on 12 cores
```

## Input

`input.toml` holds the honeycomb metal of the first section (`qkt check` reads it) and one table per section that
`check.py` reads: grids, temperatures, rates, the Holstein coupling, the magnon pump and the light pulses. From
Python:

```python
from qinetic.engines import lifetimes as LT, time_dependent as TD
life = LT.Lifetimes(st, {"normal": LT.NormalProcesses(0.5, T), "R": LT.ConstantRate(0.05)}, T=T)
lb = TD.LinearBoltzmann.from_lifetimes(life)          # also from_interspecies, from_phonons
b, o = TD.LinearBoltzmann.lifetimes_vectors(life, "charge")
lb.rates, lb.zero_modes()                             # relaxation rates, conserved quantities
lb.signal(o[0], b[0], t, "delta")                     # impulse response (also 'step', 'gaussian')
lb.ac(o[0], b[0], omegas); lb.dc(o[0], b[0])          # sigma(omega), its DC limit

nb = TD.NonlinearBoltzmann(E, s, m)                   # nonlinear: occupations of all species
nb.add(TD.four_magnon_processes(fm, st, balance_T=T)) # or interspecies_processes(coll, iA, iB)
nb.add(TD.BathRelaxation(idx, E, 2 * alpha * E, T))   # Gilbert damping; TD.Thermalizer(...) for e-e
n = nb.evolve(n0, t); TD.thermal_fit(E, n[-1], 1.0)   # (T, mu) of the end state

TD.two_temperature(t, Ce, Cl, G=G); TD.three_temperature(...); TD.m3tm(...)
TD.second_order_pulse(table, t, E0, omega, tau)       # optical Bloch: shift and injection currents
```

Conventions: ħ = k_B = 1; X(ω) = ∫X(t)e^{iωt}dt (fields e^{−iωt}, as `ac_response`); currents per unit area.
On a k grid the energy delta function of the golden rule has a finite width. The nonlinear dynamics then conserves
energy only up to that width. `balance_T` makes the Bose distribution at a reference temperature exactly stationary;
check the energy drift for your grid.

![Impulse response and its Fourier transform; hot electrons and Holstein phonons, microscopic vs two-temperature model; three-temperature model and M3TM; magnon thermalization with and without phonons; chemical-potential relaxation by Gilbert damping; shift and injection currents in a light pulse](../../docs/images/tutorial_52_time_dependent_dynamics.png)

(a) Impulse response of the electron current (Callaway normal processes + a resistive rate). Inset: its Fourier
transform (points) on top of χ(ω) from the eigenmodes (gray). (b) Hot electrons (T_e0 = 0.3) and Holstein phonons
(T_l0 = 0.1). Lines: the nonlinear Boltzmann equation for two electron–electron thermalization rates. Gray: the
two-temperature model with the power of the same processes. (c) Three-temperature model and M3TM magnetization,
reduced units. (d) Magnons after a pump: four-magnon processes alone conserve N and E (dotted). With phonons the
magnons cool to the lattice temperature at fixed number, and μ grows. (e) Gilbert damping removes magnons:
μ(t) decays at Γ_μ (gray). (f) Second-order currents in a pulse. The shift current flows only during the pulse (it also oscillates at 2ω). The
injection current builds up and stays (it has no relaxation here).

**Nonlinear thermalization** (`check_nonlinear.py`, about 1.5 minutes on 12 cores). In the antiferromagnet, 2–2
scattering conserves N_α and N_β, so a pumped population reaches a Bose–Einstein state with two chemical potentials.
The slower 1–3 processes leave only S^z, giving μ_β = −μ_α. For phonons, normal processes conserve crystal momentum, so
the population first becomes a drifting Planck distribution; umklapp processes then remove the drift at the rate
⟨q C_U q⟩/⟨q W q⟩ (Callaway 1959; Guyer–Krumhansl 1966; Cepellotti et al., Nat. Commun. 6, 6400 (2015)). Linearized,
both equal the existing collision operators to 1e-15; the H theorem holds at every step.

![nonlinear dynamics](../../docs/images/tutorial_52_nonlinear_dynamics.png)

**Real ferromagnets** (`check_3tm_materials.py`). Koopmans' M3TM with literature parameters: Ni and Co demagnetize
in ~0.1 ps and recover (type I); Gd falls in two steps, ~2 ps then ~20 ps (type II).
* Ni at 480 K (Roth et al., PRX 2, 021006 (2012)): with temperature-dependent C_e and g_ep (Lin, Zhigilei and Celli,
  PRB 77, 075133 (2008)) and Roth's a_sf = 0.08, a fast step is followed by a slow one to a minimum near 4 ps;
  at 300 K the same inputs give one step. Koopmans' constant inputs give one step at both temperatures.
* Beaurepaire's 3TM with the paper's parameters (T_e max 675 K): the measured ~2 ps minimum lies between a constant
  C_s = 2e5 J m⁻³K⁻¹ (1.0 ps) and the Weiss spin heat capacity of the Ni atoms (3.8 ps). The paper takes C_s(T_s)
  from the measured specific heat without tabulating it; 2 ps needs a constant C_s ≈ 5e5 J m⁻³K⁻¹.

![real ferromagnets](../../docs/images/tutorial_52_3tm_materials.png)

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| electrons: ω → 0 of the real-time solution | 1.33982 | static Boltzmann conductivity 1.33982 |
| FT of the impulse response − χ(ω) | 4 × 10⁻⁸ | 0 (Kubo) |
| normal processes alone: zero modes | 2 (k_x, k_y) | 2 (Callaway 1959) |
| phonons: ω → 0 of the real-time solution | 2.44096 | full phonon Boltzmann κ 2.44096 |
| Haldane metal, density matrix in real time: σ_xx(ω), σ_yx(ω) | deviation 7 × 10⁻⁷, 1 × 10⁻⁶ | `ac_response` |
| Holstein G(T = 0.1 … 0.25), collision operator | 9.840 … 13.307 × 10⁻⁴ | KLT integral, exact DOS: 9.840 … 13.340 × 10⁻⁴ |
| G / C_e | 0.015023 | Allen: 3λ⟨ω²⟩/(πT_e) |
| microscopic dynamics vs two-temperature model, max \|ΔT_e\| / ΔT₀ | 0.015 → 0.004 (e-e rate 0.02 → 0.2) | 0 for fast thermalization |
| late rate of T_e − T_l: microscopic, TTM | 0.02619, 0.02641 | G(1/C_e + 1/C_l) = 0.02631 |
| 3TM energy balance | 9 × 10⁻¹¹ | 0 |
| M3TM: m(t_end) | 0.951286 | Weiss m(T_l) = 0.951286 |
| four magnons: N(t)/N(0) − 1, P(t) | 4 × 10⁻¹⁶, 1 × 10⁻¹⁶ | 0 |
| four magnons: end state T, μ | 0.4461, −0.1009 | from N and E: 0.4487, −0.1035 |
| magnon–phonon: end T, μ | 0.3, 0.025852 | T_lattice, μ(N, T_lattice) = 0.025852 |
| Gilbert: μ relaxation rate (linear, nonlinear) | 5.126, 5.050 × 10⁻⁵ | Σ w 2αE / Σ w = 5.152 × 10⁻⁵ |
| AFM: 2–2 conserve N_α, N_β; with 1–3 only S^z | yes | yes |
| Rice–Mele: shift charge | −1.44203 × 10⁻⁷ | 2σ E₀²√π τ = −1.44220 × 10⁻⁷ |
| PT antiferromagnet: injection J_x, J_y after the pulse | −2.2289, −1.6585 × 10⁻⁷ | η E₀²√π τ: −2.2297, −1.6587 × 10⁻⁷ |
| PT antiferromagnet: shift charge | 1 × 10⁻¹⁶ | 0 (PT) |

The 3TM and M3TM use reduced units with illustrative parameters. They show the laws, not the nickel numbers of the
papers.

## Known limitations

* **Beaurepaire et al. (1996).** The measured ~2 ps minimum of Ni lies between the two spin heat capacities we can
  justify (constant C_s: 1.0 ps; Weiss C_s of the Ni atoms: 3.8 ps); the paper does not tabulate C_s(T_s).
* **Roth et al. (2012).** With temperature-dependent C_e, g_ep and Roth's a_sf the slow second step at 480 K appears,
  but the two steps are less separated than in the measured curves.
* **M3TM.** Koopmans' model with literature parameters: no spin transport, no inhomogeneous heating.

## Try next

* Replace the Callaway operator by impurities or microscopic channels (`channels.all_channels`) and look at the slow
  modes with `lb.projected_rates`.
* Raise the electron–electron thermalization rate until the microscopic dynamics follows the two-temperature model.
* Pump magnons near the band bottom instead of at E = 1 and watch μ approach the gap (Bose condensation, tutorial 34).
* Use circular polarization in the PT antiferromagnet: the injection current vanishes and a circular shift current
  appears (`photogalvanic.shift_tensor`).
