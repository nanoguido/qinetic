# 51 · Spin-orbit torques, orbital Hall effect and orbital pumping

**Goal:** get spin-orbit torques, Edelstein effects and spin/orbital Hall conductivities of electrons from one
linear-response engine. Then use spin and orbital Hall angles to read an orbital-pumping experiment.

**Physics.**
* **Linear response of any operator A** (spin, orbital angular momentum, their currents) to an electric field, from
  the kinetic equation of the density matrix. It has two parts:
  * the **Boltzmann (Drude) part** −qτ Σ A_nn (E·v)_nn f′, which is odd in τ;
  * the **intrinsic part** 2q Σ f_n Im[A_nm (E·v)_mn]/(ε_n − ε_m)², which is τ-independent and Berry-curvature-like.

  A constant-Γ broadened version (Li et al. 2015) tends to both parts as Γ → 0.
* **Spin-orbit torque** from the exchange coupling Δσ·m: **T = −Δ m × δ⟨σ⟩**, split as
  T = τ_FL m × (ẑ × Ê) + τ_DL m × ((ẑ × Ê) × m). In the Rashba ferromagnet the Boltzmann part is field-like and the
  intrinsic part is damping-like. When Δ ≫ αk_F the damping-like torque tends to eαm/2π, whatever Δ is
  (Kurebayashi et al.). At Δ = 0 the field-like response becomes the Edelstein effect.
* **Orbital Hall effect:** the orbital current of p orbitals, ½{L_z, v_y}, flows even without spin-orbit coupling,
  thanks to orbital texture. Spin-orbit coupling L·S turns part of it into a spin Hall current (Go et al. 2018).
* **Orbital pumping:** a precessing ferromagnet pumps a spin current j_s and an orbital current j_L = η_L j_s
  (η_L ≈ 15 % for Ni, 5 % for Fe; Go et al. 2025). In the metal, ISHE and IOHE turn both into a voltage.
  * Nb has a small negative spin Hall angle but a positive orbital Hall response. So with Ni the voltage has the
    sign of Pt, and with weakly converting FeCoB it has the opposite sign. This is the sign reversal Keller et al.
    observe.
  * AMR rectification is separated from pumping by its angular dependence.

**References:**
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

## Run

```bash
qkt check tutorials/51_torques_and_orbitronics/input.toml
qkt bands tutorials/51_torques_and_orbitronics/input.toml -o results/tutorial_51
python tutorials/51_torques_and_orbitronics/check.py results/tutorial_51          # about 2 minutes
```

## Input

`input.toml` defines a square-lattice Rashba ferromagnet as a fermion quadratic model: spin up and spin down on
the same site, t = 1, Rashba λ = 0.3, exchange Δ = 0.5 along z, μ = −2.5. `check.py` adds the continuum models,
the s+p cubic model of Go et al. and the bilayers. From Python:

```python
from qinetic.engines import torques as TQ
make = lambda m: TQ.rashba_lattice(t=1.0, lam=0.3, Delta=0.5, m=m)          # or TQ.from_quadratic(model)
tq = TQ.spin_orbit_torque(make, (0, 0, 1), TQ.bz_grid(make((0, 0, 1)), 300), mu=-2.5, T=0.01, Delta=0.5)
TQ.torque_components(tq["boltzmann"], (0, 0, 1)), TQ.torque_components(tq["intrinsic"], (0, 0, 1))
m = TQ.go2018_sp_cubic(alpha_so=0.1)                                        # any BlochTable, 2D or 3D
L, S = TQ.p_orbital_operators(), TQ.spin_operators(4)
R = TQ.response(m, TQ.bz_grid(m, 60), {"OH": ("current", L[2], 1), "SH": ("current", S[2], 1)}, mus, 0.01, (1, 0, 0))

from qinetic.experiments import orbital_pumping as OP
hall = OP.load_hall_table("my_wannier_hall.dat")      # E, sigma_SH, sigma_OH in (hbar/e)(Ohm cm)^-1
nb = hall.metal("Nb", sigma=1.1e6, thickness=4e-9, lambda_s=5.9e-9, lambda_L=5e-9, orbital_efficiency=0.2)
sim = OP.simulate(OP.Stack(nb, ni, h_op=5.0, I_nl=1e-3), phis); OP.separate(sim)["decomposition"]
```

![Rashba ferromagnet: field-like (Boltzmann) and damping-like (intrinsic) torques vs Fermi energy against the closed forms; orbital and spin Hall conductivities of the s+p cubic model vs Go et al.; pumping part of the symmetric voltage vs in-plane angle after removing the fitted AMR terms (Nb/Ni +, Nb/FeCoB −, Pt/Ni +); pumping voltage vs Ni thickness](../../docs/images/tutorial_51_torques_orbitronics.png)

## Comparison (`check.py`)

| quantity | Qinetic | expected |
|---|---|---|
| Rashba FM (α = 0.3, Δ = 0.5, E_F = 2): Boltzmann δ⟨σ_y⟩/τ | −0.0377531 | −0.037753 (Manchon & Zhang, Boltzmann limit) |
| intrinsic δ⟨σ_x⟩ (damping-like) | −0.0277596 | −0.0277596 (interband closed form) |
| E_F = 0.3, upper band empty: intrinsic δ⟨σ_x⟩ | −0.0338855 | −0.0338859 |
| Δ = 4 ≫ αk_F: torque / (eαm/2π) | 0.99689 | → 1 (Kurebayashi et al.) |
| Δ = 0: Edelstein δ⟨σ_y⟩/τ | −0.0238732 | −emα/2π = −0.0238732 |
| intrinsic spin Hall conductivity × 8π/e | 1 | 1 (Sinova et al.) |
| orbital Rashba (L = 1): orbital Edelstein δ⟨L_y⟩/τ | −0.0238732 | −0.0238732 |
| lattice (input.toml): Γ = 0.01 broadened / clean damping-like | 1.0008 | 1 + O(Γ²) |
| lattice at μ = −4.3 / continuum, τ_DL and τ_FL | 0.982, 0.982 | 1 (lattice corrections) |
| Go et al.: E_F of the OHC maximum | −1.05 eV | −1.1 eV |
| E_F of the OHC / SHC sign changes | 0.47 / −0.27 eV | 0.45 / −0.22 eV |
| SHC(−1 eV) / OHC max; SHC(+0.3 eV) / OHC max | −0.276; 0.142 | −0.30; 0.124 |
| OHC(α_so = 0)/OHC(0.1); \|SHC/OHC\| at −0.7 eV | 1.357; 0.198 | 1.27; 0.194 |
| sign of V_pump: Pt/Ni, Pt/FeCoB, Nb/FeCoB, Nb/Ni | +, +, −, + | +, +, −, + (Keller et al.) |
| angular fit of the total signal / each channel alone | 1 | 1 (exact: the analysis is linear) |

**Conventions and honest inputs.**
* Go et al.'s Eq. 2 differs from our intrinsic formula (electron charge −e) by an overall sign. `check.py`
  multiplies by −1; ratios and positions do not depend on this sign.
* The paper does not give the lattice constant. Matching their OHC maximum implies a = 4.8 Å.
* The paper puts ρ = 2.5 electrons per cell at E_F ≈ −0.7 eV. In this model ρ = 2.5 falls at −0.90 eV, so we
  compare Fig. 3(c) at E_F = −0.7 eV.
* For the pumping, the Nb and Pt data come from Morota et al. and η_L from Go et al. 2025 (the Fe value is used for
  FeCoB). g_r, damping, AMR, the conversion depth λ_LF = 5 nm and the rf drive are typical values, not fits.
* The one free parameter is the effective orbital Hall angle of the metal. The observed sign pattern restricts it to
  0.06–0.19; we use the geometric mean, 0.11. This is well below bulk intrinsic estimates of O(1), which points to
  limited orbital transparency of the interface.
* The Ni-thickness curve is a prediction. It depends on λ_LF, and Keller et al. do not report it.

**Try next:** tilt m in `spin_orbit_torque` to see angular corrections beyond the two lowest-order torques; import
first-principles Hall conductivities with `load_hall_table`; give `NormalMetal` a Ru layer (weak SHE, strong OHE).
