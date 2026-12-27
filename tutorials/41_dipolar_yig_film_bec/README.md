# 41 · Dipolar magnons of a YIG film and condensation at ±k_min

**Goal:** add the magnetic dipole–dipole interaction to a spin-wave model, recover the classic film dispersions
(Kittel, Damon–Eshbach, backward volume), and find the two minima ±k_min where pumped magnons condense in YIG.

**Physics.**
* **Dipoles on a lattice.** H_dip = ½ Σ S_iᵀ E_d T(r_ij) S_j with T = (1 − 3r̂r̂)/r³ and
  E_d = μ₀(gμ_B)²/4πl³. Its Bloch sum converges slowly, so `qinetic.models.dipolar` computes it by Ewald summation:
  in 3D (bulk, with a demagnetizing tensor for the k = 0 shape term) and for films of any number of layers. The film
  needs no shape term: its demagnetizing field comes out of the sums. The tensor enters the BdG Hamiltonian like any
  other bilinear exchange.
* **YIG.** Following Kreisel et al. (2009), a simple-cubic lattice of 12.376 Å cells with S = 14.2. Coarse-grained
  cells of 4³ and 2³ unit cells keep M_s and the exchange stiffness, which is exact for kl ≪ 1.
* **Film modes** (in-plane M, Kalinikos–Slavin Eq. 45, lowest thickness mode): k → 0 gives Kittel's
  √(h(h + ω_M)). For k ⊥ M you get the Damon–Eshbach mode, which rises with k. For k ∥ M you get the backward-volume
  mode, which first falls (the dynamic surface charges weaken) until exchange (ω_ex k²) turns it up. The result is
  two degenerate minima at **±k_min**.
* **Condensation.** Pumped magnons thermalize to the bottom, and above the critical density they pile up at ±k_min
  (Demokritov et al. 2006). Near each minimum the pocket is parabolic with masses m_x (along M) and m_y, so a 2D gas
  of two pockets has n = −(2mT/2π) ln(1 − e^{(μ−E_min)/T}). The ideal gas shares the condensate equally between ±k_min.
  With a contact repulsion, a single condensate costs less (W = 4B > 2A). In YIG the dipolar four-magnon terms
  decide, and they are not in this contact model.

**References:**
* B. A. Kalinikos and A. N. Slavin, J. Phys. C **19**, 7013 (1986); R. W. Damon and J. R. Eshbach, J. Phys. Chem.
  Solids **19**, 308 (1961); C. Kittel, Phys. Rev. **73**, 155 (1948)
* A. Kreisel, F. Sauli, L. Bartosch and P. Kopietz, Eur. Phys. J. B **71**, 59 (2009) (YIG lattice model, film sums)
* S. O. Demokritov, V. E. Demidov, O. Dzyapko, G. A. Melkov, A. A. Serga, B. Hillebrands and A. N. Slavin, Nature
  **443**, 430 (2006)
* I. S. Tupitsyn, P. C. E. Stamp and A. L. Burin, PRL **100**, 257202 (2008); F. Li, W. M. Saslow and V. L. Pokrovsky,
  Sci. Rep. **3**, 1372 (2013) (which minimum the condensate chooses)

## Run

```bash
qkt check tutorials/41_dipolar_yig_film_bec/input.toml          # warns that [film] is read by check.py only
qkt bands tutorials/41_dipolar_yig_film_bec/input.toml -o results/tutorial_41     # one layer, exchange only
python tutorials/41_dipolar_yig_film_bec/check.py results/tutorial_41             # ~1 min
```

## Input

One coarse-grained layer of YIG (cell = 4: l = 4.95 nm, S = 910.86, |J|S = 59.05 GHz) magnetized along x by
H = 1000 Oe (γH = 2.80 GHz). Energies in GHz. `[film]` gives the thickness (50 nm) and the two discretizations used
for the 1/L extrapolation. From Python:

```python
from qinetic.models import dipolar as DP
p = DP.yig_film(50e-9, 1000.0, cell=4)                     # L, S, J, Ed, h, wM, wex
film = DP.film_ferromagnet(p["L"], p["S"], p["J"], B=p["h"], Ed=p["Ed"])    # or DP.add_dipolar(model, Ed)
DP.bdg_energies(film, k)                                    # magnon energies at k (in-plane, units 1/l)
DP.kalinikos_slavin(k, d, h, wM, wex, phi=0.0)              # closed form; DP.damon_eshbach, DP.kittel
DP.backward_volume_minimum(d, h, wM, wex); DP.pocket(film, kmax)     # +-k_min, E_min, masses
gas = B.MagnonGas.window(film, (-a, a), (-b, b), N=(Nx, Ny), bands=1)   # the two pockets
gas.condensate_distribution(n, T)                            # where the condensate sits
```

![YIG film dispersions (Ewald lattice vs Kalinikos–Slavin) with the backward-volume minimum; the two pockets at ±k_min in the (k_x, k_y) plane with the condensate; two-pocket magnon density against the parabolic formula](../../docs/images/tutorial_41_dipolar_yig_bec.png)

## Comparison (`check.py`, d = 49.5 nm, L = 10 and 20 → 1/L = 0)

| quantity | Qinetic | expected |
|---|---|---|
| one layer + Ewald dipoles, uniform mode (GHz) | 4.75623 | √(h(h + 3/2 cSE_d)), c = 9.0336 |
| uniform mode of the film (GHz) | 4.64205 | Kittel 4.64203 |
| backward volume, kd = 0.5, 1 (GHz) | 4.47732, 4.69000 | KS 4.47708, 4.68907 |
| Damon–Eshbach, kd = 0.1, 0.5 (GHz) | 4.76484, 5.19086 | KS 4.76604, 5.20994 |
| k_min d (rad/cm) | 0.45887 (9.27·10⁴) | KS 0.45939 (9.28·10⁴) |
| E_min, depth below Kittel (GHz) | 4.47604, 0.16601 | KS 4.47584, 0.16619 |
| pocket mass m_x (1/GHz d²) | 0.65922 | KS 0.66003 |
| m_y lattice/KS − 1, d = 25, 50, 100 nm | +0.3%, +2.4%, +7.2% | → 0 for thin films |
| two-pocket density, δ/T = 1, 0.3, 0.1 | 7.522, 22.16, 38.66 (·10⁻⁷) | 7.511, 22.11, 38.52 (parabolic) |
| condensate at ±k_min, n(+k)/n(−k) | 1 | 1 (ideal gas) |
| contact coefficients A₊/A₋, B/A | 1, 1 | mirror symmetry |

Kalinikos–Slavin's Eq. 45 keeps only the lowest thickness mode. For k ∥ M the lattice agrees with it to 10⁻³.
For k ⊥ M (Damon–Eshbach, and the transverse mass m_y) the dipolar coupling to the first thickness mode, which
Eq. 45 leaves out, shifts the lattice result. That shift grows with the thickness, as the m_y row shows.

**Try next:** Demokritov's 5 µm film (cell = 32 or more; many thickness modes cross the backward-volume branch);
an out-of-plane field above 4πM_s (forward-volume waves, `m=(0, 0, 1)`); the magnon gas of an antiferromagnet with two
spin-split branches (`bec.SpinResolvedGas`); pumping from the k_min magnons (tutorial 42).
