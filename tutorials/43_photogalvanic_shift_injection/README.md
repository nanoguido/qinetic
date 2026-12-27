# 43 · Shift and injection photocurrents of fermions

**Goal:** compute the dc currents that light drives in a non-centrosymmetric crystal at second order in the field:
the shift current (linear polarization) and the injection current (circular polarization). Then check that the
circular one is quantized at a Weyl node.

**Physics.** Light with frequency ω excites electrons across the gap at the k points where ω_cv(k) = ω.
* **Shift current.** Each excitation displaces the electron in real space by the shift vector, the difference of
  the Berry connections of the two bands plus the gradient of the phase of r_cv. The result is a dc current
  σ^{abc}(ω) ∝ ∫ f_nm Im[r^b_mn r^c_{nm;a}] δ(ω_nm − ω). For two bands H = d·σ in one dimension, the integrand is
  pure geometry: the solid angle swept by d̂(k), d̂·(∂d̂ × ∂²d̂)/4.
* **Injection current.** Under circular light, electrons and holes are created with opposite velocities at a rate
  that differs between k and −k. The current then grows linearly in time, dJ/dt = β (E × E*). At a Weyl node, the
  trace of β counts the Berry monopole: tr β = iπe³C/h² (de Juan et al. 2017).
* **Lattice models.** The covariant derivative r_{nm;a} comes from a sum over states that includes ∂²H, so it needs
  no derivative of eigenvectors and is gauge invariant. Orbital positions enter through the position gauge,
  H(k) = Σ H(R) e^{ik·(R + r_j − r_i)}.

**References:**
* J. E. Sipe and A. I. Shkrebtii, PRB **61**, 5337 (2000) (shift and injection currents)
* T. Morimoto and N. Nagaosa, Sci. Adv. **2**, e1501524 (2016); B. M. Fregoso, T. Morimoto and J. E. Moore, PRB
  **96**, 075421 (2017) (geometry of the shift current, two-band models)
* A. M. Cook, B. M. Fregoso, F. de Juan, S. Coh and J. E. Moore, Nat. Commun. **8**, 14176 (2017) (tight-binding
  sum rule with ∂²H)
* F. de Juan, A. G. Grushin, T. Morimoto and J. E. Moore, Nat. Commun. **8**, 15995 (2017) (quantized CPGE)

## Run

```bash
qkt check tutorials/43_photogalvanic_shift_injection/input.toml
qkt bands tutorials/43_photogalvanic_shift_injection/input.toml -o results/tutorial_43
python tutorials/43_photogalvanic_shift_injection/check.py results/tutorial_43     # ~1-2 min (the 128^3 Weyl grid)
```

## Input

The Rice–Mele chain (A at x = 0, B at x = ½; t ± δ = 1.3, 0.7; Δ = ±0.5; half filling):

```toml
[model]
hamiltonian = "quadratic"
statistics = "fermi"

[lattice]
a1 = [1.0, 0.0]
a2 = [0.0, 1.0]
sites = [[0.0, 0.0], [0.5, 0.0]]

[[hopping]]
bonds = [[0, 1, 0, 0, 1.3], [1, 0, 1, 0, 0.7]]
```

From Python:

```python
from qinetic.engines import photogalvanic as PG
tb = PG.BlochTable.from_model(model)                 # any number-conserving fermion model (or a 3D table)
s = PG.shift_current(tb, omegas, mu=0.0, N=(4000, 1), broadening=0.03, components=["xxx"])
s["sigma"]["xxx"]; s["integrated"]["xxx"]            # sigma(w), and its frequency integral (sum rule)
j = PG.injection_current(tb3d, omegas, mu=0.5, N=128, broadening=0.1)
j["eta"], j["beta"], j["trace"]                      # eta^{abc}, beta_ij, tr beta (3D)
```

Conventions: E(t) = E e^{−iωt} + c.c.; J^a = 2σ^{abc} Re E^bE^{c*}; dJ^a/dt = η^{abc}E^bE^{c*}; β_ij = ½ε_jbc η^{ibc};
ħ = e = 1, carrier charge q = +1 (q = −1 for electrons flips σ and η). δ functions are Gaussians. For the Weyl node,
a smooth frequency window inside the Pauli-allowed range gives the quantum exactly.

![Shift conductivity of the Rice–Mele chain against the closed form; C3v pattern of gapped graphene; quantized trace of the CPGE tensor of a Weyl semimetal with μ at one node](../../docs/images/tutorial_43_photogalvanic.png)

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| Rice–Mele σ^xxx(ω), 191 frequencies | = closed form | (πq³/4)∫d̂·(∂d̂×∂²d̂)δ(2\|d\|−ω) |
| Rice–Mele σ^xxx at ω = 2.0, 2.8, 3.6 (exact δ) | see check.py | −q³tδΔ/[4ω²(t²−δ²)\|sin k_ω\|] |
| σ(−δ), σ(−Δ) | −σ | odd in each |
| ∫dω σ(ω) | = δ-free integral | sum rule |
| r_{nm;a}: sum rule vs finite differences (2 and 3 bands) | agree | parallel-transport gauge |
| gapped graphene | σ^yyy = −σ^yxx = −σ^xxy, rest 0 | C3v |
| Weyl semimetal, tr β, μ at one node | i q³C/4π, C = −1 | de Juan et al. Eq. (1) |

## Try next

* `eps = -0.5` on site 0 and `+0.5` on site 1: the current reverses.
* Electrons: `PG.BlochTable.from_model(model, charge=-1)`.
* Wannier90 models (tutorial 45): `PG.BlochTable` accepts any `seedname_hr.dat`, including 3D ones.
