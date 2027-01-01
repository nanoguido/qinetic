<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/final/qinetic_logo_dark.svg">
    <img src="docs/logo/final/qinetic_logo_light.svg" alt="Qinetic: quasiparticle responses, clear, comparable, open" width="520">
  </picture>
</p>

<p align="center"><b>Quasiparticle responses — clear, comparable, open.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/HEAT-EE6A33?style=for-the-badge" alt="heat">
  <img src="https://img.shields.io/badge/SPIN-2166AC?style=for-the-badge" alt="spin">
  <img src="https://img.shields.io/badge/LIGHT-2CA25F?style=for-the-badge" alt="light">
  <img src="https://img.shields.io/badge/CHARGE-6E6E6E?style=for-the-badge" alt="charge">
</p>

<p align="center">
  <a href="tutorials/README.md"><img src="https://img.shields.io/badge/tutorials-71-EE6A33" alt="71 tutorials"></a>
  <a href="docs/verification.md"><img src="https://img.shields.io/badge/checked%20against-published%20results-2CA25F" alt="checked against published results"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.9-2166AC" alt="Python 3.9+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6E6E6E" alt="MIT license"></a>
</p>

Write a material in a short text file. **Qinetic** builds its quasiparticles — magnons, phonons, electrons,
excitons, plasmons, polarons, Majoranas — and tells you how they carry heat, spin, charge and light, and what an
experiment would measure.

## 🔬 A virtual lab

From the same input file, Qinetic predicts the signal of the experiment: neutrons, light scattering, photoemission,
electron energy loss, STM, Hall bars, lock-in and Kerr set-ups. Each one is compared with a published result.

<table>
  <tr><td colspan="3"><b>Magnons</b></td></tr>
  <tr>
    <td align="center" width="33%"><a href="tutorials/11_neutron_scattering"><img src="docs/figures/paper_neutron.png"></a><br><b>Neutron scattering</b></td>
    <td align="center" width="33%"><a href="tutorials/13_nonlocal_and_spin_seebeck"><img src="docs/figures/paper_nonlocal.png"></a><br><b>Nonlocal magnon transport</b></td>
    <td align="center" width="33%"><a href="tutorials/55_brillouin_light_scattering"><img src="docs/images/tutorial_55_bls.png"></a><br><b>Brillouin light scattering</b></td>
  </tr>
  <tr><td colspan="3"><b>Electrons</b></td></tr>
  <tr>
    <td align="center"><a href="tutorials/54_arpes_kink_polarons"><img src="docs/images/tutorial_54_arpes.png"></a><br><b>ARPES: kinks and polaron replicas</b></td>
    <td align="center"><a href="tutorials/53_fleur_wannier_bridge"><img src="docs/images/tutorial_53_fe_ahc.png"></a><br><b>Anomalous Hall of Fe from FLEUR</b></td>
    <td align="center"><a href="tutorials/60_spin_orbital_ultrafast_experiments"><img src="docs/images/tutorial_60_spin_orbital_ultrafast_experiments.png"></a><br><b>Spin-orbit torques, Kerr, ultrafast</b></td>
  </tr>
  <tr><td colspan="3"><b>Phonons, plasmons, excitons</b></td></tr>
  <tr>
    <td align="center"><a href="tutorials/35_hbn_chiral_phonons"><img src="docs/images/tutorial_35_chiral_phonons.png"></a><br><b>Chiral phonons</b></td>
    <td align="center"><a href="tutorials/56_eels_plasmons"><img src="docs/images/tutorial_56_eels.png"></a><br><b>EELS of plasmons</b></td>
    <td align="center"><a href="tutorials/49_bethe_salpeter_bound_states"><img src="docs/images/tutorial_49_bethe_salpeter.png"></a><br><b>Bound states and excitons</b></td>
  </tr>
  <tr><td colspan="3"><b>Topology and superconductivity</b></td></tr>
  <tr>
    <td align="center"><a href="tutorials/61_kitaev_majorana_thermal_hall"><img src="docs/images/tutorial_61_kitaev_majorana_thermal_hall.png"></a><br><b>Majorana thermal Hall</b></td>
    <td align="center"><a href="tutorials/57_optics_raman_stm"><img src="docs/images/tutorial_57_optics_stm.png"></a><br><b>Optics, Raman and STM</b></td>
    <td align="center"><a href="tutorials/30_majorana_nanowire_josephson"><img src="docs/images/tutorial_30_josephson.png"></a><br><b>Josephson junctions</b></td>
  </tr>
</table>

More figures in the [gallery](docs/gallery.md).

## ⚡ Try it

```bash
git clone https://github.com/nanoguido/qinetic.git && cd qinetic
pip install -e .

qkt bands examples/afm_honeycomb.toml    # the magnon bands
qkt run   examples/afm_honeycomb.toml    # every calculation -> results/afm_honeycomb/
```

> [!TIP]
> New here? Start with [tutorial 01](tutorials/01_bands_and_topology) and [tutorial 02](tutorials/02_thermal_hall): five minutes each.

## 🧭 What it computes

| quasiparticle | engines | detected by |
|---|---|---|
| **Magnons** (FM, AFM, non-collinear, dipolar) | linear spin waves, 1/S interactions, Bogoliubov metric | neutrons, BLS, NV, nonlocal Pt, spin Seebeck |
| **Phonons** (chiral, flexural) | lattice dynamics, three-phonon, isotopes, dislocations | 3ω, thermal Hall bar, Raman Zeeman |
| **Electrons** (tight binding, Wannier, FLEUR) | Berry and quantum-metric transport, disorder, torques | ARPES, Hall bars, harmonic Hall, Kerr, TR-MOKE |
| **Bound states** (excitons, two-magnon, plasmons) | Bethe–Salpeter, RPA | absorption, Raman, EELS |
| **Superconductors and Majoranas** | Bogoliubov–de Gennes, mean field, Kitaev | STM, Josephson, thermal Hall |
| **Hybrids** (magnon polarons, drag) | interspecies collisions | spin Seebeck anomalies |

| | |
|---|---|
| 🟠 **Heat** | thermal Hall, nonlinear heat currents, quantum-metric terms, phonon and magnon conductivity |
| 🔵 **Spin** | spin Nernst, spin Seebeck, spin pumping, accumulation at edges and interfaces |
| 🟢 **Light** | absorption, shift and injection photocurrents, Floquet bands |
| ⚪ **Charge** | Hall and nonlinear Hall of electrons, superconductors, Majoranas |
| 💥 **Collisions** | impurities, Gilbert damping, phonons, magnon–magnon, viscosity, drag |
| ⏱️ **Time** | pump-probe, two- and three-temperature models, the density matrix in real time |
| 🧩 **Shapes** | ribbons, flakes, interfaces, with the real temperature on every site |

## 🗺️ Where things are

| folder | what is inside |
|---|---|
| [`src/qinetic/models/`](src/qinetic/models) | lattices, spins, phonons, electrons: everything that builds a Hamiltonian |
| [`src/qinetic/engines/`](src/qinetic/engines) | the physics: kinetic equation, DC and AC (THz, optical) responses, light, collisions, lifetimes, viscosity, two-particle (Bethe–Salpeter, RPA) |
| [`src/qinetic/experiments/`](src/qinetic/experiments) | the virtual lab: neutrons, BLS, ARPES, EELS, STM, optics, NV, nonlocal, spin Seebeck, 3ω, Hall bars, Kerr, TR-MOKE |
| [`src/qinetic/analysis/`](src/qinetic/analysis) | fitting to data, BEC, formulas of other works, measured data with provenance |
| [`src/qinetic/inputs/`](src/qinetic/inputs) | the input file, Wannier90, FLEUR and phonopy imports |
| [`tutorials/`](tutorials) | 71 worked examples, each with `input.toml`, `check.py` and a reference figure |
| [`examples/`](examples) | ready-to-run input files |
| [`benchmarks/`](benchmarks) | published papers reproduced, one folder per paper |
| [`docs/`](docs) | guides, input reference, bibliography, gallery |
| [`tests/`](tests) | the test suite (`pytest -m "not slow"` in minutes) |

## 📚 Learn

| | |
|---|---|
| 🎓 [**Tutorials**](tutorials/README.md) | 71 worked examples, each compared with a published result |
| 📖 [**User guide**](docs/user_guide.md) | the input file, conventions, Python use |
| 🔑 [**Input reference**](docs/input_reference.md) | every key, with types, defaults and units |
| ✅ [**Verification**](docs/verification.md) | 21 published studies reproduced |
| 📑 [**References**](docs/references.md) | the 321 works behind the code |
| 🛠️ [**Developers**](docs/developer.md) · [**Examples**](docs/examples.md) | |

## ✍️ Cite

See [`CITATION.cff`](CITATION.cff). The method follows G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Zero-field
nonlinear magnon thermal Hall effect in PT-symmetric antiferromagnets* (2026). MIT license.
