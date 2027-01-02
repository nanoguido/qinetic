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
  <a href="tutorials/README.md"><img src="https://img.shields.io/badge/tutorials-76-EE6A33" alt="76 tutorials"></a>
  <a href="docs/verification.md"><img src="https://img.shields.io/badge/checked%20against-published%20results-2CA25F" alt="checked against published results"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.9-2166AC" alt="Python 3.9+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6E6E6E" alt="MIT license"></a>
</p>

Write a material in a short text file. **Qinetic** builds its quasiparticles — magnons, phonons, electrons,
excitons, plasmons, polarons, Majoranas — and tells you how they carry heat, spin, charge and light, and what an
experiment would measure.

## ⚡ Try it

```bash
git clone https://github.com/nanoguido/qinetic.git && cd qinetic
pip install -e .

qkt bands examples/afm_honeycomb.toml    # the magnon bands
qkt run   examples/afm_honeycomb.toml    # every calculation -> results/afm_honeycomb/
```

> [!TIP]
> New here? Follow the lessons below in order, starting with [lesson 0.1](tutorials/00_install).

## 🎓 Learn Qinetic, step by step

A path from installing the code to Green's functions, easy to hard. Every lesson is a folder with a commented
`input.toml`, a `README.md` and a `check.py` that compares Qinetic with a published result.

<p align="center">
  <img src="https://img.shields.io/badge/0-INSTALL-7F8EA3?style=flat-square" alt="level 0">
  <img src="https://img.shields.io/badge/1-FIRST%20STEPS-2CA25F?style=flat-square" alt="level 1">
  <img src="https://img.shields.io/badge/2-LINEAR%20RESPONSE%20%26%20TOPOLOGY-2166AC?style=flat-square" alt="level 2">
  <img src="https://img.shields.io/badge/3-NONLINEAR%2C%20LIGHT%2C%20LAB-8E5CC4?style=flat-square" alt="level 3">
  <img src="https://img.shields.io/badge/4-INTERACTIONS%20%26%20COLLISIONS-EE6A33?style=flat-square" alt="level 4">
  <img src="https://img.shields.io/badge/5-REAL%20MATERIALS-C9A227?style=flat-square" alt="level 5">
  <img src="https://img.shields.io/badge/6-BEYOND%20BOLTZMANN-C0392B?style=flat-square" alt="level 6">
</p>

<sub>🧲 magnons · ⚡ electrons · 🎵 phonons · 💡 light · 🔗 bound states · 🌀 superconductors and Majoranas · 🔬 virtual experiment</sub>

### ![](https://img.shields.io/badge/LEVEL%200-INSTALL-7F8EA3?style=for-the-badge) &nbsp;◔ five minutes

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **0.1** | 🛠️ | [Install and first run](tutorials/00_install) | `pip install`, the quick test suite, your first `qkt run`, running on a SLURM cluster |

### ![](https://img.shields.io/badge/LEVEL%201-FIRST%20STEPS-2CA25F?style=for-the-badge) &nbsp;●○○○○○

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **1.1** | 🧲 | [Bands and topology](tutorials/01_bands_and_topology) | the input file, magnon bands, Chern numbers |
| **1.2** | 🧲 | [Lattices and magnetic orders](tutorials/04_lattices_and_orders) | presets, non-collinear orders, physical units |
| **1.3** | 🐍 | [Python API](tutorials/17_python_api) | the same calculations from Python, parameter sweeps |
| **1.4** | 🧲 | [Thermal Hall effect](tutorials/02_thermal_hall) | your first transport coefficient, κ<sub>xy</sub>(T) |
| **1.5** | ⚡ | [Electrons: quantum Hall without a field](tutorials/18_electrons_haldane) | fermions with the same input: Haldane model, Wiedemann–Franz |
| **1.6** | 🔬 | [Inelastic neutron scattering](tutorials/11_neutron_scattering) | from bands to what an experiment measures |

### ![](https://img.shields.io/badge/LEVEL%202-LINEAR%20RESPONSE%20%26%20TOPOLOGY-2166AC?style=for-the-badge) &nbsp;●●○○○○

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **2.1** | 🧲 | [Spin Nernst effect](tutorials/03_spin_nernst) | spin currents of an antiferromagnet |
| **2.2** | 🧲 | [Field sweep and spin flop](tutorials/09_field_sweep_spin_flop) | orders relaxed in a field |
| **2.3** | 🧲 | [Multilayers, sliding and strain](tutorials/06_multilayers_and_strain) | bilayers and stacking |
| **2.4** | 🧲 | [Finite geometries](tutorials/10_finite_geometries) | ribbons, tori, flakes, edge states |
| **2.5** | ⚡ | [Polarization and Wilson loops](tutorials/20_polarization_wilson_loops) | Zak phase, Wilson loops |
| **2.6** | ⚡ | [Thouless pump](tutorials/22_thouless_pump) | quantized adiabatic transport |
| **2.7** | 🎵 | [Phonon Hall effect](tutorials/21_phonon_hall_chirality) | phonon Berry curvature and angular momentum |
| **2.8** | 🎵 | [Chiral phonons of hBN](tutorials/35_hbn_chiral_phonons) | valley-contrasting phonon chirality |
| **2.9** | ⚡ | [Corner states](tutorials/26_corner_states) | higher-order topology in a flake |
| **2.10** | ⚡ | [Landauer edge transport](tutorials/27_landauer_edge_transport) | chiral edge channels and disorder |
| **2.11** | ⚡ | [Hall bars](tutorials/32_hall_bar_multiterminal) | multi-terminal Landauer–Büttiker, Hofstadter plateaus |

### ![](https://img.shields.io/badge/LEVEL%203-NONLINEAR%2C%20LIGHT%2C%20LAB-8E5CC4?style=for-the-badge) &nbsp;●●●○○○

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **3.1** | 🧲 | [Second-order responses](tutorials/05_second_order) | nonlinear transport and its symmetry analysis |
| **3.2** | ⚡ | [Nonlinear Hall effect](tutorials/19_nonlinear_hall) | Berry curvature dipole |
| **3.3** | 💡 | [Light: dc spin current](tutorials/07_light) | magnon photocurrents |
| **3.4** | 💡 | [Floquet engineering](tutorials/29_floquet_light) | light-induced Chern bands |
| **3.5** | 💡 | [Shift and injection currents](tutorials/43_photogalvanic_shift_injection) | photogalvanic effects of fermions |
| **3.6** | 🔬 | [NV relaxometry](tutorials/12_nv_relaxometry) | magnetic noise seen by a qubit |
| **3.7** | 🔬 | [Nonlocal transport and spin Seebeck](tutorials/13_nonlocal_and_spin_seebeck) | Pt strips on a magnet |
| **3.8** | 🔬 | [Edge spin accumulation](tutorials/14_edge_accumulation) | Kerr-visible magnon spin Nernst |
| **3.9** | 🔬 | [Lock-in 2ω](tutorials/15_lockin_2omega) | detecting a nonlinear thermal response |
| **3.10** | 🔬 | [THz photodetection](tutorials/16_thz_photodetection) | magnon spin currents read by Pt |
| **3.11** | 🔬 | [Brillouin light scattering](tutorials/55_brillouin_light_scattering) | BLS spectra of a YIG film |
| **3.12** | 🔬 | [Virtual ARPES](tutorials/54_arpes_kink_polarons) | kinks and polaron replicas |
| **3.13** | 🔬 | [Virtual EELS](tutorials/56_eels_plasmons) | plasmons and Landau damping |
| **3.14** | 🔬 | [Absorption, Raman, STM](tutorials/57_optics_raman_stm) | lab spectra of bound states and superconductors |
| **3.15** | 🔬 | [Phonon experiments](tutorials/58_phonon_transport_experiments) | 3ω, thermal Hall bar, phonon Zeeman |
| **3.16** | 🔬 | [Electron experiments](tutorials/59_electron_transport_experiments) | nonlinear Hall lock-in, anomalous Hall of Fe |
| **3.17** | 🔬 | [Spin, orbital, ultrafast](tutorials/60_spin_orbital_ultrafast_experiments) | harmonic Hall, Kerr microscopy, TR-MOKE |

### ![](https://img.shields.io/badge/LEVEL%204-INTERACTIONS%20%26%20COLLISIONS-EE6A33?style=for-the-badge) &nbsp;●●●●○○

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **4.1** | 🎵 | [Phonons and magnon polarons](tutorials/08_phonons_and_polarons) | hybrid quasiparticles |
| **4.2** | 🧲 | [Magnon–magnon interactions](tutorials/39_magnon_interactions) | Hartree–Fock, four-magnon scattering, decays |
| **4.3** | 🧲 | [Non-collinear magnons](tutorials/40_noncollinear_magnons) | spirals, 120° state, skyrmion crystals |
| **4.4** | 🧲 | [Dipolar magnons of YIG](tutorials/41_dipolar_yig_film_bec) | Damon–Eshbach, condensation at ±k<sub>min</sub> |
| **4.5** | 🧲 | [Spin pumping and ISHE](tutorials/42_spin_pumping_ishe) | ferromagnets and antiferromagnets on Pt |
| **4.6** | ⚡ | [Impurities and extrinsic Hall](tutorials/46_impurity_extrinsic_hall) | skew scattering, side jump |
| **4.7** | 🧲 | [Microscopic lifetimes](tutorials/47_microscopic_lifetimes) | τ<sub>n</sub>(k) from impurities and damping |
| **4.8** | 🔗 | [Collisions between species](tutorials/33_interspecies_collisions) | electron–magnon, magnon–phonon, drag |
| **4.9** | 🧲 | [Collisions in a Néel antiferromagnet](tutorials/37_afm_collisions) | Bogoliubov magnons α, β |
| **4.10** | 🧲 | [Surfaces and interfaces](tutorials/48_surface_interface_accumulation) | accumulation and relaxation lengths |
| **4.11** | 🔗 | [Bethe–Salpeter](tutorials/49_bethe_salpeter_bound_states) | bound states, excitons, RPA |
| **4.12** | ⚡ | [Finite frequency](tutorials/50_finite_frequency) | optical conductivity, AC Hall, resonance |
| **4.13** | ⚡ | [Torques and orbitronics](tutorials/51_torques_and_orbitronics) | spin-orbit torques, orbital Hall |
| **4.14** | 🧲 | [Magnon BEC and Josephson](tutorials/34_magnon_bec_josephson) | condensates and their currents |
| **4.15** | 🌀 | [Mean field: BCS, Stoner, Néel](tutorials/31_mean_field_bcs_hubbard) | self-consistent phases |
| **4.16** | 🌀 | [Majorana zero modes](tutorials/28_kitaev_chain_majoranas) | Kitaev chain, Andreev conductance |
| **4.17** | 🌀 | [Majorana nanowire, Josephson](tutorials/30_majorana_nanowire_josephson) | topological transition, 4π effect |
| **4.18** | 🌀 | [Kitaev Majoranas](tutorials/61_kitaev_majorana_thermal_hall) | half-quantized thermal Hall |
| **4.19** | 🧲 | [Viscosity of magnon fluids](tutorials/36_magnon_viscosity) | the viscosity tensor from collisions |
| **4.20** | 🧲 | [Bulk and rotational viscosity](tutorials/38_viscosity_afm_kagome) | kagome and antiferromagnet |
| **4.21** | ⚡ | [Multiferroic chain](tutorials/23_spin_resolved_polarization) | spin-resolved polarization |
| **4.22** | ⚡ | [2D topological multiferroic](tutorials/24_2d_multiferroic) | |
| **4.23** | 🧲 | [Ferroelectric magnon valleys](tutorials/25_ferroelectric_magnon_valley) | switching valleys with a field |
| **4.24** | 📈 | [Fitting to data](tutorials/44_parameter_fitting) | J, D, K from INS and κ<sub>xy</sub>, error bars |

### ![](https://img.shields.io/badge/LEVEL%205-REAL%20MATERIALS-C9A227?style=for-the-badge) &nbsp;●●●●●○

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **5.1** | 🧪 | [Wannier90 and phonopy imports](tutorials/45_first_principles_imports) | bring your DFT results |
| **5.2** | ⚡ | [FLEUR → anomalous Hall of Fe](tutorials/53_fleur_wannier_bridge) | from FLEUR to a response |
| **5.3** | 🎵 | [Ab initio phonons of Si](tutorials/69_ab_initio_phonons_silicon) | κ from phono3py force constants |
| **5.4** | 🎵 | [Dislocation scattering](tutorials/63_phonon_dislocation_scattering) | κ(T) of real crystals |
| **5.5** | 🧲 | [Magnon polarons in YIG](tutorials/62_magnon_polarons_lsse) | spin Seebeck anomalies |
| **5.6** | 🧲 | [Realistic YIG transport](tutorials/68_realistic_yig_magnon_transport) | literature couplings, nothing fitted |
| **5.7** | 🧲 | [YIG on 20 bands](tutorials/70_yig_multiband_magnons) | chirality, umklapp |
| **5.8** | 🧲 | [Where the magnon number relaxes](tutorials/71_yig_number_relaxation_and_extraction) | what nonlocal data constrain |

### ![](https://img.shields.io/badge/LEVEL%206-BEYOND%20BOLTZMANN-C0392B?style=for-the-badge) &nbsp;●●●●●●

| lesson | | tutorial | you learn |
|:---:|:---:|---|---|
| **6.1** | ⏱️ | [Time-dependent dynamics](tutorials/52_time_dependent_dynamics) | the collision operator in real time |
| **6.2** | 🌊 | [Space-time Boltzmann](tutorials/64_spacetime_boltzmann_magnons) | from collisions to lengths, relaxons |
| **6.3** | 🌊 | [Transient gratings, nonlocal](tutorials/66_transient_grating_and_nonlocal_spacetime) | space-time transport in experiments |
| **6.4** | 🌊 | [Matrix Wigner equation](tutorials/65_wigner_interband_coherences) | interband coherences on micron scales |
| **6.5** | 🌊 | [Full collision operator](tutorials/67_full_coherence_collisions) | populations and coherences together |
| **6.6** | 🔮 | [Green's functions](tutorials/72_keldysh_kubo_bastin_streda) | Kubo–Bastin, Středa, and the kinetic theory |
| **6.7** | 🌊 | [Magnon polarons with coherences](tutorials/74_yig_magnon_polarons_wigner) | YIG hybrid magnon–phonon bands in the Wigner equation |
| **6.8** | 🔮 | [Photocurrents from Green's functions](tutorials/73_keldysh_second_order_photocurrents) | shift and injection currents, all vertices |
| **6.9** | 🔮 | [Green's functions for magnons](tutorials/75_keldysh_bosons_magnon_hall) | thermal Hall and spin Nernst with broadening, one Σ for spectroscopy and transport |

<sub>Folder numbers are permanent identifiers; lessons give the order. Full descriptions with the publication of each
one in [`tutorials/README.md`](tutorials/README.md).</sub>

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
| [`tutorials/`](tutorials) | 76 lessons, each with `input.toml`, `check.py` and a reference figure |
| [`examples/`](examples) | ready-to-run input files |
| [`benchmarks/`](benchmarks) | published papers reproduced, one folder per paper |
| [`docs/`](docs) | guides, input reference, bibliography, gallery |
| [`tests/`](tests) | the test suite (`pytest -m "not slow"` in minutes) |

## 📚 Learn

| | |
|---|---|
| 🎓 [**Tutorials**](tutorials/README.md) | the 76 lessons with the publication each one reproduces |
| 📖 [**User guide**](docs/user_guide.md) | the input file, conventions, Python use |
| 🔑 [**Input reference**](docs/input_reference.md) | every key, with types, defaults and units |
| ✅ [**Verification**](docs/verification.md) | 21 published studies reproduced |
| 📑 [**References**](docs/references.md) | the 374 works behind the code |
| 🛠️ [**Developers**](docs/developer.md) · [**Examples**](docs/examples.md) | |

## ✍️ Cite

See [`CITATION.cff`](CITATION.cff). The method follows G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Zero-field
nonlinear magnon thermal Hall effect in PT-symmetric antiferromagnets* (2026). MIT license.
