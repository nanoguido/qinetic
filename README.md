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
  <a href="tutorials/README.md"><img src="https://img.shields.io/badge/tutorials-52-EE6A33" alt="52 tutorials"></a>
  <a href="docs/verification.md"><img src="https://img.shields.io/badge/checked%20against-published%20results-2CA25F" alt="checked against published results"></a>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.9-2166AC" alt="Python 3.9+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6E6E6E" alt="MIT license"></a>
</p>

Write a material in a short text file. **Qinetic** builds its quasiparticles — magnons, phonons, electrons — and
tells you how they carry heat, spin, charge and light.

## 🔬 A virtual lab

From the same input file, Qinetic predicts what the experiment would measure.

<table>
  <tr>
    <td align="center" width="33%"><a href="tutorials/12_nv_relaxometry"><img src="docs/figures/paper_nv.png"></a><br><b>NV magnetometry</b></td>
    <td align="center" width="33%"><a href="tutorials/16_thz_photodetection"><img src="docs/figures/paper_photo.png"></a><br><b>Light-driven spin currents</b></td>
    <td align="center" width="33%"><a href="tutorials/15_lockin_2omega"><img src="docs/figures/paper_lockin.png"></a><br><b>2ω lock-in heat</b></td>
  </tr>
  <tr>
    <td align="center"><a href="tutorials/13_nonlocal_and_spin_seebeck"><img src="docs/figures/paper_nonlocal.png"></a><br><b>Nonlocal magnon transport</b></td>
    <td align="center"><a href="tutorials/14_edge_accumulation"><img src="docs/figures/paper_edge.png"></a><br><b>Spin at the edges</b></td>
    <td align="center"><a href="tutorials/11_neutron_scattering"><img src="docs/figures/paper_neutron.png"></a><br><b>Neutron scattering</b></td>
  </tr>
</table>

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

| | |
|---|---|
| 🟠 **Heat** | thermal Hall, nonlinear heat currents, quantum-metric terms, phonon and magnon conductivity |
| 🔵 **Spin** | spin Nernst, spin Seebeck, spin pumping, accumulation at edges and interfaces |
| 🟢 **Light** | absorption, shift and injection photocurrents, Floquet bands |
| ⚪ **Charge** | Hall and nonlinear Hall of electrons, superconductors, Majoranas |
| 💥 **Collisions** | impurities, Gilbert damping, phonons, magnon–magnon, viscosity, drag |
| 🧩 **Shapes** | ribbons, flakes, interfaces, with the real temperature on every site |

## 📈 Results

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/images/tutorial_11_experiment_1_neutron.png"><br><sub>neutron spectrum</sub></td>
    <td align="center" width="33%"><img src="docs/images/tutorial_44_mnps3_fit.png"><br><sub>fit to measured magnons (MnPS₃)</sub></td>
    <td align="center" width="33%"><img src="docs/images/tutorial_10_flake_maps.png"><br><sub>spin accumulation in a flake</sub></td>
  </tr>
</table>

More in the [gallery](docs/gallery.md).

## 🗺️ Where things are

| folder | what is inside |
|---|---|
| [`src/qinetic/models/`](src/qinetic/models) | lattices, spins, phonons, electrons: everything that builds a Hamiltonian |
| [`src/qinetic/engines/`](src/qinetic/engines) | the physics: kinetic equation, DC and AC (THz, optical) responses, light, collisions, lifetimes, viscosity, two-particle (Bethe–Salpeter, RPA) |
| [`src/qinetic/experiments/`](src/qinetic/experiments) | the virtual lab: neutrons, NV, nonlocal, spin Seebeck, lock-in, edges |
| [`src/qinetic/analysis/`](src/qinetic/analysis) | fitting to data, BEC, formulas of other works, measured data with provenance |
| [`src/qinetic/inputs/`](src/qinetic/inputs) | the input file, Wannier90 and phonopy imports |
| [`tutorials/`](tutorials) | 52 worked examples, each with `input.toml`, `check.py` and a reference figure |
| [`examples/`](examples) | ready-to-run input files |
| [`benchmarks/`](benchmarks) | published papers reproduced, one folder per paper |
| [`docs/`](docs) | guides, input reference, bibliography, gallery |
| [`tests/`](tests) | the test suite (`pytest -m "not slow"` in minutes) |

## 📚 Learn

| | |
|---|---|
| 🎓 [**Tutorials**](tutorials/README.md) | 52 worked examples, each compared with a published result |
| 📖 [**User guide**](docs/user_guide.md) | the input file, conventions, Python use |
| 🔑 [**Input reference**](docs/input_reference.md) | every key, with types, defaults and units |
| ✅ [**Verification**](docs/verification.md) | 21 published studies reproduced |
| 📑 [**References**](docs/references.md) | the 215 works behind the code |
| 🛠️ [**Developers**](docs/developer.md) · [**Examples**](docs/examples.md) | |

## ✍️ Cite

See [`CITATION.cff`](CITATION.cff). The method follows G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Zero-field
nonlinear magnon thermal Hall effect in PT-symmetric antiferromagnets* (2026). MIT license.
