# 45 · First-principles imports: Wannier90 and phonopy

**Goal:** read a Wannier90 tight-binding model and phonopy force constants into Qinetic. Then check that the imported
models reproduce the bands they came from.

**Physics.** A Wannier90 run gives the hoppings ⟨m,0|H|n,R⟩ between Wannier functions (`seedname_hr.dat`) and their
centres. A phonopy run gives the force constants Φ_{ia,jb} of a supercell. Both are quadratic Hamiltonians on a
lattice, which is what the package's engines take. Some details matter:
* the **Wigner–Seitz weights** of `hr.dat` are divided out. The **Wannier centres** become the orbital positions,
  which enter velocities, polarization and shift currents (tutorial 43);
* each **force-constant** block of the supercell goes to the shortest bond (minimum image). Equidistant images share
  it, as phonopy does. The on-site blocks follow from the acoustic sum rule;
* a model with every R₃ = 0 and a₃ along z (a monolayer) becomes a 2D model of the package. A 3D Wannier90 model
  becomes a `BlochTable`, which the 3D optical routines use.

**References:**
* A. A. Mostofi *et al.*, Comput. Phys. Commun. **185**, 2309 (2014) (Wannier90; file formats in its user guide)
* A. Togo and I. Tanaka, Scr. Mater. **108**, 1 (2015); A. Togo, J. Phys. Soc. Jpn. **92**, 012001 (2023) (phonopy)

The files in `data/` are **not** first-principles results. `data/make_files.py` writes them from known models: the
tight-binding model of `input.toml` (Haldane-like honeycomb, eV and Å) and illustrative nearest-neighbour springs of a
carbon sheet (k_L, k_T, k_Z = 25, 10, 4 eV/Å²) on a 4 × 4 × 1 supercell. The hr.dat keeps 6 decimals, as Wannier90
writes it.

## Run

```bash
qkt check tutorials/45_first_principles_imports/input.toml
qkt bands tutorials/45_first_principles_imports/input.toml -o results/tutorial_45
python tutorials/45_first_principles_imports/check.py results/tutorial_45          # ~10 s
python tutorials/45_first_principles_imports/data/make_files.py                     # rewrite the example files
```

## Input

From Python:

```python
from qinetic.inputs import wannier90 as W90, phonopy as PH
model = W90.load("data/graphene_tb")            # _hr.dat + _centres.xyz + .win (cell=, centres= to override)
model = W90.load("w_hr.dat", cell=cell)          # 3D: a BlochTable for engines.photogalvanic
ph = PH.load("data/phonopy.yaml", "data/FORCE_CONSTANTS")   # or force_constants.hdf5 (h5py)
ph.extra["phonopy"]["to_THz"]                    # frequencies x 15.633302 = THz
```

`phonopy.yaml` must hold `unit_cell`, `supercell_matrix` and `supercell`. The primitive cell is the unit cell
(`primitive_matrix` = identity), and FORCE_CONSTANTS can be full or compact. PyYAML is used when installed; otherwise
a small reader handles phonopy's files.

![Bands of the imported Wannier90 model (dots) on those of input.toml (gray), and the phonons of the phonopy import on the spring model](../../docs/images/tutorial_45_first_principles_imports.png)

## Comparison (`check.py`)

| quantity | Qinetic | reference |
|---|---|---|
| bands, path + 200 random k | equal to the file's rounding | input.toml model |
| Wannier centres | equal | orbital positions |
| Chern numbers | ±1, equal | input.toml model |
| shift current σ^yyy(ω) | equal to the file's rounding | input.toml model |
| phonon frequencies along Γ–M–K–Γ | equal (10⁻⁸ THz) | springs built directly |
| acoustic modes at Γ | 0, 0, 0 | sum rule |
| ω_LO,TO(Γ), ω_ZO(Γ) | √(3(k_L+k_T)/m), √(6k_Z/m) | closed forms |

## Try next

* Your own Wannier90 run: `W90.load("path/to/seedname")`, then tutorial 18 (Hall conductance) or 43 (photocurrents).
* Your own phonopy run of a monolayer: `PH.load("phonopy.yaml")`, then tutorial 35 (phonon angular momentum).
