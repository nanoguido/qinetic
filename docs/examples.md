# Example inputs

All files are in `examples/`.

## Examples

| file | what it shows |
|---|---|
| `afm_honeycomb.toml` | PT-symmetric Néel antiferromagnet: no thermal Hall, spin Nernst, second-order heat response |
| `afm_ribbon_light.toml` | the same in a ribbon (gradient vs Luttinger force) and a flake, and its photocurrents |
| `fm_honeycomb.toml` | honeycomb ferromagnet: magnon thermal Hall effect from the Berry curvature |
| `mnps3.toml` | monolayer MnPS3 with exchange constants from neutron scattering (meV), currents in W/m |
| `square_afm.toml` | a different lattice (square Néel antiferromagnet, `type = "square_neel"`) |
| `kagome_fm.toml` | kagome ferromagnet with DMI: topological magnon bands (Chern -1, 0, +1), flat band without DMI |
| `kagome_breathing_fm.toml` | breathing kagome (no inversion): a purely intrinsic, Drude-free second-order heat current |
| `kagome_afm_jarosite.toml` | non-collinear: kagome 120-degree order with jarosite DMI, umbrella canting, thermal Hall |
| `kagome_afm_breathing.toml` | non-collinear with broken inversion: nonreciprocal magnons and a second-order heat current at finite tau |
| `lieb_ferrimagnet.toml` | Lieb ferrimagnet: one magnon branch of each spin plus an exactly flat band |
| `kitaev_honeycomb.toml` | Kitaev magnet in a [111] field (cubic frame): topological magnons and thermal Hall effect |
| `afm_honeycomb_strain.toml` | the paper's antiferromagnet under 1% uniaxial strain: lowered symmetry, strain dipole of the trefoil |
| `afm_bilayer_sliding.toml` | AB bilayer of the Néel antiferromagnet: zero-field thermal Hall of antiparallel layers, sliding |
| `phonons_hbn.toml` | phonons of an hBN-like monolayer: no Drude second-order heat (time reversal); strain opens the phonon Berry dipole |
| `bosons_quadratic.toml` | a quadratic boson model given directly (no spins): complex hoppings and pairing |
| `afm_honeycomb_field.toml` | the same antiferromagnet above the spin-flop: canted order (global relaxation), a disk relaxed site by site |
| `afm_honeycomb_heater.toml` | laser heater: bulk harmonics of the trefoil and the self-consistent lattice temperature of both domains |
| `afm_armchair_ribbon.toml` | the paper's antiferromagnet in a rectangular cell: ribbons with armchair edges and a plateau profile |
| `reproductions/` | other works on the same bands (see below) |
