# Tutorials

Each tutorial teaches one feature on a model from a publication, and checks that Qinetic reproduces it.

```bash
qkt run tutorials/02_thermal_hall/input.toml -o results/tutorial_02
python tutorials/02_thermal_hall/check.py results/tutorial_02      # table: Qinetic vs publication
```

Every folder has `input.toml` (commented), `README.md` (goal, commands, what to look at, try next) and `check.py`.
Two modes (details in `docs/developer.md`):

* **quick mode = regression in CI** (`QKT_QUICK=1`, part of the default `pytest`): the same code on coarse grids
  (`quick.toml`, `pick(full, quick)`), compared with the stored values of the same quick run (`golden_quick.json`).
  It says that nothing is broken, not that the paper is reproduced. Seconds per tutorial.
* **full mode = paper-level, optional** (the default when you run a script by hand): compared with the publication.
  Minutes to an hour per tutorial; run it when you want the fine results.

```bash
pytest tests/test_tutorials.py                     # quick mode, every tutorial
pytest -m slow tests/test_tutorials.py             # full mode, paper level (hours; on the cluster)
python tools/update_golden.py 36                   # after an intended change: new golden values of tutorial 36
```

| # | feature | publication |
|---|---|---|
| [01](01_bands_and_topology) | input file, bands, Chern numbers | Owerre, JAP 120, 043903 (2016) |
| [02](02_thermal_hall) | thermal Hall κ_xy(T) | Owerre (2016), Eq. 12 |
| [03](03_spin_nernst) | spin Nernst effect of an antiferromagnet | Zyuzin & Kovalev, PRL 117, 217203 (2016) |
| [04](04_lattices_and_orders) | lattices, presets, non-collinear orders, physical units | Mook, Henk & Mertig, PRB 89, 134409 (2014) |
| [05](05_second_order) | second-order responses, symmetry analysis | Kondo & Akagi, PRR 4, 013186 (2022) |
| [06](06_multilayers_and_strain) | bilayers, sliding, strain | Ghader, NJP 23, 053022 (2021) |
| [07](07_light) | dc photocurrents (striction, Aharonov–Casher, Zeeman) | Fujiwara, Kitamura & Morimoto, PRB 107, 064403 (2023) |
| [08](08_phonons_and_polarons) | phonons, magnon polarons | Go, Kim & Lee, PRL 123, 237207 (2019) |
| [09](09_field_sweep_spin_flop) | field-relaxed orders, spin flop | Neumann et al., arXiv:2109.00278 |
| [10](10_finite_geometries) | ribbon, torus, flake | Sáez, Qaiumzadeh & Troncoso (2026) |
| [11](11_neutron_scattering) | neutron structure factor | Anderson, Phys. Rev. 86, 694 (1952) |
| [12](12_nv_relaxometry) | NV relaxometry | Chatterjee et al., PRB 99, 104425 (2019) |
| [13](13_nonlocal_and_spin_seebeck) | nonlocal Pt strips, spin Seebeck; temperature sweep with microscopic τ(T) (LSSE peak vs thickness); 3D YIG model | Cornelissen et al., PRB 94, 014412 (2016); Kikkawa et al., PRB 92, 064413 (2015) |
| [14](14_edge_accumulation) | edge spin accumulation | Zhang & Cheng, PR Applied 16, 034035 (2021) |
| [15](15_lockin_2omega) | lock-in 2ω detection | Hirata et al., arXiv:2507.03249 (2025) |
| [16](16_thz_photodetection) | THz photodetection with Pt | Vaidya et al., Science 368, 160 (2020) |
| [17](17_python_api) | Python API, parameter sweeps | Owerre (2016) |
| [18](18_electrons_haldane) | electrons: quantum Hall effect, Wiedemann–Franz | Haldane, PRL 61, 2015 (1988); TKNN (1982) |
| [19](19_nonlinear_hall) | electrons: nonlinear Hall effect | Sodemann & Fu, PRL 115, 216806 (2015); Chubukov & Frenkel, PRB 52, 9760 (1995); Matsumoto & Murakami, PRL 106, 197202 (2011) |
| [20](20_polarization_wilson_loops) | Zak phase, Wilson loops, polarization | Liu & Wakabayashi, PRL 118, 076803 (2017) |
| [21](21_phonon_hall_chirality) | phonons: Raman term, phonon Hall, angular momentum | Zhang et al., PRL 105, 225901 (2010); Zhang & Niu, PRL 112, 085503 (2014) |
| [22](22_thouless_pump) | Thouless pump: quantized adiabatic transport | Thouless, PRB 27, 6083 (1983) |
| [23](23_spin_resolved_polarization) | spin-resolved polarization, 1D multiferroic | Saez et al., PRL 131, 226801 (2023) |
| [24](24_2d_multiferroic) | 2D topological multiferroic | Vergara et al., Research Square (2024) |
| [25](25_ferroelectric_magnon_valley) | magnons: valley, orbital and nonlinear Hall, ferroelectric switching | Du et al., APL 128, 152901 (2026) |
| [26](26_corner_states) | fermions: spin-polarized corner states of a finite flake | Vergara et al., preprint (2024) |
| [27](27_landauer_edge_transport) | Landauer transport: chiral edge channels and disorder, Wiedemann-Franz | Haldane model; Caroli et al. 1971 |
| [28](28_kitaev_chain_majoranas) | superconductors: Majorana zero modes, Andreev conductance, half-quantized thermal Hall | Kitaev 2001; Law, Lee, Ng 2009 |
| [29](29_floquet_light) | Floquet: photo-induced Chern bands and Hall effect of magnons and graphene | Oka, Aoki 2009; Owerre 2017 |
| [30](30_majorana_nanowire_josephson) | Majorana nanowire and Josephson junctions: V_z = √(Δ²+μ²) transition, end modes, 2e²/h, Andreev levels and current, 4π-periodic topological junction | Lutchyn, Sau, Das Sarma 2010; Oreg, Refael, von Oppen 2010; Beenakker 1991 |
| [31](31_mean_field_bcs_hubbard) | Self-consistent mean field: BCS superconductor (U < 0), Stoner and Néel magnets (U > 0) | BCS 1957; Tinkham; Stoner 1938; Hirsch PRB 31, 4403 (1985) |
| [32](32_hall_bar_multiterminal) | Hall bars: multi-terminal Landauer-Büttiker, quantized R_xy and R_xx = 0, Hofstadter plateaus, Onsager reciprocity | Qi-Wu-Zhang, Haldane, Hofstadter; Büttiker 1986, 1988; TKNN 1982 |
| [33](33_interspecies_collisions) | Collisions between species: electron–magnon (s-d) and magnon–phonon (exchange striction) rates, linearized two-species Boltzmann operator, magnon drag and Onsager reciprocity | Ziman (1960); Allen, PRB 17, 3725 (1978); Streib et al., PRB 99, 184442 (2019) |
| [34](34_magnon_bec_josephson) | Magnon BEC (no BEC in 2D, ζ(3/2) critical density, films) and magnon Josephson effects: dc I_c sin Δφ, plasma oscillations, self-trapping, ac ω_J = ΔB | Demokritov et al. 2006; Smerzi et al. PRL 79, 4950 (1997); Troncoso & Núñez 2014; Nakata et al. 2014 |
| [35](35_hbn_chiral_phonons) | Chiral phonons of hBN: valley-contrasting angular momentum, circular modes on one sublattice, C₃ pseudo angular momentum (Zhang–Niu Fig. 1c), J = 0 with time reversal, J = Σu×u̇ ≠ 0 with a Raman term | Zhang & Niu, PRL 112, 085503 (2014); PRL 115, 115502 (2015) |
| [36](36_magnon_viscosity) | Viscosity of 2D magnon fluids: symmetry classes of η_ijkl, shear viscosity from two-magnon collisions (maximum at k_BT ≈ 1.75 Sκ_z), intrinsic and skew-scattering Hall viscosity of the topological honeycomb magnet | Sáez and Troncoso, in preparation; Avron 1998; Bradlyn, Goldstein, Read 2012 |
| [37](37_afm_collisions) | Collisions between species in a Néel antiferromagnet: Bogoliubov magnons (α, β), normal/anomalous/pair magnon–phonon processes, Cherenkov and equipartition rates, magnon drag of an AFM metal against the ideal-drag limit, spin-resolved drag | Colpa, Physica A 93, 327 (1978); Streib et al., PRB 99, 184442 (2019); Watzman et al., PRB 94, 144407 (2016) |
| [38](38_viscosity_afm_kagome) | Viscosity beyond shear: bulk ζ_B and rotational η_R from magnon collisions, intrinsic Hall viscosity of the kagome magnet, Bogoliubov viscosity of the Néel AFM (η_H odd in B, zero by PT) | Sáez and Troncoso, in preparation; Mook, Henk, Mertig, PRB 89, 134409 (2014); Matsumoto, Shindou, Murakami, PRB 89, 054420 (2014) |
| [39](39_magnon_interactions) | Magnon–magnon interactions: Hartree–Fock (1/S) at finite T, four-magnon Born rate, three-magnon decay of the 120° triangular AFM | Oguchi, Phys. Rev. 117, 117 (1960); Dyson (1956); Chernyshev & Zhitomirsky, PRB 79, 144416 (2009) |
| [40](40_noncollinear_magnons) | Non-collinear magnons: 120° state, single-q spirals, canted AFM, skyrmion crystal (Chern numbers, κ_xy) | Toth & Lake, JPCM 27, 166002 (2015); Roldán-Molina, Nunez & Fernández-Rossier, NJP 18, 045015 (2016) |
| [41](41_dipolar_yig_film_bec) | Dipolar magnons (Ewald sums, films): Kittel, Damon–Eshbach and backward-volume branches of a YIG film, the two minima ±k_min, the magnon gas and condensate of the two pockets | Kalinikos & Slavin, J. Phys. C 19, 7013 (1986); Demokritov et al., Nature 443, 430 (2006) |
| [42](42_spin_pumping_ishe) | Spin pumping and inverse spin Hall effect: Py\|Pt voltage, Gilbert damping enhancement, pumping from LSWT modes of ferro- and antiferromagnets | Tserkovnyak, Brataas & Bauer, PRL 88, 117601 (2002); Mosendz et al., PRL 104, 046601 (2010); Cheng et al., PRL 113, 057601 (2014) |
| [43](43_photogalvanic_shift_injection) | Fermions: shift and injection photocurrents, quantized circular photogalvanic effect of a Weyl node; degenerate bands: non-Abelian shift/injection in a PT antiferromagnet | Sipe & Shkrebtii, PRB 61, 5337 (2000); de Juan et al., Nat. Commun. 8, 15995 (2017) |
| [44](44_parameter_fitting) | Fitting J, D, K, B to INS dispersions and κ_xy(T), error bars from the Jacobian (synthetic round trip); MnPS3 from published neutron data, D2 bound | least squares (Numerical Recipes §15.5) |
| [45](45_first_principles_imports) | Wannier90 (hr.dat, centres, cell) and phonopy (phonopy.yaml, FORCE_CONSTANTS) imports; 3D Wannier90 and phonopy imports | Mostofi et al., CPC 185, 2309 (2014); Togo & Tanaka, Scr. Mater. 108, 1 (2015) |
| [46](46_impurity_extrinsic_hall) | Impurity scattering: Born rates, Boltzmann transport times, extrinsic anomalous Hall (side jump, anomalous distribution, skew) of Dirac fermions and magnons | Sinitsyn et al., PRB 75, 045315 (2007) |
| [47](47_microscopic_lifetimes) | Microscopic lifetimes τ_n(k): impurities and Gilbert damping of Néel-AFM magnons, τ_n(k) in κ_xx and the nonlinear κ⁽²⁾, Matthiessen vs full Boltzmann; electron–phonon Bloch–Grüneisen; phonon Tamura, Casimir and three-phonon scattering; Fröhlich polar-optical scattering and phonon drag (Herring); flexural ZA phonons and the reflection selection rule; phonon drag with lattice phonons; flexural, optical-DP, screened and magnon drag | Gilbert, IEEE TMAG 40, 3443 (2004); Kamra et al., PRB 98, 184402 (2018); Callaway, PR 113, 1046 (1959); Hwang & Das Sarma, PRB 77, 115449 (2008); Tamura, PRB 27, 858 (1983); Herring, PR 96, 1163 (1954); Lindsay, Broido & Mingo, PRB 82, 115427 (2010) |
| [48](48_surface_interface_accumulation) | Accumulation at surfaces and interfaces: drift-diffusion with relaxation lengths and interface conductances (spin, orbital, heat, charge), SMR, kinetic ribbon vs drift-diffusion, net second-order heat through a cut of the strained Néel AFM | Zhang, PRL 85, 393 (2000); Valet & Fert, PRB 48, 7099 (1993); Chen et al., PRB 87, 144411 (2013); Liu et al., PRL 106, 036601 (2011); Cornelissen et al., PRB 94, 014412 (2016) |
| [49](49_bethe_salpeter_bound_states) | Two-particle problems: exact two-magnon bound states (Bethe, Wortis, single-ion), B1g two-magnon Raman with final-state interactions, 2D Dirac/Keldysh excitons with valley selection rules, RPA (Stoner, Néel, 2D plasmon), exciton Berry curvature at finite Q and the exciton valley Hall effect | Bethe; Wortis; Silberglitt–Torrance; Canali–Girvin; Chubukov–Frenkel; Keldysh; Yao–Xiao–Niu; Stoner; Stern; Yao–Niu PRL 101, 106401 (2008); Zhou et al. PRL 115, 166803 (2015) |
| [50](50_finite_frequency) | Finite frequency: optical conductivity (Drude, interband, Pauli blocking, f-sum rule, Kramers–Kronig), AC Hall σ_xy(ω), antiferromagnetic resonance and selection rules, two-magnon continuum, nonlinear Hall at 2ω and rectified; two-magnon line with final-state interactions; AC thermal Hall with magnetization currents; thermal second order with τ_n(k); `[ac]` input table | Falkovsky & Varlamov, EPJB 56, 281 (2007); Tse & MacDonald, PRL 105, 057401 (2010); Keffer & Kittel, PR 85, 329 (1952); Sodemann & Fu, PRL 115, 216806 (2015) |
| [51](51_torques_and_orbitronics) | Spin-orbit torques (field-like Boltzmann, damping-like intrinsic), Edelstein and orbital Edelstein effects, spin/orbital Hall conductivities of multi-orbital models (importer for first-principles tables), orbital pumping with ISHE + IOHE detection and AMR rectification separated by angle, orbital torque through L·S, magnon spin-transfer torque and switching; orbital-to-spin conversion of real Fe/Ni d bands (Slater–Koster) | Manchon & Zhang, PRB 78, 212405 (2008); Kurebayashi et al., Nat. Nanotech. 9, 211 (2014); Li et al., PRB 91, 134402 (2015); Go, Jo, Kim & Lee, PRL 121, 086602 (2018); Go et al., PRB 111, L140409 (2025); Keller et al., Nano Lett. 25, 13462 (2025); Lee et al., Nat. Commun. 12, 6710 (2021); Wang et al., Science 366, 1125 (2019); Shi & Papaconstantopoulos, PRB 70, 205101 (2004) |
| [52](52_time_dependent_dynamics) | Real-time kinetics: eigenmodes and conservation laws of the collision operator, impulse response = AC response, density matrix in real time; pump-probe two- and three-temperature models and M3TM with the microscopic electron–phonon coupling (Holstein); magnons after a pump (four-magnon thermalization, magnon chemical potential, Gilbert relaxation); shift and injection currents in a light pulse; nonlinear thermalization of AFM magnons (two chemical potentials, then one) and phonons (drifting Planck, Callaway drift decay); M3TM of real ferromagnets, refined M3TM (Roth 2012) | Anisimov et al. 1974; Allen, PRL 59, 1460 (1987); Beaurepaire et al., PRL 76, 4250 (1996); Koopmans et al., Nat. Mater. 9, 259 (2010); Demokritov et al. 2006; Cornelissen et al., PRB 94, 014412 (2016); Sipe & Shkrebtii, PRB 61, 5337 (2000); Cepellotti et al., Nat. Commun. 6, 6400 (2015); Koopmans et al., Nat. Mater. 9, 259 (2010); Roth et al., PRX 2, 021006 (2012); Lin, Zhigilei & Celli, PRB 77, 075133 (2008) |
| [53](53_fleur_wannier_bridge) | FLEUR wannierlib import: full position matrix, spin/orbital/SOC operators, collinear 2N + SOC; anomalous Hall conductivity of bcc Fe by Wannier interpolation, Fermi-level sweep against a reference, effect of the A(R) terms | Wang, Yates, Souza & Vanderbilt, PRB 74, 195118 (2006); Yao et al., PRL 92, 037204 (2004); Lopez et al., PRB 85, 014435 (2012) |
| [54](54_arpes_kink_polarons) | Virtual ARPES: electron–phonon kink (Engelsberg–Schrieffer), self-energy read from MDCs with resolution, Fröhlich polaron replica bands | Engelsberg & Schrieffer, PR 131, 993 (1963); Damascelli et al., RMP 75, 473 (2003); Moser et al., PRL 110, 196403 (2013) |
| [55](55_brillouin_light_scattering) | Brillouin light scattering of a YIG film: Damon–Eshbach line, Stokes/anti-Stokes thermal ratio, magneto-optical selection, surface asymmetry | Kalinikos & Slavin, J. Phys. C 19, 7013 (1986); Wettling, Cottam & Sandercock, J. Phys. C 8, 211 (1975); Camley, Grünberg & Mayr, PRB 26, 2609 (1982) |
| [56](56_eels_plasmons) | Virtual EELS of a 2D electron gas: RPA loss function, √q plasmon, Landau damping threshold, f-sum rule | Stern, PRL 18, 546 (1967); Pines & Nozières (1966) |
| [57](57_optics_raman_stm) | Lab spectra: exciton absorbance (2D Elliott, Dirac valleys, MoS₂-like), two-magnon Raman in cm⁻¹, STM dI/dV of a BCS superconductor (Dynes) | Shinada & Sugano, JPSJ 21, 1936 (1966); Berkelbach et al., PRB 88, 045318 (2013); Dynes et al., PRL 41, 1509 (1978) |
| [58](58_phonon_transport_experiments) | Virtual phonon experiments: 3ω method (Cahill slope, Morelli–Heremans–Slack Si substrate: 151 vs ≈150 W/mK), thermal Hall bar (ΔT_y, inversion, Hall angle of a Raman phonon model), chiral phonon Zeeman splitting (Juraschek–Spaldin moment, Lorentz-force equations of motion) | Cahill, Rev. Sci. Instrum. 61, 802 (1990); Li et al., PRL 124, 105901 (2020); Grissonnanche et al., Nature 571, 376 (2019); Morelli, Heremans & Slack, PRB 66, 195304 (2002); Juraschek & Spaldin, PRMaterials 3, 064405 (2019); Baydin et al., PRL 128, 075901 (2022) |
| [59](59_electron_transport_experiments) | Virtual electron experiments: nonlinear Hall effect with a lock-in (V₂ω ∝ I², τ-independent ratio, Berry curvature dipole in Å); anomalous Hall of bcc Fe from the FLEUR Wannier σ_xy (ρ_xy, Hall voltage of a film) | Sodemann & Fu, PRL 115, 216806 (2015); Ma et al., Nature 565, 337 (2019); Kang et al., Nat. Mater. 18, 324 (2019); Dheer, Phys. Rev. 156, 637 (1967); Yao et al., PRL 92, 037204 (2004) |
| [60](60_spin_orbital_ultrafast_experiments) | Harmonic Hall SOT measurement (Rashba torques → effective fields → 1ω/2ω voltages → Hayashi analysis with planar Hall correction); Kerr microscopy of orbital accumulation in Ti; TR-MOKE of Ni (3TM, M3TM, probe averaging) | Garello et al., Nat. Nanotechnol. 8, 587 (2013); Hayashi et al., PRB 89, 144425 (2014); Choi et al., Nature 619, 52 (2023); Beaurepaire et al., PRL 76, 4250 (1996); Koopmans et al., Nat. Mater. 9, 259 (2010) |
| [61](61_kitaev_majorana_thermal_hall) | Kitaev honeycomb Majoranas (flux-free): Majorana gap 6√3κ, Chern number, half-quantized thermal Hall plateau κ_xy/T = ½(π/6)k_B²/ħ vs α-RuCl₃ | Kitaev, Ann. Phys. 321, 2 (2006); Nasu, Yoshitake & Motome, PRL 119, 127204 (2017); Kasahara et al., Nature 559, 227 (2018) |
| [62](62_magnon_polarons_lsse) | Magnon polarons in the spin Seebeck effect of YIG (Flebus et al. Boltzmann theory): TA/LA touching fields, golden-rule polaron lifetimes, ζ, σ, λ_n, LSSE peak; why a diffusive film gives a dip | Kikkawa et al., PRL 117, 207203 (2016); Flebus et al., PRB 95, 144420 (2017) |
| [63](63_phonon_dislocation_scattering) | Phonon–dislocation scattering: Klemens core (ω³) and strain (ω) vs Carruthers channels, κ(T) with dislocations, GaN κ vs dislocation density | Klemens, Proc. Phys. Soc. A 68, 1113 (1955); Carruthers, PR 114, 995 (1959); Sun et al., Nat. Mater. 18, 136 (2019); Mion et al., APL 89, 092123 (2006) |

The full comparisons (more parameters, convergence, discrepancies with the papers) are in `benchmarks/`.
