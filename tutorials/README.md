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

Lessons go from easy to hard. Folder numbers are permanent identifiers; the lesson number gives the order.

### ![](https://img.shields.io/badge/LEVEL%200-INSTALL-7F8EA3?style=for-the-badge) &nbsp;◔ five minutes

| lesson | # | feature | publication |
|:---:|---|---|---|
| **0.1** | 🛠️ [00](00_install) | installation, the test suite, a first `qkt bands`, running on a SLURM cluster | Bloch, Z. Phys. 61, 206 (1930) |

### ![](https://img.shields.io/badge/LEVEL%201-FIRST%20STEPS-2CA25F?style=for-the-badge) &nbsp;●○○○○○

| lesson | # | feature | publication |
|:---:|---|---|---|
| **1.1** | 🧲 [01](01_bands_and_topology) | input file, bands, Chern numbers | Owerre, JAP 120, 043903 (2016) |
| **1.2** | 🧲 [04](04_lattices_and_orders) | lattices, presets, non-collinear orders, physical units | Mook, Henk & Mertig, PRB 89, 134409 (2014) |
| **1.3** | 🐍 [17](17_python_api) | Python API, parameter sweeps | Owerre (2016) |
| **1.4** | 🧲 [02](02_thermal_hall) | thermal Hall κ_xy(T) | Owerre (2016), Eq. 12 |
| **1.5** | ⚡ [18](18_electrons_haldane) | electrons: quantum Hall effect, Wiedemann–Franz | Haldane, PRL 61, 2015 (1988); TKNN (1982) |
| **1.6** | 🔬 [11](11_neutron_scattering) | neutron structure factor | Anderson, Phys. Rev. 86, 694 (1952) |

### ![](https://img.shields.io/badge/LEVEL%202-LINEAR%20RESPONSE%20%26%20TOPOLOGY-2166AC?style=for-the-badge) &nbsp;●●○○○○

| lesson | # | feature | publication |
|:---:|---|---|---|
| **2.1** | 🧲 [03](03_spin_nernst) | spin Nernst effect of an antiferromagnet | Zyuzin & Kovalev, PRL 117, 217203 (2016) |
| **2.2** | 🧲 [09](09_field_sweep_spin_flop) | field-relaxed orders, spin flop | Neumann et al., arXiv:2109.00278 |
| **2.3** | 🧲 [06](06_multilayers_and_strain) | bilayers, sliding, strain | Ghader, NJP 23, 053022 (2021) |
| **2.4** | 🧲 [10](10_finite_geometries) | ribbon, torus, flake | Sáez, Qaiumzadeh & Troncoso (2026) |
| **2.5** | ⚡ [20](20_polarization_wilson_loops) | Zak phase, Wilson loops, polarization | Liu & Wakabayashi, PRL 118, 076803 (2017) |
| **2.6** | ⚡ [22](22_thouless_pump) | Thouless pump: quantized adiabatic transport | Thouless, PRB 27, 6083 (1983) |
| **2.7** | 🎵 [21](21_phonon_hall_chirality) | phonons: Raman term, phonon Hall, angular momentum | Zhang et al., PRL 105, 225901 (2010); Zhang & Niu, PRL 112, 085503 (2014) |
| **2.8** | 🎵 [35](35_hbn_chiral_phonons) | Chiral phonons of hBN: valley-contrasting angular momentum, circular modes on one sublattice, C₃ pseudo angular momentum (Zhang–Niu Fig. 1c), J = 0 with time reversal, J = Σu×u̇ ≠ 0 with a Raman term | Zhang & Niu, PRL 112, 085503 (2014); PRL 115, 115502 (2015) |
| **2.9** | ⚡ [26](26_corner_states) | fermions: spin-polarized corner states of a finite flake | Vergara et al., preprint (2024) |
| **2.10** | ⚡ [27](27_landauer_edge_transport) | Landauer transport: chiral edge channels and disorder, Wiedemann-Franz | Haldane model; Caroli et al. 1971 |
| **2.11** | ⚡ [32](32_hall_bar_multiterminal) | Hall bars: multi-terminal Landauer-Büttiker, quantized R_xy and R_xx = 0, Hofstadter plateaus, Onsager reciprocity | Qi-Wu-Zhang, Haldane, Hofstadter; Büttiker 1986, 1988; TKNN 1982 |

### ![](https://img.shields.io/badge/LEVEL%203-NONLINEAR%2C%20LIGHT%2C%20LAB-8E5CC4?style=for-the-badge) &nbsp;●●●○○○

| lesson | # | feature | publication |
|:---:|---|---|---|
| **3.1** | 🧲 [05](05_second_order) | second-order responses, symmetry analysis | Kondo & Akagi, PRR 4, 013186 (2022) |
| **3.2** | ⚡ [19](19_nonlinear_hall) | electrons: nonlinear Hall effect | Sodemann & Fu, PRL 115, 216806 (2015); Chubukov & Frenkel, PRB 52, 9760 (1995); Matsumoto & Murakami, PRL 106, 197202 (2011) |
| **3.3** | 💡 [07](07_light) | dc photocurrents (striction, Aharonov–Casher, Zeeman) | Fujiwara, Kitamura & Morimoto, PRB 107, 064403 (2023) |
| **3.4** | 💡 [29](29_floquet_light) | Floquet: photo-induced Chern bands and Hall effect of magnons and graphene | Oka, Aoki 2009; Owerre 2017 |
| **3.5** | 💡 [43](43_photogalvanic_shift_injection) | Fermions: shift and injection photocurrents, quantized circular photogalvanic effect of a Weyl node; degenerate bands: non-Abelian shift/injection in a PT antiferromagnet | Sipe & Shkrebtii, PRB 61, 5337 (2000); de Juan et al., Nat. Commun. 8, 15995 (2017) |
| **3.6** | 🔬 [12](12_nv_relaxometry) | NV relaxometry | Chatterjee et al., PRB 99, 104425 (2019) |
| **3.7** | 🔬 [13](13_nonlocal_and_spin_seebeck) | nonlocal Pt strips, spin Seebeck; temperature sweep with microscopic τ(T) (LSSE peak vs thickness); 3D YIG model | Cornelissen et al., PRB 94, 014412 (2016); Kikkawa et al., PRB 92, 064413 (2015) |
| **3.8** | 🔬 [14](14_edge_accumulation) | edge spin accumulation | Zhang & Cheng, PR Applied 16, 034035 (2021) |
| **3.9** | 🔬 [15](15_lockin_2omega) | lock-in 2ω detection | Hirata et al., arXiv:2507.03249 (2025) |
| **3.10** | 🔬 [16](16_thz_photodetection) | THz photodetection with Pt | Vaidya et al., Science 368, 160 (2020) |
| **3.11** | 🔬 [55](55_brillouin_light_scattering) | Brillouin light scattering of a YIG film: Damon–Eshbach line, Stokes/anti-Stokes thermal ratio, magneto-optical selection, surface asymmetry | Kalinikos & Slavin, J. Phys. C 19, 7013 (1986); Wettling, Cottam & Sandercock, J. Phys. C 8, 211 (1975); Camley, Grünberg & Mayr, PRB 26, 2609 (1982) |
| **3.12** | 🔬 [54](54_arpes_kink_polarons) | Virtual ARPES: electron–phonon kink (Engelsberg–Schrieffer), self-energy read from MDCs with resolution, Fröhlich polaron replica bands | Engelsberg & Schrieffer, PR 131, 993 (1963); Damascelli et al., RMP 75, 473 (2003); Moser et al., PRL 110, 196403 (2013) |
| **3.13** | 🔬 [56](56_eels_plasmons) | Virtual EELS of a 2D electron gas: RPA loss function, √q plasmon, Landau damping threshold, f-sum rule | Stern, PRL 18, 546 (1967); Pines & Nozières (1966) |
| **3.14** | 🔬 [57](57_optics_raman_stm) | Lab spectra: exciton absorbance (2D Elliott, Dirac valleys, MoS₂-like), two-magnon Raman in cm⁻¹, STM dI/dV of a BCS superconductor (Dynes) | Shinada & Sugano, JPSJ 21, 1936 (1966); Berkelbach et al., PRB 88, 045318 (2013); Dynes et al., PRL 41, 1509 (1978) |
| **3.15** | 🔬 [58](58_phonon_transport_experiments) | Virtual phonon experiments: 3ω method (Cahill slope, Morelli–Heremans–Slack Si substrate: 151 vs ≈150 W/mK), thermal Hall bar (ΔT_y, inversion, Hall angle of a Raman phonon model), chiral phonon Zeeman splitting (Juraschek–Spaldin moment, Lorentz-force equations of motion) | Cahill, Rev. Sci. Instrum. 61, 802 (1990); Li et al., PRL 124, 105901 (2020); Grissonnanche et al., Nature 571, 376 (2019); Morelli, Heremans & Slack, PRB 66, 195304 (2002); Juraschek & Spaldin, PRMaterials 3, 064405 (2019); Baydin et al., PRL 128, 075901 (2022) |
| **3.16** | 🔬 [59](59_electron_transport_experiments) | Virtual electron experiments: nonlinear Hall effect with a lock-in (V₂ω ∝ I², τ-independent ratio, Berry curvature dipole in Å); anomalous Hall of bcc Fe from the FLEUR Wannier σ_xy (ρ_xy, Hall voltage of a film) | Sodemann & Fu, PRL 115, 216806 (2015); Ma et al., Nature 565, 337 (2019); Kang et al., Nat. Mater. 18, 324 (2019); Dheer, Phys. Rev. 156, 637 (1967); Yao et al., PRL 92, 037204 (2004) |
| **3.17** | 🔬 [60](60_spin_orbital_ultrafast_experiments) | Harmonic Hall SOT measurement (Rashba torques → effective fields → 1ω/2ω voltages → Hayashi analysis with planar Hall correction); Kerr microscopy of orbital accumulation in Ti; TR-MOKE of Ni (3TM, M3TM, probe averaging) | Garello et al., Nat. Nanotechnol. 8, 587 (2013); Hayashi et al., PRB 89, 144425 (2014); Choi et al., Nature 619, 52 (2023); Beaurepaire et al., PRL 76, 4250 (1996); Koopmans et al., Nat. Mater. 9, 259 (2010) |

### ![](https://img.shields.io/badge/LEVEL%204-INTERACTIONS%20%26%20COLLISIONS-EE6A33?style=for-the-badge) &nbsp;●●●●○○

| lesson | # | feature | publication |
|:---:|---|---|---|
| **4.1** | 🎵 [08](08_phonons_and_polarons) | phonons, magnon polarons | Go, Kim & Lee, PRL 123, 237207 (2019) |
| **4.2** | 🧲 [39](39_magnon_interactions) | Magnon–magnon interactions: Hartree–Fock (1/S) at finite T, four-magnon Born rate, three-magnon decay of the 120° triangular AFM | Oguchi, Phys. Rev. 117, 117 (1960); Dyson (1956); Chernyshev & Zhitomirsky, PRB 79, 144416 (2009) |
| **4.3** | 🧲 [40](40_noncollinear_magnons) | Non-collinear magnons: 120° state, single-q spirals, canted AFM, skyrmion crystal (Chern numbers, κ_xy) | Toth & Lake, JPCM 27, 166002 (2015); Roldán-Molina, Nunez & Fernández-Rossier, NJP 18, 045015 (2016) |
| **4.4** | 🧲 [41](41_dipolar_yig_film_bec) | Dipolar magnons (Ewald sums, films): Kittel, Damon–Eshbach and backward-volume branches of a YIG film, the two minima ±k_min, the magnon gas and condensate of the two pockets | Kalinikos & Slavin, J. Phys. C 19, 7013 (1986); Demokritov et al., Nature 443, 430 (2006) |
| **4.5** | 🧲 [42](42_spin_pumping_ishe) | Spin pumping and inverse spin Hall effect: Py\|Pt voltage, Gilbert damping enhancement, pumping from LSWT modes of ferro- and antiferromagnets | Tserkovnyak, Brataas & Bauer, PRL 88, 117601 (2002); Mosendz et al., PRL 104, 046601 (2010); Cheng et al., PRL 113, 057601 (2014) |
| **4.6** | ⚡ [46](46_impurity_extrinsic_hall) | Impurity scattering: Born rates, Boltzmann transport times, extrinsic anomalous Hall (side jump, anomalous distribution, skew) of Dirac fermions and magnons | Sinitsyn et al., PRB 75, 045315 (2007) |
| **4.7** | 🧲 [47](47_microscopic_lifetimes) | Microscopic lifetimes τ_n(k): impurities and Gilbert damping of Néel-AFM magnons, τ_n(k) in κ_xx and the nonlinear κ⁽²⁾, Matthiessen vs full Boltzmann; electron–phonon Bloch–Grüneisen; phonon Tamura, Casimir and three-phonon scattering; Fröhlich polar-optical scattering and phonon drag (Herring); flexural ZA phonons and the reflection selection rule; phonon drag with lattice phonons; flexural, optical-DP, screened and magnon drag | Gilbert, IEEE TMAG 40, 3443 (2004); Kamra et al., PRB 98, 184402 (2018); Callaway, PR 113, 1046 (1959); Hwang & Das Sarma, PRB 77, 115449 (2008); Tamura, PRB 27, 858 (1983); Herring, PR 96, 1163 (1954); Lindsay, Broido & Mingo, PRB 82, 115427 (2010) |
| **4.8** | 🔗 [33](33_interspecies_collisions) | Collisions between species: electron–magnon (s-d) and magnon–phonon (exchange striction) rates, linearized two-species Boltzmann operator, magnon drag and Onsager reciprocity | Ziman (1960); Allen, PRB 17, 3725 (1978); Streib et al., PRB 99, 184442 (2019) |
| **4.9** | 🧲 [37](37_afm_collisions) | Collisions between species in a Néel antiferromagnet: Bogoliubov magnons (α, β), normal/anomalous/pair magnon–phonon processes, Cherenkov and equipartition rates, magnon drag of an AFM metal against the ideal-drag limit, spin-resolved drag | Colpa, Physica A 93, 327 (1978); Streib et al., PRB 99, 184442 (2019); Watzman et al., PRB 94, 144407 (2016) |
| **4.10** | 🧲 [48](48_surface_interface_accumulation) | Accumulation at surfaces and interfaces: drift-diffusion with relaxation lengths and interface conductances (spin, orbital, heat, charge), SMR, kinetic ribbon vs drift-diffusion, net second-order heat through a cut of the strained Néel AFM | Zhang, PRL 85, 393 (2000); Valet & Fert, PRB 48, 7099 (1993); Chen et al., PRB 87, 144411 (2013); Liu et al., PRL 106, 036601 (2011); Cornelissen et al., PRB 94, 014412 (2016) |
| **4.11** | 🔗 [49](49_bethe_salpeter_bound_states) | Two-particle problems: exact two-magnon bound states (Bethe, Wortis, single-ion), B1g two-magnon Raman with final-state interactions, 2D Dirac/Keldysh excitons with valley selection rules, RPA (Stoner, Néel, 2D plasmon), exciton Berry curvature at finite Q and the exciton valley Hall effect | Bethe; Wortis; Silberglitt–Torrance; Canali–Girvin; Chubukov–Frenkel; Keldysh; Yao–Xiao–Niu; Stoner; Stern; Yao–Niu PRL 101, 106401 (2008); Zhou et al. PRL 115, 166803 (2015) |
| **4.12** | ⚡ [50](50_finite_frequency) | Finite frequency: optical conductivity (Drude, interband, Pauli blocking, f-sum rule, Kramers–Kronig), AC Hall σ_xy(ω), antiferromagnetic resonance and selection rules, two-magnon continuum, nonlinear Hall at 2ω and rectified; two-magnon line with final-state interactions; AC thermal Hall with magnetization currents; thermal second order with τ_n(k); `[ac]` input table | Falkovsky & Varlamov, EPJB 56, 281 (2007); Tse & MacDonald, PRL 105, 057401 (2010); Keffer & Kittel, PR 85, 329 (1952); Sodemann & Fu, PRL 115, 216806 (2015) |
| **4.13** | ⚡ [51](51_torques_and_orbitronics) | Spin-orbit torques (field-like Boltzmann, damping-like intrinsic), Edelstein and orbital Edelstein effects, spin/orbital Hall conductivities of multi-orbital models (importer for first-principles tables), orbital pumping with ISHE + IOHE detection and AMR rectification separated by angle, orbital torque through L·S, magnon spin-transfer torque and switching; orbital-to-spin conversion of real Fe/Ni d bands (Slater–Koster) | Manchon & Zhang, PRB 78, 212405 (2008); Kurebayashi et al., Nat. Nanotech. 9, 211 (2014); Li et al., PRB 91, 134402 (2015); Go, Jo, Kim & Lee, PRL 121, 086602 (2018); Go et al., PRB 111, L140409 (2025); Keller et al., Nano Lett. 25, 13462 (2025); Lee et al., Nat. Commun. 12, 6710 (2021); Wang et al., Science 366, 1125 (2019); Shi & Papaconstantopoulos, PRB 70, 205101 (2004) |
| **4.14** | 🧲 [34](34_magnon_bec_josephson) | Magnon BEC (no BEC in 2D, ζ(3/2) critical density, films) and magnon Josephson effects: dc I_c sin Δφ, plasma oscillations, self-trapping, ac ω_J = ΔB | Demokritov et al. 2006; Smerzi et al. PRL 79, 4950 (1997); Troncoso & Núñez 2014; Nakata et al. 2014 |
| **4.15** | 🌀 [31](31_mean_field_bcs_hubbard) | Self-consistent mean field: BCS superconductor (U < 0), Stoner and Néel magnets (U > 0) | BCS 1957; Tinkham; Stoner 1938; Hirsch PRB 31, 4403 (1985) |
| **4.16** | 🌀 [28](28_kitaev_chain_majoranas) | superconductors: Majorana zero modes, Andreev conductance, half-quantized thermal Hall | Kitaev 2001; Law, Lee, Ng 2009 |
| **4.17** | 🌀 [30](30_majorana_nanowire_josephson) | Majorana nanowire and Josephson junctions: V_z = √(Δ²+μ²) transition, end modes, 2e²/h, Andreev levels and current, 4π-periodic topological junction | Lutchyn, Sau, Das Sarma 2010; Oreg, Refael, von Oppen 2010; Beenakker 1991 |
| **4.18** | 🌀 [61](61_kitaev_majorana_thermal_hall) | Kitaev honeycomb Majoranas (flux-free): Majorana gap 6√3κ, Chern number, half-quantized thermal Hall plateau κ_xy/T = ½(π/6)k_B²/ħ vs α-RuCl₃ | Kitaev, Ann. Phys. 321, 2 (2006); Nasu, Yoshitake & Motome, PRL 119, 127204 (2017); Kasahara et al., Nature 559, 227 (2018) |
| **4.19** | 🧲 [36](36_magnon_viscosity) | Viscosity of 2D magnon fluids: symmetry classes of η_ijkl, shear viscosity from two-magnon collisions (maximum at k_BT ≈ 1.75 Sκ_z), intrinsic and skew-scattering Hall viscosity of the topological honeycomb magnet | Sáez and Troncoso, in preparation; Avron 1998; Bradlyn, Goldstein, Read 2012 |
| **4.20** | 🧲 [38](38_viscosity_afm_kagome) | Viscosity beyond shear: bulk ζ_B and rotational η_R from magnon collisions, intrinsic Hall viscosity of the kagome magnet, Bogoliubov viscosity of the Néel AFM (η_H odd in B, zero by PT) | Sáez and Troncoso, in preparation; Mook, Henk, Mertig, PRB 89, 134409 (2014); Matsumoto, Shindou, Murakami, PRB 89, 054420 (2014) |
| **4.21** | ⚡ [23](23_spin_resolved_polarization) | spin-resolved polarization, 1D multiferroic | Saez et al., PRL 131, 226801 (2023) |
| **4.22** | ⚡ [24](24_2d_multiferroic) | 2D topological multiferroic | Vergara et al., Research Square (2024) |
| **4.23** | 🧲 [25](25_ferroelectric_magnon_valley) | magnons: valley, orbital and nonlinear Hall, ferroelectric switching | Du et al., APL 128, 152901 (2026) |
| **4.24** | 📈 [44](44_parameter_fitting) | Fitting J, D, K, B to INS dispersions and κ_xy(T), error bars from the Jacobian (synthetic round trip); MnPS3 from published neutron data, D2 bound | least squares (Numerical Recipes §15.5) |

### ![](https://img.shields.io/badge/LEVEL%205-REAL%20MATERIALS-C9A227?style=for-the-badge) &nbsp;●●●●●○

| lesson | # | feature | publication |
|:---:|---|---|---|
| **5.1** | 🧪 [45](45_first_principles_imports) | Wannier90 (hr.dat, centres, cell) and phonopy (phonopy.yaml, FORCE_CONSTANTS) imports; 3D Wannier90 and phonopy imports | Mostofi et al., CPC 185, 2309 (2014); Togo & Tanaka, Scr. Mater. 108, 1 (2015) |
| **5.2** | ⚡ [53](53_fleur_wannier_bridge) | FLEUR wannierlib import: full position matrix, spin/orbital/SOC operators, collinear 2N + SOC; anomalous Hall conductivity of bcc Fe by Wannier interpolation, Fermi-level sweep against a reference, effect of the A(R) terms | Wang, Yates, Souza & Vanderbilt, PRB 74, 195118 (2006); Yao et al., PRL 92, 037204 (2004); Lopez et al., PRB 85, 014435 (2012) |
| **5.3** | 🎵 [69](69_ab_initio_phonons_silicon) | Ab initio phonons of Si from phono3py force constants: dispersion vs INS, three-phonon + isotope κ (RTA and full Boltzmann) vs phono3py and experiment, MFP spectrum, transient thermal grating in a 400 nm membrane vs Johnson et al. | Togo, Chaput & Tanaka, PRB 91, 094306 (2015); Li et al., CPC 185, 1747 (2014); Broido et al., APL 91, 231922 (2007); Chaput, PRL 110, 265506 (2013); Esfarjani, Chen & Stokes, PRB 84, 085204 (2011); Johnson et al., PRL 110, 025901 (2013) |
| **5.4** | 🎵 [63](63_phonon_dislocation_scattering) | Phonon–dislocation scattering: Klemens core (ω³) and strain (ω) vs Carruthers channels, κ(T) with dislocations, GaN κ vs dislocation density | Klemens, Proc. Phys. Soc. A 68, 1113 (1955); Carruthers, PR 114, 995 (1959); Sun et al., Nat. Mater. 18, 136 (2019); Mion et al., APL 89, 092123 (2006) |
| **5.5** | 🧲 [62](62_magnon_polarons_lsse) | Magnon polarons in the spin Seebeck effect of YIG (Flebus et al. Boltzmann theory): TA/LA touching fields, golden-rule polaron lifetimes, ζ, σ, λ_n, LSSE peak; why a diffusive film gives a dip | Kikkawa et al., PRL 117, 207203 (2016); Flebus et al., PRB 95, 144420 (2017) |
| **5.6** | 🧲 [68](68_realistic_yig_magnon_transport) | Realistic YIG magnon transport with literature couplings, nothing fitted: magnetoelastic B∥, disorder, Gilbert, four-magnon (Callaway) against film boundaries; σ_m(T), λ_m(T), LSSE peak vs thickness against the data; the σ_m–g_s trade-off of the extraction | Cornelissen, Shan & van Wees, PRB 94, 180402(R) (2016); Kikkawa et al., PRB 92, 064413 (2015); Rückriegel et al., PRB 89, 184413 (2014); Flebus et al., PRB 95, 144420 (2017); Callaway, Phys. Rev. 113, 1046 (1959) |
| **5.7** | 🧲 [70](70_yig_multiband_magnons) | YIG on its full 20-band LSWT spectrum (Princep J1–J6, J3a/J3b geometry): D, optical gap, band top, M(T) vs INS and data; opposite-chirality (β) branches add to σ_m but remove 22 % of the spin Seebeck coefficient and 28 % of the interface pumping at 300 K; umklapp + interbranch four-magnon rates exceed the boundary rate: σ_m(293 K) 3× lower | Princep et al., npj Quantum Mater. 2, 63 (2017); Barker & Bauer, PRL 117, 217201 (2016); Cherepanov, Kolokolov & L'vov, Phys. Rep. 229, 81 (1993); Xie et al., PRB 95, 014423 (2017); Cornelissen, Shan & van Wees, PRB 94, 180402(R) (2016) |
| **5.8** | 🧲 [71](71_yig_number_relaxation_and_extraction) | Magnon-number relaxation of YIG from three-magnon dipolar, magnetoelastic and conversion channels: λ_m(T) without fit (room temperature reproduced, 30 K minimum not); joint σ_m–g_s re-extraction of the nonlocal data | Cornelissen, Shan & van Wees, PRB 94, 180402(R) (2016); Kasuya & LeCraw, PRL 6, 223 (1961); Rezende, Fundamentals of Magnonics (2020); Rückriegel et al., PRB 89, 184413 (2014); Flebus et al., PRB 95, 144420 (2017) |

### ![](https://img.shields.io/badge/LEVEL%206-BEYOND%20BOLTZMANN-C0392B?style=for-the-badge) &nbsp;●●●●●●

| lesson | # | feature | publication |
|:---:|---|---|---|
| **6.1** | ⏱️ [52](52_time_dependent_dynamics) | Real-time kinetics: eigenmodes and conservation laws of the collision operator, impulse response = AC response, density matrix in real time; pump-probe two- and three-temperature models and M3TM with the microscopic electron–phonon coupling (Holstein); magnons after a pump (four-magnon thermalization, magnon chemical potential, Gilbert relaxation); shift and injection currents in a light pulse; nonlinear thermalization of AFM magnons (two chemical potentials, then one) and phonons (drifting Planck, Callaway drift decay); M3TM of real ferromagnets, refined M3TM (Roth 2012) | Anisimov et al. 1974; Allen, PRL 59, 1460 (1987); Beaurepaire et al., PRL 76, 4250 (1996); Koopmans et al., Nat. Mater. 9, 259 (2010); Demokritov et al. 2006; Cornelissen et al., PRB 94, 014412 (2016); Sipe & Shkrebtii, PRB 61, 5337 (2000); Cepellotti et al., Nat. Commun. 6, 6400 (2015); Koopmans et al., Nat. Mater. 9, 259 (2010); Roth et al., PRX 2, 021006 (2012); Lin, Zhigilei & Celli, PRB 77, 075133 (2008) |
| **6.2** | 🌊 [64](64_spacetime_boltzmann_magnons) | Space-time Boltzmann equation: χ(q, ω) with the full collision operator, relaxons, diffusion constant and Einstein relation, diffusive to ballistic D_eff(q), exact relaxation lengths and point/line-source profiles; magnon spin diffusion length of YIG | Cepellotti & Marzari, PRX 6, 041013 (2016); Chiloyan et al., PRB 104, 245424 (2021); Hua & Minnich, PRB 89, 094302 (2014); Cornelissen et al., Nat. Phys. 11, 1022 (2015); Cornelissen et al., PRB 94, 014412 (2016) |
| **6.3** | 🌊 [66](66_transient_grating_and_nonlocal_spacetime) | Space-time transport in experiments: nonlocal Pt/YIG with σ_m, L, λ_m from theory (equals drift diffusion at 300 K, departs with the FMR damping); transient thermal grating in Si membranes (Maznev A(qΛ), Fourier limit, κ_eff(L) vs measurement); magnon spin grating (prediction) | Johnson et al., PRL 110, 025901 (2013); Maznev et al., PRB 84, 195206 (2011); Hua & Minnich, PRB 89, 094302 (2014); Sondheimer, Adv. Phys. 1, 1 (1952); Cornelissen et al., PRB 94, 014412 (2016) |
| **6.4** | 🌊 [65](65_wigner_interband_coherences) | Matrix Wigner equation exact in q with interband coherences: q→0 = QKT ρ⁽¹⁾ (Berry terms), O(q) = Moyal drift, κ_xy with the magnetization current, closed/open ribbons vs real space, Mermin-conserving spin diffusion: decay length √(Dτ_s), coherence correction to D | Simoncelli, Marzari & Mauri, Nat. Phys. 15, 809 (2019); PRX 12, 041011 (2022); Mermin, PRB 1, 2362 (1970); Cornelissen et al., PRB 94, 014412 (2016); Zhang & Cheng, PR Applied 16, 034035 (2021) |
| **6.5** | 🌊 [67](67_full_coherence_collisions) | Full collision operator of populations and coherences in the Wigner equation: population block = Lifetimes, exact spin conservation at any q, Boltzmann = Wigner on populations (= space-time solver to 1e-15), coherence corrections to D and κ_xy vs Γ/Δ, Schur (Nakajima–Zwanzig) self-energy, massive-Dirac extrinsic Hall vs Sinitsyn (stationary vs Redfield Born forms, fourth-order skew) | Culcer, Sekine & MacDonald, PRB 96, 035106 (2017); Sinitsyn et al., PRB 75, 045315 (2007); Simoncelli, Marzari & Mauri, PRX 12, 041011 (2022); Atencia, Xiao & Culcer, PRB 108, L201115 (2023) |
| **6.6** | 🔮 [72](72_keldysh_kubo_bastin_streda) | Green's functions (Keldysh): Kubo-Bastin with analytic energy integrals, Smrčka–Středa surface/sea split, code-to-code vs ju_WIP, Born self-energy + ladder vs Sinitsyn and vs the kinetic theory (stationary Born form = whole ω^(4a); Redfield = 1/3), Γ ~ Δ, insulator with disorder | Bastin et al., J. Phys. Chem. Solids 32, 1811 (1971); Smrčka & Středa, J. Phys. C 10, 2153 (1977); Crépieux & Bruno, PRB 64, 014416 (2001); Sinitsyn et al., PRB 75, 045315 (2007); Merte, Dissertation RWTH Aachen (2025) |
| **6.7** | 🌊 [74](74_yig_magnon_polarons_wigner) | Magnon polarons of YIG with magnon–phonon coherences (matrix Wigner equation, exact in q): coherences off = Flebus Boltzmann, Δ_mp/ħΓ at H_TA, band picture fails only for Γ ≳ 10 Δ_mp (secular coherences miss it), Weyl vs proper spin current vs Cornelissen's f_ζ/f_σ, LSSE peaks vs T vs Kikkawa, finite-q LSSE kernel | Kikkawa et al., PRL 117, 207203 (2016); Cornelissen et al., PRB 96, 104441 (2017); Flebus et al., PRB 95, 144420 (2017); Rückriegel et al., PRB 89, 184413 (2014); Simoncelli, Marzari & Mauri, PRX 12, 041011 (2022); Culcer, Sekine & MacDonald, PRB 96, 035106 (2017); Shi, Zhang, Xiao & Niu, PRL 96, 076604 (2006) |
| **6.8** | 🔮 [73](73_keldysh_second_order_photocurrents) | Green's functions at second order: shift and injection photocurrents with all velocity-gauge vertices, gauge identity, Γ → 0 vs Sipe-Shkrebtii, quantized CPGE of a Weyl node, code to code vs ju_WIP (Keldysh triangle, photoC, wannier90 hr export), the triangle alone misses σ^aaa, Γ ~ gap, dc insulator | Sipe & Shkrebtii, PRB 61, 5337 (2000); Freimuth et al., PRB 94, 144432 (2016); Parker et al., PRB 99, 045121 (2019); de Juan et al., Nat. Commun. 8, 15995 (2017); Zhang et al., PRB 97, 241118(R) (2018); Merte, Dissertation RWTH Aachen (2025) |
| **6.9** | 🔮 [75](75_keldysh_bosons_magnon_hall) | Green's functions for magnons (BdG metric): Keldysh κ_xy and spin Nernst with broadening, Smrčka–Středa moments of the Bose function; Γ → 0 = Matsumoto–Murakami, O(Γ²) departure; Gilbert and Born self-energies, spectral function, linewidths vs Kamra et al. and YIG FMR; one Σ for spectroscopy and transport (full Σ of Bogoliubov magnets left open) | Matsumoto & Murakami, PRL 106, 197202 (2011); Qin, Niu & Shi, PRL 107, 236601 (2011); Smrčka & Středa, J. Phys. C 10, 2153 (1977); Colpa, Physica A 93, 327 (1978); Kamra et al., PRB 98, 184402 (2018); Klingler et al., APL 110, 092409 (2017); Zyuzin & Kovalev, PRL 117, 217203 (2016) |


The full comparisons (more parameters, convergence, discrepancies with the papers) are in `benchmarks/`.
