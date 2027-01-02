# Changelog

## Unreleased (1.2.0)

* The tutorials are now a path of lessons from easy to hard, in seven levels (install, first steps, linear response
  and topology, nonlinear and light, interactions and collisions, real materials, beyond Boltzmann), shown on the
  front page; folder numbers stay as identifiers. New tutorial 00: installation, the test suite, a first `qkt bands`
  checked against Bloch spin waves, running on a SLURM cluster. Lessons 1.1–1.6, 2.1–2.11, 3.1–3.17 and 4.1–4.24 rewritten as full
  lessons: the physics step by step with equation-level references, the input line by line, real outputs, Python,
  convergence and common mistakes, materials, exercises with solutions.
* Space-time Boltzmann equation (`engines.spacetime`): the linearized band Boltzmann equation with a drift term, exact
  in q, solved for every (q, omega) with the full collision operators (Lifetimes, LinearBoltzmann). Relaxon
  decomposition done once (Cepellotti & Marzari 2016), a fixed-direction pencil giving every |q| at O(n) and the exact
  static Green's function as a sum of exponentials (Chiloyan et al. 2021), and a sparse direct solve as fallback. Gives
  chi(q, omega), relaxon diffusion constants (Einstein relation), D_eff(q) from diffusive to ballistic, relaxation
  lengths, 1D/2D real-space profiles, and conserving relaxation-time operators. (q, omega) points run on parallel.pmap
  with identical results for any number of workers. Checked against Hua & Minnich (2014), LinearBoltzmann/Lifetimes at
  q = 0, and the YIG nonlocal decay (Cornelissen et al. 2015, 2016). Tutorial 64.
* Matrix Wigner equation in Fourier space (`engines.wigner`): rho(r, k) with interband coherences, exact in q, linear
  response at any (q, omega); BdG metric; pluggable collisions (full population operator, relaxation-time coherences,
  Mermin's conserving relaxation); parallel over (q, omega). Reproduces the QKT rho^(1) at q -> 0, the Moyal terms at
  O(q), Matsumoto-Murakami kappa_xy with the magnetization current, and closed ribbons of geometries/realspace
  exponentially in the width; magnon spin decay length sqrt(D tau_s) and the interband-coherence correction to D.
  Tutorial 65.
* Full collision operator of the magnon density matrix (`engines.wigner.FullCollision`): Born-Markov impurity
  scattering (Culcer, Sekine & MacDonald 2017) and the exact LLG Gilbert operator on populations AND interband
  coherences, exact in q, BdG metric; replaces relaxation-time coherences (CoherenceRTA kept as option). Population
  block = Lifetimes to 3e-15; exact local spin conservation at any q; anomalous-distribution source for statistical
  drives. Wigner with drift="linear" equals engines.spacetime to 4e-15 (shared relaxon solver); Nakajima-Zwanzig
  Schur route (exact, and k-local at Boltzmann cost). Massive Dirac extrinsic sigma_xy within 0.3% of Sinitsyn et al.
  (2007). Tutorial 67.
* `transport = "spacetime"` for the nonlocal and spin Seebeck set-ups: sigma_m (relaxon D x chi_N), L and lambda_m
  (longest relaxation length) from the space-time Boltzmann solver instead of inputs (`nonlocal_pt.SpaceTimeTransport`,
  `YIGMagnons.spacetime`, `spacetime_from_grid` for input-file models), and the exact plane-source profile for a
  non-invasive detector (`nonlocal_noninvasive`); drift diffusion stays the default. Input keys `transport`,
  `N_spacetime`. Equal to drift diffusion for YIG at 300 K (4.5e-4); three times longer lambda than drift diffusion
  with the FMR damping. Tutorial 66.
* Transient gratings (`experiments.transient_grating`): grating decay traces and quasi-static D_eff(q) from the
  space-time solver; phonon TTG with the MHS cards (energy-conserving RTA or Callaway, Fuchs-Sondheimer membranes),
  Maznev's A(q Lambda) as a closed-form check, and the magnon spin grating (prediction). Compared with Johnson et al.
  (2013): the MHS phonon defaults underestimate the short-period suppression (Known limitation). Tutorial 66.
* Realistic YIG magnon transport (`experiments.yig_magnons`): `YIGMagnons.literature()` adds the anisotropic
  magnetoelastic two-magnon one-phonon channel (B_par vertex of Rueckriegel et al. 2014; LA/TA1/TA2 weights 4/5, 6/5, 0;
  exact kinematics), Flebus et al. disorder (X = 1e-5 m^3/s^2), Gilbert number relaxation with the FMR alpha, and normal
  four-magnon exchange collisions (Dyson vertex, golden rule) in the Callaway form (also a momentum-conserving operator
  in `YIGMagnons.spacetime`). Nothing fitted; the exchange-striction fit stays available (`calibrate`). Result: a 210 nm
  film is boundary limited, sigma_m(293 K) = 6.5e7 S/m against 5.1e5 S/m extracted (the 293 K signal follows with
  g_s ~ 1.2e12 S/m^2 instead of 1.5e13), sigma_m(5 K)/sigma_m(293 K) = 0.01 against 0.14. Tutorial 68.
* Ab initio phonon transport (`engines.phonon_abinitio`, `inputs.phonopy.load_phono3py`): harmonic and cubic force
  constants from phono3py (fc2/fc3 hdf5), lattice-gauge dynamical matrix, three-phonon scattering in Chaput's symmetric
  form with adaptive (Li et al. 2014) or fixed Gaussian broadening, Tamura isotopes, boundaries; point-group reduction;
  RTA and the full linearized collision operator (normal/umklapp), refinement of the grid around Gamma, MFP spectra;
  LinearBoltzmann-form operators for engines.spacetime / engines.wigner and experiments.transient_grating. Parallel on
  parallel.pmap. Si (phono3py PBEsol example, BSD-3): kappa_RTA and kappa_full equal phono3py on the same grid to
  0.1-0.2 %; TTG in a 400 nm membrane 0.85 at 2.4 um (Debye card 0.955, measured 0.70; the remaining gap is in the
  PBEsol three-phonon MFP spectrum, Known limitation). Tutorial 69.
* Keldysh Green's functions for magnons (tutorial 75, `engines.keldysh_bosons`): Bogoliubov bosons with the metric
  eta; thermal Hall kappa_xy and spin Nernst alpha^s_xy from the Smrcka-Streda moments of the Bose function (vacuum
  subtracted, magnetization current included). Gamma -> 0 equals Matsumoto-Murakami and `responses.linear` to
  rounding; the departure is O(Gamma^2), 1 % at Gamma/gap = 0.05-0.13. Self-energies: wide-band bath, Gilbert, Born
  impurities (on shell, or analytic with its Kramers-Kronig shift); spectral function; on-shell rates equal
  `Lifetimes` to 1e-15; AFM linewidth = alpha A0 (Kamra et al. 2018). The full Sigma of a Bogoliubov magnet in the
  bare bubble is flagged as open (needs vertex corrections). `docs/verification_keldysh.md`: the Keldysh
  verification matrix; `tests/test_keldysh_crosscheck.py`.
* Second-order photocurrents from the Keldysh Green's functions (tutorial 73, `engines.keldysh.photocurrent`): shift
  and injection currents in the velocity gauge with all one-, two- and three-photon vertices (Parker et al. 2019),
  constant broadening as a wide-band bath, analytic energy integrals, Fermi-surface / Fermi-sea split, T > 0, parallel
  with identical results for any number of workers. Gauge identity K(0) = 0 to round-off; Gamma -> 0 gives the
  Sipe-Shkrebtii shift current (4e-4) and the injection current eta/(2 Gamma); quantized CPGE of a Weyl node to 0.1 %
  (de Juan et al. 2017); code to code with ju_WIP (Keldysh triangle and photoC) to 1e-13.
* Magnon polarons with interband coherences (tutorial 74): `engines.wigner_hybrid`, a matrix Wigner solver for
  hybridized bosons with component-resolved Born-Markov damping (full / secular / populations, exact in q), and
  `experiments.yig_polarons`, YIG magnon + Cartesian acoustic phonons with the Kittel coupling (chiral selectivity).
  Coherences off = the Flebus Boltzmann theory to 1e-15. For YIG the band picture holds (coherence corrections
  <= 0.3 % with literature linewidths); it fails only when all rates exceed ~10 Delta_mp, which secular coherences
  miss. The spin-current operator of the non-conserved spin (Weyl vs band/proper) changes the sigma anomaly 3x;
  Cornelissen et al.'s f_zeta/f_sigma < 1 selects the band current.
* Born collision integral in the stationary form (Atencia, Xiao & Culcer 2023, Eq. 2) is now the default of
  ExtrinsicNonlinear/ElectricNonlinear (form="stationary"; form="redfield" keeps the Born-Markov form of <= 1.1).
  Its skew ladder is the whole Gaussian omega^(4a) of Sinitsyn et al. (2007) (Redfield: part (c), 1/3); massive Dirac
  sigma_xy = Sinitsyn to 1.8e-3 at sigma = 0.03, 3e-6 after sigma^2 extrapolation, = Kubo-Streda (engines.keldysh)
  to 1.8e-3. fourth=True adds the (a + b) rates to the Redfield form and to FullCollision. The Fermi-sea sources of the
  electric drive now cancel state by state: a band insulator keeps its clean first-order Hall conductivity with no
  symmetric part (second order: tau^0 still open, strict xfail). Tutorial 47 pins the legacy form; tutorial 67
  section 7 compares all three; tutorial 72 updated.
* Keldysh / Green's-function linear response (`engines.keldysh`): Kubo-Bastin with constant broadening and analytic
  energy integrals, Smrcka-Streda Fermi-surface / Fermi-sea split, Born self-energy (on-shell, with principal part,
  SCBA) from the same impurity channels as the kinetic theory, ladder vertex correction, Fermi sea on the complex
  contour; parallel over k. Checked against the package's Berry-curvature sigma_xy, the quantized Haldane insulator,
  ju_WIP (Merte 2026; Rashba + exchange and a Wannier90-exported Haldane model, to 1e-12) and Sinitsyn et al. (2007)
  (1e-6). Shows that the Born-Markov kinetic equation keeps 1/3 of the Gaussian skew term omega^(4a), and the
  first-order origin of the open insulator Fermi-sea xfail. Tutorial 72.
* Full YIG magnon spectrum (`models.yig_garnet`): the 20 Fe spins of the primitive bcc cell, exchange J1-J6 of
  Princep et al. (2017) with the J3a/J3b split by the threefold axis of the a site, the Saga 1993 set for comparison,
  Zeeman + Kittel dipolar gap; 3D LSWT, Hellmann-Feynman velocities, S^z (chirality) of every branch, LSWT M(T).
  `experiments.yig_multiband`: Boltzmann transport on all 20 branches, spin vs alpha-only coefficients, Barker-Bauer
  interface pumping correlator, four-magnon Born rates split into normal/umklapp and intra/interbranch. The
  opposite-chirality branches remove 22 % of the spin Seebeck coefficient and 28 % of the pumping at 300 K but do not
  lower sigma_m; umklapp + interbranch rates (4e11 1/s at k_T, 293 K) exceed the boundary rate and lower sigma_m(293 K)
  3x, leaving a factor ~50 to the extracted value. Tutorial 70.
* Magnon-number relaxation of YIG (`experiments.yig_number_relaxation`): number-nonconserving channels of the 3D band
  (three-magnon dipolar splitting and confluence, anomalous magnetoelastic two-magnon -> phonon, magnon-phonon
  conversion), Gamma_n(T), the equivalent alpha and lambda_m in drift diffusion and space time. Three-magnon dipolar
  processes alone give lambda_m(293 K) = 9.8 um (space time) against 9.6 +- 0.9 um measured, nothing fitted; no channel
  gives the measured minimum near 30 K. Tutorial 71.
* Nonlocal extraction (`experiments.nonlocal_extraction`): joint (sigma_m, lambda_m, g_s) fit of nonlocal-distance data
  with correlations and Delta chi^2 regions (2D FEM, thin film with absorbing contacts, space-time profile). Applied to
  Cornelissen, Shan & van Wees (2016): the data fix only a sigma_m-g_s combination (corr -0.95); the theory sigma_m is
  compatible with a more opaque interface in the space-time profile but not in drift diffusion at 293 K. Tutorial 71.
* Fix: the exchange stiffness of the 3D YIG branch (`experiments.yig_magnons`) is now D = 8.458e-40 J m^2, the value of
  Cornelissen et al. (2016), Table II, that the docstring cited (it was 5.4e-40). Tutorial 13 part 3 and its goldens
  were regenerated.
* 80 new references, all checked against Crossref / DataCite / arXiv (374 in total).
* `qkt run [josephson]` no longer labels a junction without a zero crossing as 4π periodic.

## 1.1.0 (2026-12-31)

Virtual experiments for every quasiparticle, not only magnons.

* Virtual spectroscopy (`experiments.arpes`, `bls`, `eels`, `optical`, `stm`): ARPES maps with the electron-phonon
  self-energy (Kramers-Kronig of the Fröhlich rate, Engelsberg-Schrieffer kink, MDC analysis, Franck-Condon polaron
  replicas); Brillouin light scattering from the LSWT structure factor with magneto-optical coupling and optical depth
  (Damon-Eshbach Stokes/anti-Stokes asymmetry; `[[experiment]] type = "bls"`); RPA EELS of a 2D gas (Stern chi0,
  plasmon pole, Landau damping, f-sum rule); exciton absorbance and two-magnon Raman in lab units; STM dI/dV (Dynes,
  BdG lattice DOS). Tutorials 54-57.
* Virtual transport experiments for phonons and electrons: 3-omega method with a Debye-Callaway substrate, thermal
  Hall bar, chiral phonon Zeeman splitting, nonlinear Hall lock-in, anomalous Hall of a metal, harmonic Hall
  spin-orbit torque measurement, Kerr microscopy of edge/surface accumulation, TR-MOKE. Tutorials 58-60.
* Kitaev honeycomb matter Majoranas (`models.kitaev_honeycomb`): flux-free Majorana bands as a fermion model with
  weight 1/2; half-quantized thermal Hall plateau (nu/2)(pi/6) k_B^2/hbar, Majorana gap 6 sqrt3 |kappa|; checked
  against the free-fermion Streda formula and the alpha-RuCl3 plateau (Kasahara et al. 2018). Tutorial 61.
* Magnon polarons in the spin Seebeck effect (`experiments.magnon_polarons`): magnon-polaron Boltzmann theory of
  Flebus et al. (2017) for 3D YIG: golden-rule polaron lifetimes (Eq. 31), zeta_xx, sigma_xx, kappa_m, lambda_n; LSSE
  from the bulk spin current (peak, as measured). Coefficients match Flebus' figures within 5 %, anomalies at
  2.68/9.44 T vs 2.6/9.3 T measured (Kikkawa et al. 2016); a diffusive-film variant shows why a film model gives a
  dip (zeta/sigma). Tutorial 62.
* Phonon-dislocation scattering (`engines.dislocations`): Klemens core (w^3) and strain-field (w) channels and
  Carruthers' strain-field rate (Phys. Rev. 114, 995 (1959), Eqs. 45-53; `DislocationCarruthers`) for the lifetimes
  API, strain-limited 2D closed form; GaN kappa vs threading-dislocation density on the Morelli-Heremans-Slack card,
  no fitted prefactor (Mion et al. 2006). Tutorial 63.
* `experiments.three_omega`: substrates from the Morelli-Heremans-Slack model (PRB 66, 195304 (2002): per-branch
  Debye temperature, velocity and Grüneisen parameter; Umklapp, normal, isotope and boundary rates; Callaway per
  branch): kappa(Si, 300 K) = 151 W/mK vs about 150 measured; cards SILICON, GERMANIUM, DIAMOND, GAN.
* 46 new references, all checked against Crossref (294 in total).

## 1.0.0 (2026-12-30)

First stable release. Parallel engines (shared-memory pools, sparse and matrix-free collision operators, multi-node
scans without MPI); microscopic lifetimes of every scattering channel; real-time kinetics; torques and orbitronics;
Bethe–Salpeter bound states; FLEUR wannierlib and Wannier90 imports; every tutorial verified in quick mode in the
default test suite.

* `engines.linalg`: sparse assembly, automatic dense/sparse switch (`QKT_SPARSE_MIN`, default 2000), Jacobi-CG /
  SuperLU / GMRES solvers with conservation-law blocks, `expm_multiply` time evolution.
* Sparse (CSR) collision operators: `Lifetimes` (`sparse=None/True/False`; Tamura, electron-phonon rows), three-phonon
  (chunked assembly, CG solve), `LatticeDrag2D`, `LinearBoltzmann(mode='krylov')`; results equal to the dense path to
  1e-10. Largest grids on a 24 GB node: three-phonon N 91 -> 121, Lifetimes N 96 -> 128; drag and time-dependent use
  1/3 of the memory.
* Parallel enumeration of three-phonon triples and interspecies processes (`workers`; identical to serial; 9.4x on 12
  cores); `interspecies.coupled_response(solver='auto')` (CG above 2000 modes: N = 80 in 9 s instead of 484 s).
* Several nodes without MPI: `qkt run input.toml --split N` submits a Slurm array (one part per node, %4 by default)
  and an assembly job (afterok) that writes the usual outputs; `--resume`, `--dry-run`, `--local`; `[scan]` table for
  parameter scans; `[parallel]` table for the Slurm resources (`qinetic.scan`).
* Results cache `results/cache/<hash>/` (input + code fingerprint), atomic writes safe for concurrent array tasks;
  `qkt cache ls | clear`; `cache.memo` and `scan.row_blocks` for scripts.
* `benchmarks/perf`: timing suite (one case per heavy engine; 1 core, BLAS x12, 12 workers, 4 nodes) with a markdown
  report.
* `ac_response`: two-magnon continuum with final-state interactions (ladder, Tamm-Dancoff; `square_afm_b1g_ladder`:
  B1g peak 2.816 J, Chubukov-Frenkel 2.8185 J); AC thermal Hall with the magnetization correction (`magnetization=True`,
  exact at omega -> 0, Matsumoto-Murakami); second order at finite omega for electric, Zeeman and thermal drives with
  tau_n(k) (omega -> 0: the DC second order). `[ac]` input table for `qkt run` (ac.json/csv/png). Tutorial 50.
* `magnon_interactions.AntiferromagnetQuartic.cubic`: 3D simple-cubic Neel AFM, linear tetrahedron delta integrals
  (`Box`, `delta_integral_3d`); on-shell vertex = O(3) sigma-model amplitude. Tutorial 47 `check_afm_sigma_model.py`
  (2D lattice quadrature at ck/T = 0.2-0.4 and the 3D lattice rate not yet converged).
* Time-dependent kinetics (`engines.time_dependent`): real-time linearized Boltzmann equation of any collision operator
  (eigenmodes, conserved quantities, projected slow rates, delta/step/Gaussian drives, impulse response = AC response,
  H theorem); linear density matrix in real time; nonlinear Boltzmann equation with four-magnon, interspecies, bath
  (Gilbert) and thermalizer processes, detailed balance on the grid; two- and three-temperature models, M3TM,
  Allen/KLT couplings, microscopic G from the collision operator (Holstein model); optical Bloch equations for short
  pulses (shift and injection currents vs `photogalvanic`). Tutorial 52.
* Spin-orbit torques and orbitronics (`engines.torques`): linear response of any operator (spin, orbital angular
  momentum, their currents) of quadratic fermion models in 2D/3D: Boltzmann (tau) and intrinsic (interband) parts,
  constant-Gamma broadening; torque T = -Delta m x delta<sigma> and its field-like/damping-like split; Rashba-ferromagnet
  closed forms; p-orbital L operators; the s+p model of Go et al. (2018). `experiments.orbital_pumping`: spin + orbital
  pumping, ISHE + IOHE detection with FM shunting, sign-reversal window, field sweeps with AMR rectification and the
  angular separation of Keller et al. (2025), first-principles Hall tables (`load_hall_table`). `spin_pumping`:
  `driven_film_response`, Lorentzian lineshape fits, `amr_rectification`, `angular_decomposition`. Tutorial 51.
* `qinetic.parallel`: workers()/pmap/blas_threads/split (fork process pool, single-threaded BLAS in workers, results
  equal to the serial loop; QKT_WORKERS, else SLURM_CPUS_PER_TASK, else serial). Parallel and vectorized kernels:
  extrinsic_nonlinear (Born superoperator/J_q/J_E rows, Cauchy points; batched products instead of strided einsums:
  Dirac side-jump test 279 s -> 92 s on 1 core, 22 s on 12), ac_response (one denominator per frequency block for all
  channels and ladder bubbles), bethe_salpeter.triangle_cumulative (each triangle at its own levels only: tutorial 50
  extended 793 s -> 42 s), FiniteMomentumExcitons.berry_curvatures, four-magnon rates/rows, photogalvanic and torque
  k chunks, ImpurityChannel.pair_rates_rows (parallel CSR operator).
* Four-magnon Born rate of collinear AFMs at low T: on-shell quadrature (`engines.afm_born_shell.ShellRate`,
  `polar_q_grid` / `spherical_q_grid`). The square and simple-cubic Néel AFM agree with the O(3) sigma-model closed
  forms f_2 and f_3 within 0.2% and 0.5% at T = 0.05 J; the triangle/tetrahedron method was off by up to a factor of 2
  near collinear kinematics. Sigma-model scaling corrected to T^{2d-1}/(c^{2d-4} rho_s^2). 1-3 / 3-1 processes with
  multi-component shells (star-shape test, warning on failure); `AntiferromagnetQuartic.relaxation_rate(method="shell")`.
  Closed-form f_3 equals Harris, Kumar, Halperin & Hohenberg (1971) regime B (× 2, occupation vs amplitude rate) to 3e-4:
  absolute prefactor checked. Tutorial 47.
* Nonlinear Boltzmann dynamics of AFM magnons (`time_dependent.afm_four_magnon_processes`: 2-2 conserve N_α and N_β,
  1-3 only S^z) and of phonons (`three_phonon_processes`: normal processes conserve crystal momentum); `gibbs_fit` /
  `gibbs_occupation` (two chemical potentials, μ of S^z, drifting Planck) and `linearized_operator` (equals
  `process_matrix` / `ThreePhononTriples.matrix` to 1e-15). Tutorial 52 `check_nonlinear.py`.
* `engines.extrinsic_electric`: dissipative J_E = (J_E^R − J_E^A)/2 restores the M_xT selection rule of a tilted cone;
  J_E2[N0]; intrinsic second order (Atencia et al. Eq. 6 within 0.4%); Berry curvature dipole (Du et al. Eq. 3 within
  0.3%). Tutorial 47 `check_efield_second_order.py`.
* `flexural_two_phonon.castro_eq5_rate`: Castro et al. Eq. (5) evaluated numerically equals our single-absorption
  process to 1e-4; the remaining factor comes from double absorption/emission and the leading logarithm.
* Matrix-free collision operator (`engines.matrix_free`): `Lifetimes(matrix_free=...)` and
  `thermal_conductivity(matrix_free=True)` apply C·x block by block (factorized pair rates, recomputed kernel, pmap);
  automatic above `QKT_MATRIX_FREE_GB` (6 GB). Equal to the sparse path to ≤ 1e-15; an N = 192 AFM grid (73728 states,
  4e9 pairs) runs in 0.4 GB.
* `engines.demagnetization`: M3TM (spin-S ladder, Beens et al. 2019) and 3TM in SI units with literature parameters for
  Ni, Co, Fe, Gd; Koopmans type I/II classification. Tutorial 52 `check_3tm_materials.py`.
* Faster `torus_profile` (8× with 12 workers), transmission (stacked decimation, 28×), mean field, viscosity Galerkin
  build, parallel self-trapping bisection; results unchanged.
* Tutorials in two modes. Quick mode (`QKT_QUICK=1`; regression in CI): the same code on coarse grids
  (`tutorials/NN_*/quick.toml` merged into `input.toml`, `pick(full, quick)` in the scripts), every `Report` row compared
  with `tutorials/NN_*/golden_quick.json` (rtol 1e-8); reference figures are not rewritten. Full mode (the default by
  hand; paper level, optional) compares with the publications as before. `tools/update_golden.py` rewrites the golden
  values after an intended change (`--check` compares only). `tutorials/harness.py` runs a tutorial as its README does
  (`qkt check / bands / run`, then the scripts).
* Tests: the default `pytest` deselects `slow` tests and runs every tutorial script in quick mode (one test per
  script, `tests/test_tutorials.py::test_tutorial_quick`); `pytest -m slow` runs them at paper level
  (`test_tutorial_paper`). `benchmarks/cluster/tests.sbatch`: fast suite by default, `--dist loadgroup` (one xdist group
  per test file, tutorial scripts spread over the workers).
* **Fix** (`engines.extrinsic_nonlinear`, `extrinsic_electric`): the bordered solves imposed number conservation
  without the k-measure, so on non-uniform (polar, continuum) grids the zero modes of J_0 were fixed with the wrong
  weights (uniform Brillouin-zone grids unaffected, bit-identical). `ElectricNonlinear.second_order_parts` now
  conserves the number on every energy shell (`energy_modes`). The s-wave tilt moment of the anomalous distribution
  of a tilted Dirac cone now equals its closed conserving form to 0.6 % (new test); it is opposite in sign to the A0 of
  Atencia, Xiao & Culcer (2023) after translating every convention.
* Tutorials 47 (16 scripts) and 53 run in quick mode with `golden_quick.json` (sizes via `pick()` / `quick.toml`;
  tutorial 53 uses the synthetic FLEUR folders of `data/` in quick mode). The default suite now covers every tutorial.
  `tutorials/harness.py`: an input without `[model]`/`[lattice]` is not passed to `qkt check`.
* `models.lattice`: the bond table of `Lattice.all_bonds` / `shell` / `shell_distances` is cached per lattice geometry
  (read-only cache, callers get copies; `clear_bond_cache()`). Results bit-identical; tutorial 44 in quick mode
  55 s → 9 s.
* Tests: band-insulator checks of the electric second order. The clean filled-band current (S2 + population
  dressing) vanishes. The cancellation of the Fermi-sea terms (sea drift, J_E[N0], J_E2[N0]) is recorded as a strict
  xfail: the first-order sea J_E populations and the J_0 feed-back of the intrinsic coherence add instead of
  cancelling (τ¹ X_yxx = −3.6e-2 in a trivial lattice insulator); docstrings corrected. Results use Fermi-surface
  terms only (default), so they are unchanged.
* `docs/references.md` / `references.bib`: references of tutorials 47–53 (34 new entries). Known-limitations sections
  in tutorials 47, 51, 52 and 53.
* FLEUR wannierlib import (`inputs.fleur`): WF*_hr.dat, the full position matrix WF*_r.dat, rspauli.1, anglmomrs.1,
  rssocmat.1 (Hartree), rstorque.1, out.xml centres, inp.xml cell; collinear WF1+WF2 as one 2N model (`with_soc()`);
  gzip everywhere (also `inputs.wannier90`, new `wannier90.read_r`). `engines.wannier_berry.anomalous_hall`:
  Wannier-interpolated AHC with the A(R) terms (Wang et al. PRB 74, 195118), Fermi-level sweep in one pass, parallel
  k-chunks. bcc Fe: −854.7356 vs −854.7327 S/cm from an independent berry.F90 port (same files, 50³). Tutorial 53.
* `engines.extrinsic_electric.set_collisions(tau, blocks)`: relaxation-time population block for term-by-term
  comparison with constant-τ literature (Du et al. 2019; Xiao, Du & Niu 2019); tutorial 47
  `check_efield_constant_tau.py`. τ¹ total within 8–11% of Du + Xiao; extrinsic τ⁰ depends on the τ model at O(tilt).
* `engines.afm_born_shell`: grid-labelled connectivity (`connectivity="grid"`, default) and all-crossings rays for
  multi-component 1-3 / 3-1 shells; equals the triangle method to 0.1% on the honeycomb AFM with DMI (was +7%).
* Matrix-free real-time kinetics: `LinearBoltzmann(mode='matrix_free')` (`matrix_free.OperatorForm`, `lifetimes_form`,
  `expm_action_operator`; propagate/response/signal/ac/dc without storing C; equal to Krylov to 1e-15; AFM lifetimes
  N = 120 (28800 states) in 0.36 GB where the CSR path fails at N = 72). `phonon_scattering.CallawayOperator`
  (`collision_matrix(..., structured=True)`): Callaway normal processes as diagonal + rank 2, equal to the dense matrix.
* `engines.slater_koster`: spd Slater-Koster bcc Fe / fcc Ni (Shi & Papaconstantopoulos, PRB 70, 205101 (2004)) + ξL·S;
  spin/orbital moments, ⟨L·S⟩ at the Fermi surface and the orbital-to-spin conversion (positive, larger in Ni, as in
  Lee et al. 2021). Tutorial 51 §7.
* `demagnetization`: Beaurepaire et al. parameters and `beaurepaire_3tm` (Weiss or constant C_s); refined M3TM options
  (C_e(T), g_ep(T), C_p(T), a_sf, spin heat), Lin-Zhigilei-Celli tables (`lin2008_table`), Weiss spin and Debye heat
  capacities. Ni at 480 K shows a slow second step (Roth et al. 2012).
* `magnon_torque.inhomogeneous_thickness_series`, `rise_width`: thickness and T_N spread smooth the NiO onset.
* `bec.lattice_gp`: bitwise-identical faster right-hand side; `lattice_gp_runs` (parallel, bitwise equal to serial).
* `engines.orbital_torque`: orbital torque of p×spin ferromagnets through λL·S. First-order closed form (spin
  polarization of the orbital Edelstein accumulation), j = 1/2 doublet = spin Rashba FM (α' = 2α/3, Δ' = −Δ/3),
  Landé conversion limits with the sign of ⟨L·S⟩, bilayer σ_SH + C_FM σ_OH (Lee et al. 2021) with the sign-change
  threshold. Tutorial 51 §4.
  d shell (`orbital_operators(2)`, cubic crystal field, `l=` in all models) with Landé limits −1/6 and +1/4 and a
  Fe/Co/Ni-like trend; first-order (in λ) closed form of the damping-like part, `first_order_intrinsic`.
* `experiments.magnon_torque`: magnon spin-transfer torque through an insulating spacer. Closed-form transmission
  (checked against `accumulation.solve_stack`), FM/AFM polarization filters, Slonczewski torque, switching criteria
  (Sun/Liu in-plane, Lee et al. perpendicular) with an LLG-Slonczewski macrospin, linear and saddle-node thresholds.
  Field-like torque (β = −Im g/Re g) in the macrospin and the thresholds, exact in-plane closed form
  `inplane_threshold`; NiO thickness model (`neel_temperature_film`, `order_parameter`, `film_spacer`,
  `tunneling_efficiency`, `thickness_series`). Tutorial 51 §5.
* `engines.flexural_two_phonon`: two-flexural-phonon (Mariani-von Oppen) resistivity and Herring drag of Dirac electrons.
* `electron_phonon`: `OpticalDeformationPotential`, `EinsteinPhonons`, `MagnonBranch`, `ContactCoupling`; static
  screening (Thomas-Fermi, 2D Lindhard, graphene RPA) for deformation-potential couplings; Kaasbjerg rate closed forms
  and RTA mobility; Watzman magnon-drag formula. `models.mos2_kaasbjerg`: MoS2 phonon-limited mobility.
* `experiments.yig_magnons`: 3D YIG acoustic-magnon transport (sigma_m, L, lambda_m) with magnon-phonon, boundary and
  number-relaxation rates; tutorial 13 part 3.
* `impurity`: conservation blocks found with a rate threshold (`null_tol=1e-9`, as `extrinsic_nonlinear`); fixes the
  grid-unstable and ~1e6 second-order skew parts when two bands are linked only by the Gaussian tail. No tutorial number
  changes.
* `extrinsic_nonlinear`: electric drive (`linear_parts(drive='electric')`, `run_electric`) with the field-corrected
  collision integral J_E (Atencia, Xiao, Culcer 2023); anomalous distribution = Sinitsyn side jump; `PolarDerivative`.
  Second order with J_E[rho1] is experimental (not yet PT-consistent).
* Finite-frequency responses (`engines.ac_response`): linear sigma_ab(omega) of fermions and Bogoliubov bosons from the
  kinetic equation at frequency omega (Drude D/(1/tau - i omega) + interband Kubo with band-resolved, para-unitary
  velocity matrix elements, AC Hall; drives electric, zeeman, force; vacuum pair channel; tau_n(k) accepted), exact
  optical weights and the tight-binding f-sum rule, Kramers-Kronig, Kubo susceptibility of quadratic operators
  (two-magnon continuum), one-magnon magnetic susceptibility (AFMR, selection rules), second-order currents at 2 omega
  and rectified (exact, and the frequency-dressed tau series of Sodemann-Fu). Tutorial 50.
* Phonon drag with lattice phonons (`electron_phonon.LatticeDrag2D`): parabolic, Dirac or magnon carriers coupled to
  every branch of a force-constant / phonopy phonon set with its own collision operator
  (`phonon_scattering.collision_matrix`: three-phonon full, Callaway, isotopes, boundaries); `LatticeDeformationPotential`
  (ZA modes decouple at linear order), `ExchangeStriction` (magnon-phonon drag); exact reduction to `PhononDrag2D`.
  Tutorial 47: Herring T^3 with lattice phonons, drag peak vs sample size, graphene T^3 n^(-1/2) (Kubakaddi 2009).
* Four-magnon scattering of Bogoliubov magnons in collinear antiferromagnets (`AntiferromagnetQuartic`): exact quartic
  Holstein-Primakoff vertex (or Dyson-Maleev, equal on shell), Hartree-Fock (Z_c = 1 + 0.158/2S), Born rates, the grid
  collision operator (row slices for cluster arrays); `FourMagnonChannel` and `all_channels` accept it.
  Tutorial 47: Gamma = T^3 F(ck/T) in the square AFM, effect on kappa_xx and on the Drude/intrinsic second-order heat.
* Extrinsic second-order heat beyond Gaussian Born: third-order (n<V^3>) skew rate in the kinetic equation
  (`extrinsic_nonlinear`, `third=True`, `set_third_scale`), variant `'nofeed'`; tutorial 47
  `check_extrinsic_beyond_born.py` (V^3 skew, star defects, Re Sigma, crossed-diagram estimate).
* LSSE and nonlocal transport with microscopic lifetimes: `nonlocal_pt.bulk_from_engine` accepts tau_n(k) (array or
  callable tau(k, E)); `spin_seebeck.rate_of_energy` / `tau_of_energy` (Matthiessen tau(E) from channel rates).
  Tutorial 13: impurities + Gilbert + magnon-phonon + four-magnon give the LSSE peak (77 K, 1 mm) that moves up in
  thinner films (Kikkawa et al. 2015).
* Exciton Berry curvature at finite centre-of-mass momentum and the exciton valley Hall effect
  (`bethe_salpeter.FiniteMomentumExcitons`, Wilson loops; Yao-Niu Eq. (1) band term; `exciton_hall_coefficient`);
  tutorial 49.
* Flexural phonons in three-phonon scattering: bending force constants (`flexural_blocks`, omega_ZA ~ k^2), membrane
  cubic vertex (`membrane_bonds`, `flexural=`), reflection selection rule of Lindsay-Broido-Mingo (2010); tutorial 47.
* **Fermions.** `[model] statistics = "fermi"` (quadratic models without pairing) and `mu`; drive `"electric"`
  (uniform field, j = sigma E) for any model with a charge named `charge`; Fermi occupations, their analytic
  derivatives and the magnetization corrections (thermal Hall) for fermions. Checked against TKNN (sigma_xy = e^2/h
  in the Haldane model), the Wiedemann-Franz law (Lorenz ratio pi^2/3) and the Sodemann-Fu Berry-curvature-dipole
  formula (tutorials 18 and 19).
* Physics core: one BdG assembler (`models/bdg.py`); engines read the model contract only (no input-layer imports);
  `Statistics` objects (Bose, Fermi) with analytic derivatives instead of finite differences; any charge of the model
  is an observable (`"number"`, `"charge"`, ...); explicit grid cache. A Hamiltonian override (`model["H"] = f`) now
  drives the velocities too (they came from the stale Bloch table).
* Microscopic lifetimes (`engines.lifetimes`): Gilbert damping (1/tau = 2 alpha E (|u|^2+|v|^2), exchange-enhanced in
  antiferromagnets), Callaway normal processes, Bogoliubov magnons in grid states and impurity rates, thermal
  symmetrization for inelastic channels. `responses.linear` / `second_order(..., tau=...)` accept a mode-resolved
  tau_n(k) (array, callable or Lifetimes); tau=None or a constant tau give exactly the previous results; tutorial 47.
* Extrinsic Hall (side jump, anomalous distribution, skew) for Bogoliubov magnons via para-unitary sectors
  (`impurity.BogoliubovImpurityTransport`); `ImpurityTransport.second_order` (thermal drive, extrinsic insertions to
  linear order); `responses.second_order(..., drive="force"|"electric", tau=tau_n(k))`.
* Polar-optical (Fröhlich) scattering in `engines.electron_phonon`: bulk, quantum-well and monolayer (Sohier et al. 2016)
  vertices, activated resistivity. Phonon drag (`PhononDrag2D`): coupled electron-phonon Boltzmann equation with
  non-equilibrium phonons, drag and diffusion thermopower, Herring's formula and the 2D T^3 law; tutorial 47.
* Non-Abelian (degenerate-band) shift and injection currents (`engines.photogalvanic`; Ahn-Guo-Nagaosa 2020,
  Watanabe-Yanase 2021): Wilson-line covariant derivative, full shift tensor (linear shift + gyration current),
  PT-symmetric test model; tutorial 43.
* 3D imports: `inputs.phonopy.PhononTable` for bulk crystals (modes, velocities, heat capacity, RTA conductivity);
  3D Wannier90 tables in the photogalvanic engine; tutorial 45.
* `analysis.experimental_data`: digitized MnPS3 neutron dispersion (Wildes et al.) with provenance; fitting with
  unresolved doublets and splitting bounds; MnPS3 fit and bound |D2| < 2.1 ueV (95 %); tutorial 44.
* Temperature sweep of nonlocal magnon and LSSE signals; tutorial 13.
* Accumulation at surfaces and interfaces (`engines.accumulation`): drift-diffusion stacks with relaxation lengths,
  open/sink/interface boundary conditions (Valet-Fert 1993, Zhang 2000, SMR of Chen et al. 2013), coupled magnon
  (mu, T_m) channels (Cornelissen et al. 2016), coefficients from the engine, kinetic-ribbon accumulation, tensor tools
  for cuts; net second-order heat through a cut of the strained Neel AFM; tutorial 48.
* Scattering channels (`engines.channels`): magnon-phonon, electron-magnon (s-d, both sides) and four-magnon (FM Born,
  momentum-conserving operator or Callaway projection) as channels of the lifetimes API; `all_channels` recipe for
  tau_mag(k) = impurities + Gilbert + magnon-phonon + four-magnon; tutorial 47.
* Collisions for collinear antiferromagnets (`engines.interspecies` with Bogoliubov carriers): normal, anomalous and
  pair (alpha + beta <-> phonon) processes, reduced or BdG basis, `[collisions]` accepts antiferromagnets; magnon drag
  of an AFM metal against the ideal-drag limit; tutorial 37.
* Viscosity: bulk (zeta_B) and rotational (eta_R) channels, kagome intrinsic Hall viscosity, Bogoliubov (AFM) stress
  vertex; `[viscosity]` writes eta, zeta_B, eta_R; tutorial 38. Input reference: `[film]` table (tutorial 41).
* Born quantum kinetics of the second-order thermal response (`engines.extrinsic_nonlinear`): side jump, anomalous
  distribution and coherence at tau^0 for Bloch and Bogoliubov bands, exact extraction of the powers of tau; tutorial 47.
* Two-particle problems (`engines.bethe_salpeter`, tutorial 49): exact two-magnon sector of the XXZ ferromagnet with
  single-ion anisotropy, B1g two-magnon Raman of the square-lattice AFM with final-state interactions, 2D excitons with
  Coulomb/Rytova-Keldysh interaction and valley selection rules, RPA (Lindhard, Stoner/Néel U_c, 2D plasmon).
* Phonon lifetimes (`engines.phonon_scattering`) as channels of `engines.lifetimes`: Tamura mass disorder, Casimir
  boundary scattering with specularity, three-phonon normal/umklapp scattering from cubic force constants (symmetric
  collision matrix); lattice thermal conductivity from the RTA, the Callaway model and the full Boltzmann equation;
  tutorial 47.
* Electron-phonon scattering (`engines.electron_phonon`): SSH bond-stretching and deformation-potential vertices for
  lattice electrons and lattice or continuum phonons; quasi-elastic Fermi-surface channel for `Lifetimes` and a fully
  inelastic operator on energy shells (detailed balance); Allen's alpha^2F, alpha^2_trF and lambda_tr; Bloch-Grüneisen
  resistivity of 2D metals (T^4 below T_BG, 2 pi lambda_tr T above), full Boltzmann vs RTA; tutorial 47.
* Impurity scattering and microscopic lifetimes (`engines.lifetimes`, `engines.impurity`): Born rates with Bloch form
  factors for point impurities, white noise and impurity clusters; transport times from the linearized Boltzmann
  equation; a channel API (rates, Matthiessen sum, full operator) for later electron, magnon and phonon channels;
  k-dependent tau on QKT grids. Extrinsic anomalous Hall of fermions and magnons: side jump, anomalous distribution,
  third- and fourth-order skew scattering, checked against Sinitsyn et al., PRB 75, 045315 (2007); tutorial 46.
* Magnon-magnon interactions (`engines.magnon_interactions`): self-consistent Hartree-Fock (quartic Holstein-Primakoff,
  order 1/S) at finite T (Oguchi Z_c, Dyson T^{5/2} softening), four-magnon Born relaxation rate of ferromagnets, cubic
  vertex and spontaneous three-magnon decay of the 120-degree triangular AFM (Chernyshev-Zhitomirsky 2009); tutorial 39.
* Non-collinear magnons (`models.spins.spiral`, `models.spins.textures`): single-q spirals in the rotating frame
  (Toth-Lake), optimal Q, laboratory branches omega(k +- Q); skyrmion crystals in supercells, skyrmion number, magnon
  Chern numbers and kappa_xy; tutorial 40.
* Magnetic dipole-dipole interaction in LSWT (`models.dipolar`): Ewald-summed tensors in 3D and for films of any
  number of layers; closed forms of Kittel, Herring-Kittel, Damon-Eshbach and Kalinikos-Slavin; backward-volume minima
  +-k_min and pocket masses; YIG in lattice form; tutorial 41.
* Magnon BEC: antiferromagnets with two spin-split branches and their own chemical potentials; gases in k windows for
  the pockets of dipolar films and how degenerate minima share the condensate. Fixed: `weak_link_chain` accepts
  collinear ferromagnets in BdG form, so `qkt run` with [bec.josephson] works for film models.
* Spin pumping and inverse spin Hall effect (`experiments.spin_pumping`): Tserkovnyak-Brataas-Bauer pumping, Gilbert
  damping enhancement, ISHE voltage (Mosendz et al.), pumping from LSWT modes of ferro- and antiferromagnets (Cheng et
  al. 2014); tutorial 42.
* Shift and injection photocurrents of fermions in 1-3D (`engines.photogalvanic`; Sipe-Shkrebtii with the
  tight-binding sum rule including d2H), circular photogalvanic tensor and its Weyl quantum; tutorial 43.
* Parameter fitting (`analysis.fitting`): least squares of input parameters to INS dispersions and kappa_xy(T), error
  bars and correlations from the Jacobian; tutorial 44.
* Imports from first principles (`inputs.wannier90`, `inputs.phonopy`): Wannier90 hr.dat/centres/win and phonopy
  force constants into models; tutorial 45.
* Changed: `analysis.phonon_angular_momentum` uses the mechanical angular momentum sum u x du/dt (Zhang-Niu 2014, Eq. 1)
  by default; `definition="canonical"` gives q x pi (they differ by h<q^2> with the Raman term).
* Collisions between species (`engines.interspecies`, `models.vertices`): Fermi golden rule on k grids with on-shell
  statistical factors and fixed or adaptive (Yates et al. 2007) Gaussian broadening; mode-resolved rates of both
  species; the linearized two-species collision operator (symmetric, positive semidefinite, conserving number, spin and
  crystal momentum); coupled Boltzmann response with drag (Onsager matrix, weak-coupling closed form). Vertices: s-d
  exchange (electron-magnon) and exchange striction (magnon-phonon); tutorial 33.
* Viscosity of 2D quasiparticle fluids (`engines.viscosity`): tau-basis algebra; allowed components from the magnetic
  Neumann principle and Onsager-Casimir relations (magnetic or spin point groups); relaxation-time and intrinsic
  (interband Kubo = Berry-curvature) tensors of any number-conserving band structure; Galerkin solution of the
  linearized Uehling-Uhlenbeck equation of magnons with the universal amplitude M = 2g[1 + zeta x1.x2];
  skew-scattering Hall viscosity; tutorial 36.
* Magnon Bose-Einstein condensation and Josephson effects (`analysis.bec`): magnon gas at chemical potential mu
  (density, energy, finite-grid critical density, condensate fraction, T_c), optional periodic stacking (3D); band
  minima and mass tensors (degenerate minima as in YIG); parabolic closed forms and the exact LSWT Bessel series of the
  square-lattice ferromagnet; two-mode Gross-Pitaevskii model (Smerzi et al. 1997: plasma frequency, self-trapping,
  dc and ac Josephson effects) with parameters from a weak link cut from the lattice model, and the full lattice GP
  equation; tutorial 34.
* `[josephson]` table for `qkt run`: S | N | S junctions cut from a superconducting model; Andreev levels E_n(phi) with
  their junction weight, the current I(phi) per temperature, the critical current, the normal-state transmission and
  optionally a level followed at fixed fermion parity (4 pi periodicity); josephson.json, .csv and .png.
* Tutorial 35: chiral phonons of hBN (Zhang-Niu 2015, Fig. 1: sublattice circular polarization and pseudo angular
  momentum at K/K', rotation-centre dependence; valley contrast, J = 0 in equilibrium, J odd in a Raman term).
* Josephson junctions (`geometries.josephson`): S | N | S or S-I-S junctions cut from any superconducting quadratic
  model with a phase phi on the right pairing: BdG spectrum vs phi, Andreev levels, the current I = (2e/hbar) dF/dphi
  at temperature T, levels followed at fixed fermion parity (4 pi-periodic topological junctions), normal-state
  transmission of the same junction; checked against Kulik-Omelyanchuk, Beenakker, Ambegaokar-Baratoff and
  Kwon-Sengupta-Yakovenko.  Tutorial 30: Rashba nanowire (Lutchyn-Sau-Das Sarma, Oreg-Refael-von Oppen): transition
  at V_z = sqrt(Delta^2 + mu^2), Majorana end modes, 2 e^2/h zero-bias peak, s-wave and topological junctions.
* Self-consistent Hubbard mean field (`models.meanfield`, `[meanfield]` table): Hartree plus on-site s-wave pairing
  on top of any quadratic fermion model, at temperature T with fixed mu or fixed filling, linear mixing; returns the
  converged model (normal or BdG; every engine runs on it), the order parameters (Delta, m), the grand potential,
  iterations and error; critical temperature and coupling from the linearized self-consistency; tutorial 31 (BCS
  2 Delta / T_c = 3.524 -> 3.528 and Delta(T), Stoner criterion, Neel moment, gap and T_N against the exact
  square-lattice density of states).
* Multi-terminal Landauer-Buttiker transport (`geometries.multiterminal`, `[hallbar]` table): a finite Nx x Ny device
  cut from the Bloch table with any number of semi-infinite leads of the same material on its four edges (side leads
  are ribbons along a2, any lattice), full transmission matrix T_pq(E) with Fisher-Lee reflections and sum rules,
  Buttiker formula and four-terminal resistances, Anderson disorder, time-reversed partner, thermal conductance
  matrices; tutorial 32 (six-terminal Hall bars: R_xy = -h/(C e^2) and R_xx = 0 of Chern insulators, also under
  disorder; Hofstadter TKNN plateaus; Onsager-Buttiker reciprocity).
* Fixed: lattice (Fukui-Hatsugai-Suzuki) Chern numbers no longer add intracell-position phases at the zone boundary;
  they were wrong for cells with general positions (e.g. 0 for every Hofstadter band; honeycomb was unaffected).
* Floquet driving (`models.floquet`, `[floquet]` table): light by Peierls substitution (Aharonov-Casher for
  magnons), harmonics, exact quasienergies in Sambe space, and the high-frequency effective model as an ordinary
  Bloch table, so every engine and geometry runs on it; tutorial 29 (photo-induced magnon Chern bands and thermal
  Hall; Oka-Aoki gap and quantized Hall of graphene).
* Superconductors: fermionic Bogoliubov-de Gennes models (`[[pairing]]` with `statistics = "fermi"`), Kitaev's
  Majorana number (`analysis.majorana_number`, Pfaffian), Majorana end modes of finite wires
  (`geometries.finite.majorana_modes`), normal metal - superconductor conductance (`[transport] andreev = true`);
  tutorial 28 (Kitaev chain; s-wave BTK limits; half-quantized thermal Hall of the chiral p-wave superconductor).
* Two-terminal Landauer-Buttiker transport (`geometries.transport`, `[transport]` table): lead surface Green
  functions by decimation, recursive Green functions, Anderson disorder averaged over samples, transmission resolved
  by a conserved charge; G, Seebeck, kappa, Lorenz number (fermions) and kappa (bosons) at every temperature;
  tutorial 27 (chiral edge channels of the Haldane model under disorder).
* Spectra of finite systems (`geometries.finite`: `flake_spectrum`, `ribbon_spectrum`; `[finite]` table): corner,
  edge and bulk weight and a resolved charge for every state, for any Hermitian model; tutorial 26 (spin-polarized
  corner states of the 2D AFM Rice-Mele model).
* Magnon valley Hall and orbital Hall coefficients (`analysis.valley_hall`, `valley_labels`); tutorial 25
  (ferroelectric switching in Ti2F3, Du et al., APL 128, 152901 (2026)): gap at K, valley Hall checked against the
  paper's Eq. (2) with an independent Kubo curvature, switching of the valley and nonlinear Hall effects.
* Polarization resolved by a conserved charge (`analysis.polarization_by_charge`, e.g. P_up and P_down): of the
  filled bands (in `topology.json` for every charge with several values) or of the lowest bands of every sector
  (`[polarization]` table, for spin bands that overlap in energy). Tutorials 23 (AFM Rice-Mele chain, Saez et al.,
  PRL 131, 226801 (2023)) and 24 (2D AFM Rice-Mele model, Vergara et al. 2024), checked against independent Bloch
  Hamiltonians.
* Thouless pump: `[pump]` varies any number of the input over one adiabatic cycle (`vary`, dotted paths) and gives
  the pumped charge from the polarization followed along the cycle (`analysis.thouless_pump`); tutorial 22 (Rice-Mele,
  Q = 1) checked against the Chern number of the (k, phi) torus.
* Topological phonons: Raman spin-phonon interaction (`[phonons] raman = h`, gauge form, exact sqrt(w^2+h^2) +- h),
  phonon Chern bands and phonon Hall effect; phonon angular momentum `analysis.phonon_angular_momentum` (Zhang-Niu),
  per band and in equilibrium. Tutorial 21 checks the Chern numbers against an independent equations-of-motion
  calculation.
* Berry phases of band groups (`analysis.wilson_loop`, `zak_phase`, `polarization`, `occupied_bands`): hybrid Wannier
  centres with the intracell positions included, for fermions and bosons (metric in the overlaps); `qkt check` and
  `topology.json` give the polarization of the filled bands of an insulator and the Chern number of every isolated
  band. Checked against exact Wannier centres (atomic limit, SSH), the quantized Zak phase, the 2D SSH model of Liu
  and Wakabayashi (tutorial 20) and Chern windings.
* Chern numbers by the Fukui-Hatsugai-Suzuki lattice method (integers on coarse grids; the curvature integral could
  round to a wrong integer); `qkt check` prints them, `qkt bands` writes `topology.json`.
* Gapless magnets (Goldstone modes) are accepted for every model type (the reduced collinear basis was refused).
* Tutorials (`tutorials/`): 19 tutorials, one per feature, each checked against a publication by `check.py`.

* Renamed to **Qinetic** (distribution `qinetic`, import `qinetic`, commands `qinetic` and `qkt`). `import qktmag`
  still works through a deprecation alias that returns the very same modules. New logo (`docs/logo/`).

* Input schema (`inputs/schema.py`): every table and key with its type, default, unit and meaning; values are
  checked before any calculation; the reference `docs/input_reference.md` is generated from it (`qkt schema`).
* Units in the input file: `"2.5 meV"`, `"10 K"`, `"1.2 THz"`, `"10 ps"`, `"2 T"`; in experiments `"0.03 mm"`,
  `tau = "200 fs"` (one name for the relaxation time). One module for constants and conversions (`qinetic.units`).
  Outputs gain a `T_K` column when the energy unit is known and `meta.json` explains every CSV column.
* Renamed keys (old names still work, with a note): `force_relaxation` (was `relaxation`), `relax_order` (was
  `[flake]/[heater] relaxed`), `heater_harmonics` (was `[bulk] heater`).
* Input checks and messages: unknown tables and keys are reported with a suggestion (`[field] bz` -> "did you mean
  'Bz'?"; they used to be ignored silently); errors are one line instead of a traceback (`--debug` for the full one);
  `[units] temperature` must be "K" (with `energy_meV`) or "code"; `qkt --version`; `qkt check` no longer creates the
  output folder and labels collinear spin and magnon-phonon models correctly.
* Provenance: every output folder gets `input.toml` (a copy of the input) and `meta.json` (version, commit, machine,
  date, command, units, normalisation); `qkt bands` also writes `bands.csv`.
* Fixes: nan deep below the gap in the semiclassical Berry-curvature dipole and the Kuwabara-Nasu formulas
  (overflow-free Bose derivatives); spin observables of models without a spin charge (phonons) raise instead of
  returning zero; the symmetry analysis of magnon-phonon hybrids now checks the masses, springs and magnetoelastic
  tensors (the group could come out too large); light vertices are rebuilt when the light coupling of the model is
  replaced after the grid was built (the cached minimal-coupling vertices were used); virtual experiments keep the
  imaginary part of complex signals (lock-in quadrature, `<key>_imag`).
* Tests: only `tests/` is collected (the benchmark quick tests broke `pytest` from the root, and with it CI); golden
  numbers of eight small models (`tests/regression/`); every example builds and has no unknown keys; CLI tests.

* Virtual experiments from the input file: `[[experiment]]` tables (neutron, nv, edge, lockin, nonlocal,
  spin_seebeck, photodetector) run by `qkt run` (`experiments/runners.py`; example `mnps3_experiments.toml`, test).

* Magnon-phonon hybrids (`models/magnetoelastic.py`, `[[magnetoelastic]]`): spin waves and phonons coupled by a
  term linear in both, in one bosonic BdG problem (magnon polarons); anticrossings, hybrid Chern numbers and the
  thermal Hall effect they produce (tests; example `square_fm_magnon_polarons.toml`). First interspecies model.

* Light engine: `gamma2` (damping of the second-order density matrix, default gamma); couplings other than the
  Aharonov-Casher phase from the input file, `[light] coupling = "zeeman_z"` (g factors per site) or `"striction"`
  (exchange-striction bonds), matching the vertices of the Ishizuka-Sato and Fujiwara et al. benchmarks (test);
  example `afm_chain_zeeman_light.toml`.
* Rectangular k grids, `QKTGrid(N=(N1, N2))` / `N = [N1, N2]` in the input: a chain on N x 1 gives the N x N result
  (test), about N times cheaper.

* Virtual experiments (`qinetic.experiments`): 2-omega lock-in Hall bar, spin Nernst edge accumulation, nonlocal
  Pt transport, longitudinal spin Seebeck effect, neutron S(q, omega), NV relaxometry and the detection of
  light-driven currents; each with tests and benchmarks against published results (`docs/experiments_roadmap.md`).
* `colpa_grid`: the normalization of T documented (T^dag eta T = diag(1/L)); amplitudes need sqrt(|L|).

* Benchmarks (`benchmarks/`): published magnon responses reproduced with documented parameters and provenance
  (Zyuzin-Kovalev, Cheng-Okamoto-Xiao, Kondo-Akagi, Ishizuka-Sato, Owerre, Mook-Henk-Mertig, Chern-Zhang-Kim,
  Ghader, Neumann-Mook-Henk-Mertig); `REPORT.md`, `registry.toml`, `references.bib`; `analysis.provenance`.
* Analytic dM/dT in the transport Hall coefficient (the finite difference failed far below the gap: -28 % at
  T = 0.02 for the honeycomb ferromagnet); c1, c2 at vanishing occupation.
* Field-gradient drive (`drive = "zeeman"`, linear order): spin and heat currents driven by grad B, with the spin
  magnetization removed from the heat coefficient; Onsager `sigma^heat_xy = T alpha^spin_xy` holds (test).
* tau^1 at second order is now the transport coefficient (as in Kondo and Akagi, PRR 4, 013186 (2022)): the curl of
  the magnetization of the tau-linear Drude distribution is removed (`tau1_magnetization`, default: follows
  `transport`). For the paper's strained antiferromagnet the spin dipole changes from -0.0079 (local) to +0.0134;
  the heat dipole with field and strain from -0.0014 to -0.0017. `tau1_magnetization = false` gives the local current.

* Commensurate multilayers (`[layers]`: `number`, `stacking` or `shifts`, `interlayer_distance`, `sliding`, `spins`;
  `models/layers.py`): the monolayer is stacked on the same Bravais lattice; sites gain a height and a layer index
  (the symmetry analysis uses them). Intralayer couplings are copied to every layer; interlayer ones join all pairs
  within a 3D `cutoff`, decaying with `decay_length` (or `strain_decay`, `strain_exponent`), for spins, phonons
  (central springs) and quadratic models. Tests: one layer = monolayer, decoupled layers add up, interlayer order
  and inversion, sliding breaks C3, phonon acoustic and interlayer modes, and the zero-field magnon thermal Hall
  effect of the compensated AB bilayer with antiparallel Néel layers. Example `afm_bilayer_sliding.toml`.

* Uniform strain (`[strain]`: `tensor`, `uniaxial` with `angle` and `poisson`, `biaxial`, `shear`;
  `models/strain.py`): the lattice is deformed and every coupling follows its bond length (`strain_exponent`,
  `strain_decay`; phonon springs `gruneisen`), for spins, phonons and quadratic models alike. Bonds are chosen on the
  undeformed lattice. Tests: bond lengths and couplings, Grueneisen scaling of phonon frequencies, hopping decay, and
  the symmetry lowering with the strain dipole of the trefoil (odd in the strain). Example `afm_honeycomb_strain.toml`.

## 0.5.0 (2026-12-23)

* Symmetry analysis (`qinetic.symmetry`, `qkt symmetry input.toml`): the magnetic point group of a spin, phonon or
  quadratic model, found by checking every lattice-compatible operation (with and without time reversal) on the
  data that define the model; the spin point group of spin models (spin rotations independent of the lattice); and
  Neumann's principle for the linear and second-order tensors per power of tau. Tests: the Néel antiferromagnet
  (24 operations; the trefoil; no tau^1), field (Hall opens), strain (C3 broken), no DMI (Theta = T C2x(spin) kills
  the Drude and intrinsic terms), phonons (time reversal), and the computed tensors vanish wherever symmetry forbids.

* `type = "exchange"`: general 3x3 exchange tensors, in the crystal frame (`J`, `Jz`, `Jxx` ... `Jzz`), in the cubic
  frame of Kitaev materials (`frame = "kitaev"`: `J`, `K`, `Gamma`, `Gamma_p`, bond type from the bond direction) or
  explicit per bond. `heisenberg` and `dmi` remain as shortcuts. Tests: `J` alone and `J = Jz` equal Heisenberg;
  components equal XXZ; an explicit antisymmetric tensor equals the DMI; the Kitaev magnet in a [111] field has
  magnon Chern numbers -+1 (McClarty et al.), and a Gamma term drives them to zero.
* `[model] hamiltonian = "spins" | "quadratic"` and `statistics` ("bose"; "fermi" with the next version).
  `models/quadratic.py`: quadratic boson models from `[[onsite]]`, `[[hopping]]` (complex), `[[pairing]]` and
  `[charges]`. Tests: the ferromagnet and the Néel antiferromagnet written as quadratic models reproduce their bands,
  thermal Hall and second-order coefficients; a model without a spin charge runs the heat responses.
* Examples `kitaev_honeycomb.toml` and `bosons_quadratic.toml`.
* `hamiltonian = "phonons"` (`models/phonons.py`): harmonic phonons from masses and force constants (springs
  `longitudinal`, `transverse`, `out_of_plane` on shells or bonds, or explicit 3x3 blocks; acoustic sum rule),
  displacements `xyz`, `xy` or `z`, as a bosonic BdG model for the same engine. Tests: exact square-lattice dispersion,
  independence of the reference frequency, three acoustic branches, C3; for hBN-like phonons time reversal forbids the
  thermal Hall effect and the tau^2, tau^0 second-order terms, C3 the Berry dipole, and strain opens it.
  Example `phonons_hbn.toml`.

* Layered package (no change of results; every output file is identical): `models` (QuadraticModel and Species, the
  contract every builder returns; lattices; spin builders), `engines` (kinetic, statistics, diagonalize, collisions,
  optics, responses), `geometries` (ribbons, tori, flakes, heater), `analysis`, `inputs`, `exporters` (tables,
  figures) and `cli` (main, runners). The flat modules of earlier versions remain as aliases.
* `QuadraticModel.summary()` and its display in Jupyter; the library no longer forces the matplotlib backend (only
  the command line does), so figures appear inline in notebooks. `python -m qinetic.cli` works.

## 0.4.0 (2026-12-23)

* Several single-ion anisotropies (`[[anisotropy]]` tables; `noncollinear.anisotropy_terms`), e.g. an easy axis z and
  a weaker easy axis x. `noncollinear.minimize_spins` (L-BFGS on free vectors, then projected descent to a given
  torque) and `noncollinear.ground_state` (lowest of several starts; `[lattice] relax = "global"`). Test: the
  two-sublattice spin-flop and saturation fields and the canting angle of the honeycomb antiferromagnet.

* `realspace.RelaxedFlake`: finite pieces (any lattice, optional shape) whose classical order is relaxed site by site
  with free edges, then expanded in spin waves in the local frame of every site. `[flake] relaxed = true`,
  `radius = R`. Tests: a collinear order gives the bonds of `Flake` (on-site energies differ by J S per missing bond:
  physical free edge); in the canted phase the interior follows the bulk canting and the edge cants differently.

* Energy-dependent relaxation `tau(eps)`: `alpha` (Gilbert, `G_n = 1/tau + 2 alpha |eps_n|`) or any `rate(|eps|)`,
  pair rate `(G_n + G_m)/2`, in `flake_steady`, `ribbon_profile`, `ribbon_cross_profile` and `torus_profile`
  (`[flake] alpha`). Tests: a constant rate reproduces the default exactly; energy continuity holds with Gilbert damping.

* New module `qinetic.heater`: `FlakeResponse` (first-order map from site temperatures to the heat the magnons hand
  to the lattice; Weyl or Kubo-Mori local equilibrium; tau(eps); an energy-conserving magnon-magnon channel with a
  self-consistent magnon temperature), `laplacian` and `heat_balance` (self-consistent lattice temperature of a
  heated membrane, GMRES). CLI table `[heater]` (both domains; even and odd parts; harmonics per ring). Tests:
  Weyl map = `flake_steady` for a linear profile; Kubo-Mori Onsager reciprocity with Gilbert damping to 1e-12;
  energy conservation of the magnon-magnon channel; the odd temperature of a heated disk is pure cos 3phi.

* `analysis.heat_harmonics` (c3, s3, c1, s1 of the deposited-heat operator; `[bulk] heater = true`) and
  `analysis.heater_radial` (continuum three-fold pattern of a membrane, radial Green function with the rim at T0,
  orders P and P^2). Tests: the Néel model gives only c3; a uniaxial strain opens c1 and keeps s3 = s1 = 0.

* Examples `afm_honeycomb_field.toml` (canted phase above the spin-flop, relaxed disk) and
  `afm_honeycomb_heater.toml` (harmonics and the self-consistent heater).

* Fix `realspace.ribbon_finite_q`: the deposited energy is real-linear in the profile, so the physical amplitude of
  e^{ikx} is (L_k + conj(L_{-k}))/2; with complex hoppings (DMI) L_{-k} != conj(L_k) and the previous result had a
  spurious term ~ 1/k in quantities divided by k^2.

* `realspace.ribbon_finite_q` (first-order response to a profile modulated along the ribbon, solved at finite k) and
  `analysis.edge_coefficient_finite_q` (edge coefficient from the heat deposited next to the edge). Test: conduction
  in phase, edge coefficient in quadrature, equal to the edge current of the uniform ribbon up to O(a/l).

* `realspace.flake_steady(..., profile=s)`: any temperature profile T0 + g s(r) (e.g. a local heater), with the Weyl
  local equilibrium at pair midpoints; de / tau is then the map of heat delivered to the lattice. Test: a linear
  profile reproduces the gradient, and the cos 3 phi heating around a heater changes sign with the Neel domain.

* `analysis.ribbon_edge_decomposition`: net current of a strip = interior coefficient + d/dT of the edge currents
  of the previous order (exact for W -> infinity). Test: universal at first order (equals interior + dM/dT), edge
  dependent at second order.

* `Ribbon(..., edge_onsite=(delta, which))`: extra on-site energy on the edge rows or outermost sites. Test: the net
  linear thermal Hall current of a wide ribbon is edge independent, the net second-order transverse current is not.

* `analysis.gradient_expansion`: local current `sigma T' + mu T'' + kappa T'^2` to second order in gradients, exact in
  tau, in the Weyl (midpoint) and site conventions of the local density; the site values reproduce ribbons exactly,
  and `kappa = d mu / dT` (the second-order local current is a total derivative). Tests.

* Exact velocity operators and light vertices: V = D_k K, W, X from the Bloch table (no finite differences). The
  paper's coefficients change only in the 7th digit, but light responses that vanish by symmetry are now exactly
  zero (a finite-difference residue ~1e-4 at N = 48 remained before, e.g. the injection current of the Neel AFM
  under circular light, decaying as N^-4).
* Light for non-collinear orders: Aharonov-Casher (Meier-Loss) vertices from the bond exchange rotated about z
  (`noncollinear._light_vertices`), used by `photocurrent`, `absorption` and `flake_light`; identical to minimal
  coupling for collinear orders (test); warning for one-magnon (electromagnon) coupling, not included.
* Flakes: the spin accumulation delta <S_i . spin_axis> is reported also for non-collinear orders (only spin bond
  currents are undefined there).

* Non-collinear orders (`noncollinear.py`): rotated local frames, spherical components n^a = (e^-/sqrt2, e^+/sqrt2,
  e^3), `calJ^ab = n^a_i . J_ij . n^b_j`, bosonic BdG (`nambu = 1/2`, Colpa diagonalisation, degenerate bands resolved
  by S^z when it is conserved). Input: `directions` or `angles`, `relax = true` (classical relaxation), in-plane DMI
  `Dp` or explicit DMI vectors, anisotropy `axis`, field vector `B`, `[model] bdg`, `spin_axis`. Checks: classical
  stationary point, stability with Goldstone modes (shifted k grid).
* Validation (`tests/test_noncollinear.py`): collinear limit identical to the reduced basis (Tables III-IV of the
  paper, Hall, magnetizations); triangular 120-degree dispersion; kagome q = 0 flat bands and D_z lift; umbrella
  canting of Elhajal et al.; example `kagome_afm_jarosite.toml`.
* Equilibrium magnetizations carry the `nambu` factor and band-resolved spin charges.
* Ribbons, tori and flakes for non-collinear (BdG) models: flake spin currents weighted by the spin charge of every
  component (nan when S^z is not conserved), `nambu` factor in the flake, outputs per physical site
  (`Flake.r_sites`); warning when the cut leaves edge spins off their classical stationary point
  (`noncollinear.edge_torque`); collinear-limit test for every finite geometry.
* Ribbon centre value from a linear fit at y = 0 (the slope from a linear Hall response no longer biases it), with
  a note when a linear transverse response makes the local profile differ from the bulk coefficient; `[ribbon] tau`
  may be a number.
* Example `kagome_afm_breathing.toml`: breathing kagome with the umbrella order (J1 != J2), nonreciprocal magnons and
  a second-order heat current, the first non-collinear case with a nonlinear response; finite-tau results in
  `bulk_<obs>_exact_tau.csv`, and `qkt run` warns when near-degenerate bands make the tau series ill-conditioned.

* Predefined lattices in `[lattice]`: `type = "square" | "square_neel" | "triangular" | "honeycomb" | "kagome" |
  "lieb"` (nearest-neighbour distance `a`); examples `kagome_fm.toml` and `lieb_ferrimagnet.toml`.
* Degenerate bands (flat bands): orbital moments averaged over each multiplet instead of diverging;
  `analysis.berry_curvature` and `analysis.chern_numbers`.
* `qkt bands`: high-symmetry path detected from the lattice (Gamma-M-K-Gamma, Gamma-X-M-Gamma).
* Clearer errors: spins vs sites count, DMI signs on bonds with two common neighbours.
* Automatic DMI signs from the bond's own equilateral triangle when there is no unique common nearest neighbour
  (down triangles of a breathing kagome lattice); example `kagome_breathing_fm.toml`: no inversion, reciprocal
  bands, so the second-order heat current is purely intrinsic (`kappa^(2) = 0`, `kappa^(0)` linear in the breathing).

## 0.3.0 (2026-12-13)

* Orbital angular momentum of the magnons (`orbital = true` in `[bulk]`; `analysis.orbital_moments`,
  `analysis.orbital_response`): Drude orbital current and branch-resolved polarization (SM of the paper).
* Flakes: net heat current through the central cut (energy pair current), with energy continuity.
* Force drive for spin: the tau^0 correction of the state (`transport = true`), and ribbons driven by Luttinger's
  potential for the spin current; both checked against each other.
* Temperatures in kelvin in the log when `[units] temperature = "K"`.
* Continuous integration (GitHub Actions, Python 3.9 and 3.12).
* `qinetic.literature` and `examples/reproductions/`: Fig. 5 of Kuwabara and Nasu (2026), Eqs. (89)-(91), and the
  curve of Varshney et al. (2023) on the same bands; force drive option `ordering = "varshney"`.
* `[torus]`: closed ribbon with a periodic temperature profile; zero net current, local coefficient (`j^W` at
  `tau = 0`, bulk as `(q l)^2 -> 0`).
* Curved temperature profiles (torus, ribbon plateau) use the Weyl local equilibrium at pair midpoints.
* `[units]` for spin currents (J/m); `[bulk] ordering` read from the input file.
* Ribbons: `direction = "across"` (current along the gradient, `realspace.ribbon_cross_profile`), with pair-current
  fluxes through cuts as a conservation check; `examples/afm_armchair_ribbon.toml` (Fig. 3 geometry).
* `analysis.kappa0_geometry`: metric / metric dipole / dispersion / rest split of the whole `kappa^(0)` (Fig. 2g of
  the paper), added to `decompose` for heat.

## 0.2.0 (2026-12-13)

* Force drive: `relaxation = "same"` (default; every order relaxes at `1/tau`, as the temperature gradient) or
  `"adiabatic"` (order `n` at `n/tau`, Varshney *et al.*). Version 0.1.0 used the adiabatic convention only, which
  halves the second-order Drude term of the force.
* `qinetic.analysis`: `kappa0` by sectors (`decompose`), second order at finite `tau` without expansion (`exact_tau`),
  currents in W/m (`[units]`, temperatures in kelvin), equilibrium magnetization profile of ribbons, plateau
  temperature profile (`profile = "plateau"`), net spin current through a cut of a flake.
* `examples/mnps3.toml`: `D2 = 0.01` meV and currents in W/m, as in the paper.
* Tests: gradient versus force with the same rate, Table III (sectors), finite `tau`, ribbon magnetization, MnPS3.
* Citation: G. Sáez, A. Qaiumzadeh and R. E. Troncoso, *Pure nonlinear transverse magnon heat current in a
  honeycomb antiferromagnet at zero field* (2026).

## 0.1.0 (2026-11-09)

* First release.
