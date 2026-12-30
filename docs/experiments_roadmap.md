# Virtual experiments: from response coefficients to laboratory signals

Each set-up takes the coefficients of the engine and a geometry, and returns the measured signal in laboratory
units (K, V, A/m, T). Each one is validated against published experiments or calculations (`benchmarks/`).
Module: `qinetic/experiments/`, one file per set-up.

| # | set-up | signal | engine input | new physics/code | status |
|---|---|---|---|---|---|
| 0 | laser heater (spot) | temperature and heat-current maps, trefoil | kappa^(n) | done (`geometries/heater.py`) | done |
| 1 | Hall bar with AC heater, lock-in at 2 omega | transverse Delta T(2 omega) | kappa^(n)_{c;ab}, kappa_xx | 2D heat equation in a bar with a tensor conductivity and a source; AC (omega, 2 omega) | done (`lockin_2omega`; benchmark hirata2025) |
| 2 | nonlocal magnon transport, Pt injector/detector | ISHE voltage vs distance d (1 omega electrical, 2 omega thermal) | spin conductivity, spin Seebeck | magnon chemical-potential diffusion, magnon relaxation length, interface spin-mixing conductance, spin Hall angle | done (`nonlocal_pt`; cornelissen2016) |
| 3 | edge spin accumulation (spin Nernst), Pt bars or Kerr | S^z(y) profile, ISHE voltage at the edges | alpha^s_xy, spin conductivity | spin diffusion with relaxation in a bar, interface | done (`edge_accumulation`; zhang2021) |
| 4 | longitudinal spin Seebeck (LSSE), magnet/Pt | ISHE voltage vs T, B | spin Seebeck coefficient | interface spin current, layered geometry | done (`spin_seebeck`; cornelissen2016) |
| 5 | NV-centre magnetometry (T1 relaxometry) | relaxation rate vs height and frequency | transverse spin correlation chi''(q, omega) | spin correlation functions from the bands; dipolar filter | done (`nv_relaxometry`; chatterjee2019, du2017) |
| 6 | THz / optical detection of magnon photocurrents | ISHE voltage or THz emission vs omega, polarization | optics engine (shift/injection) | detector conversion | done (`photocurrent_detection`; fujiwara2023, wang2024, vaidya2020) |
| 7 | inelastic neutron scattering | S(q, omega) intensities | bands and eigenvectors | dynamical structure factor, form factor | done (`neutron`; anderson1952, mourigal2013) |
| 8 | ARPES | I(k, omega) map, MDC/EDC | band + electron-phonon self-energy | Kramers-Kronig Sigma, resolution, Franck-Condon replicas | done (`arpes`; Engelsberg 1963, Moser 2013) |
| 9 | Brillouin light scattering | Stokes/anti-Stokes spectrum at q = (4 pi/lambda) sin theta | LSWT S^ab(q, omega), film models | magneto-optical vector, optical depth, DE asymmetry | done (`bls`; Kalinikos 1986, Camley 1982) |
| 10 | EELS | -Im 1/eps(q, omega) map | Lindhard chi0 (2D gas) | RPA, plasmon pole, Landau damping, f-sum | done (`eels`; Stern 1967) |
| 11 | optical absorption / Raman | absorbance (%), Raman intensity (cm^-1) | Bethe-Salpeter excitons, B1g ladder | 2D-sheet absorbance, thermal factors | done (`optical`; Shinada 1966, Berkelbach 2013) |
| 12 | STM | dI/dV(V) | BCS mean-field BdG model | Dynes DOS, thermal window | done (`stm`; Dynes 1978) |
| 13 | 3ω line heater | V_3ω(ω) → κ_xx | κ (phonon BTE, Callaway) | line-heater integral, slope method | done (`three_omega`; Cahill 1990) |
| 14 | phonon thermal Hall bar | ΔT_x, ΔT_y (odd in B) | κ_xx, κ_xy | bar inversion with antisymmetrization | done (`thermal_hall_bar`; Li 2020, Grissonnanche 2019) |
| 15 | chiral phonon magneto-optics | Zeeman splitting of the circular pair | phonon eigenvectors, Born charges | Juraschek–Spaldin moment, Lorentz force | done (`phonon_zeeman`; Baydin 2022) |
| 16 | nonlinear Hall, lock-in at 2ω | V_2ω ∝ I² | χ^(1) (Berry curvature dipole), Drude | open Hall bar, τ cancels | done (`nonlinear_hall_lockin`; Ma 2019, Kang 2019) |
| 17 | anomalous Hall of a metal | ρ_xy, V_xy(B) | σ_xy (Wannier interpolation) | tensor inversion | done (`anomalous_hall_metal`; Dheer 1967, Yao 2004) |
| 18 | harmonic Hall SOT | V_ω, V_2ω vs in-plane field | torques (Boltzmann, intrinsic) | macrospin, Hayashi analysis | done (`harmonic_hall`; Garello 2013, Hayashi 2014) |
| 19 | Kerr microscopy of accumulation | θ_K(y), θ_K(t_film) | Hall angles, diffusion lengths | probe and optical-depth averaging, C_MO input | done (`kerr_microscopy`; Choi 2023) |
| 20 | TR-MOKE | θ_K(t) after a pump | 3TM / M3TM | fluence → energy, probe averaging | done (`tr_moke`; Beaurepaire 1996) |
| 21 | LSSE of magnon polarons | anomalies of the spin Seebeck voltage vs field | magnon-phonon hybrid bands, polaron lifetimes | 3D YIG, TA/LA touching fields | done (`magnon_polarons`; Kikkawa 2016, Flebus 2017) |

**Notes from the implementation.** The Aharonov-Casher vertex (the default light coupling) is of order v/c of a
Zeeman vertex: electrically driven magnon photocurrents need a magnetoelectric (exchange-striction) vertex to be
measurable (benchmarks fujiwara2023, wang2024). Spin observables need a conserved S^z: in a canted (spin-flop)
phase the spin Seebeck and spin Nernst signals are not defined by the engine.

**Input file.** Every set-up runs from `[[experiment]]` tables (`experiments/runners.py`), with units in `[units]`.
