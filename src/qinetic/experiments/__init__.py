"""
Virtual experiments: laboratory signals (K, V, A/m, T, 1/s) from the response coefficients of the engine and a
geometry.  One module per set-up (docs/experiments_roadmap.md), each validated against published results in
benchmarks/.  The laser heater lives in geometries/heater.py.

  lockin_2omega           Hall bar with AC heaters, lock-in at omega and 2 omega (2D heat equation, tensor kappa^(n))
  edge_accumulation       spin Nernst edge accumulation with spin diffusion, open edges or heavy-metal contacts
  nonlocal_pt             nonlocal magnon transport between Pt strips (electrical 1 omega, thermal 2 omega)
  spin_seebeck            longitudinal spin Seebeck effect in a magnet|Pt bilayer
  neutron                 LSWT dynamical structure factor and unpolarized neutron intensity
  nv_relaxometry          NV-centre T1 relaxation rate from the transverse spin correlations
  photocurrent_detection  light-driven magnon currents: ISHE voltage in Pt, absorbance, THz emission
  magnon_polarons         magnon polarons in the spin Seebeck effect of YIG (Kikkawa et al. 2016)
  yig_polarons            YIG magnon polarons with magnon-phonon coherences (matrix Wigner equation)

Spectroscopy:
  arpes                   photoemission I(k, omega): electron-phonon kink, polaron replica bands, resolution
  bls                     Brillouin light scattering: Stokes/anti-Stokes, magneto-optics, Damon-Eshbach asymmetry
  eels                    RPA loss function of a 2D electron gas: plasmon, Landau damping, f-sum rule
  optical                 absorbance of excitons (2D layer) and two-magnon Raman in lab units
  stm                     tunnelling dI/dV: Dynes DOS, BdG lattice DOS, thermal smearing

Phonon and electron transport:
  three_omega             3-omega line heater: V_3omega(omega) -> kappa; Debye-Callaway substrate through phonon_scattering
  thermal_hall_bar        steady thermal Hall bar: Delta T_x, Delta T_y, inversion; kappa tensor from the engine
  phonon_zeeman           magnetic moment and Zeeman splitting of circularly polarized phonons
  nonlinear_hall_lockin   2 omega Hall voltage of the Berry curvature dipole (tau-independent ratio)
  anomalous_hall_metal    rho_xy from sigma_xy, anomalous Hall loop of a film
  harmonic_hall           1omega/2omega Hall voltages of a macrospin, SOT fields (Hayashi analysis)
  kerr_microscopy         Kerr scans of edge / surface spin and orbital accumulation
  tr_moke                 pump-probe Kerr trace of ultrafast demagnetization (M3TM, 3TM)
  transient_grating       transient thermal / magnon spin gratings from the space-time Boltzmann solver
  yig_number_relaxation   magnon-number relaxation of YIG: three-magnon dipolar, magnetoelastic, conversion
  nonlocal_extraction     joint (sigma_m, lambda_m, g_s) fit of nonlocal-distance data
"""
from . import (lockin_2omega, edge_accumulation, nonlocal_pt, spin_seebeck, neutron, nv_relaxometry,  # noqa: F401
               photocurrent_detection, magnon_polarons, arpes, bls, eels, optical, stm, three_omega,
               thermal_hall_bar, phonon_zeeman, nonlinear_hall_lockin, anomalous_hall_metal, harmonic_hall,
               kerr_microscopy, tr_moke, transient_grating, yig_number_relaxation, nonlocal_extraction, yig_polarons)

__all__ = ["lockin_2omega", "edge_accumulation", "nonlocal_pt", "spin_seebeck", "neutron", "nv_relaxometry",
           "photocurrent_detection", "magnon_polarons", "arpes", "bls", "eels", "optical", "stm", "three_omega",
           "thermal_hall_bar", "phonon_zeeman", "nonlinear_hall_lockin", "anomalous_hall_metal", "harmonic_hall",
           "kerr_microscopy", "tr_moke", "transient_grating", "yig_number_relaxation", "nonlocal_extraction",
           "yig_polarons"]
