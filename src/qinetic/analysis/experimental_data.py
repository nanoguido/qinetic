"""
Published experimental data shipped with the package, each with its provenance (where the numbers come from, how
they were transcribed, and the uncertainty this adds).  Used by the fitting tutorial (44) and its tests.

MnPS3 (honeycomb Neel antiferromagnet, S = 5/2, Mn-Mn distance d = 3.51 A, C2/m with a = sqrt3 d, b = 3 d):

  * mnps3_dispersion()  the low-temperature in-plane spin-wave dispersion of A. R. Wildes, B. Roessli, B. Lebech
    and K. W. Godfrey, J. Phys.: Condens. Matter 10, 6417 (1998), as replotted in Fig. 13 of A. R. Wildes,
    H. M. Ronnow, B. Roessli, M. J. Harris and K. W. Godfrey, Phys. Rev. B 74, 094422 (2006) (open-access copy:
    PSI repository DORA, psi:16495).  Digitized from the vector PDF rendered at 500 dpi (axis calibration on the tick
    marks: 72.4 px/meV and 679 px/rlu in panel (a), 242.6 px/meV and 6100 px/rlu in panel (b)); symbol centres read by
    eye on zoomed crops.  The 1998 article itself is not open access and was not used directly.  Digitization error:
    +-0.03 meV in panel (a) (the six [0k0] points read in both panels agree to 0.03 meV) and +-0.02 meV in panel (b),
    +-0.005 rlu in q.  Measurement errors: the error bars of panel (b) where visible; in panel (a) the bars are
    hidden by the symbols (radius 0.14 meV) and are taken as 0.10 meV, the scatter of the two measurements of the
    equivalent M points (11.69 and 11.55 meV: 0.14 / sqrt2).  The zone-centre gap is the value of the text of
    the 2006 article, 0.499(3) meV.
  * mnps3_zone_boundary()  Table I of A. R. Wildes, S. Okamoto and D. Xiao, Phys. Rev. B 103, 024424 (2021)
    (arXiv:2010.02898): Gaussian centres and full widths of the magnon at the zone corners J/N (+-4/3 0 l) and at the
    edge centres P (+-1 0 l), IN8, transcribed exactly, with the calculated resolution 0.9145 meV, the measured and
    calculated elastic widths 0.79(4) and 0.62 meV, and the neutron spin-echo splittings at J (64 ueV) and P
    (39.4 ueV) of T. Hicks, T. Keller and A. R. Wildes, J. Magn. Magn. Mater. 474, 512 (2019), as quoted there.
  * MNPS3_PUBLISHED  the exchange constants of the 1998 fit as quoted in the 2006 article (H = -2 sum_<ij> J_ij
    S_i.S_j over pairs, J < 0 antiferromagnetic): J1 = -0.77(9), J2 = -0.07(3), J3 = -0.18(1) meV, anisotropy
    g mu_B H_A = 0.0086(9) meV; converted to the package convention (H = sum over bonds of J S_i.S_j, each bond
    once, J > 0 antiferromagnetic): J = -2 J_W, i.e. 1.54(18), 0.14(6), 0.36(2) meV (as in examples/mnps3.toml and
    Cheng, Okamoto and Xiao, PRL 117, 217202 (2016)).  g mu_B H_A is the anisotropy field of linear spin-wave
    theory: with the package's single-ion term K (S^z)^2 and quantum_anisotropy = true it equals -K (2S - 1).

Reciprocal-lattice units: q = (2 pi h / a, 2 pi k / b) with a = sqrt3, b = 3 in units of d (the lattice of
examples/mnps3.toml, a1 = (sqrt3, 0)): h = 2/3 is the zone corner K (J, N) and h = 1 or k = 1 the edge centre M (P).
"""
import numpy as np

S_MNPS3 = 2.5
D_MNMN = 3.51                                                   # Angstrom
A_RLU, B_RLU = np.sqrt(3.0), 3.0                                # a and b in units of d

# ------------------------------------------------------------------ Wildes et al. 1998 via PRB 74, 094422 Fig. 13
# (direction, q in rlu, E meV, measurement error meV);  'h': along [h00] from Gamma through K (h = 2/3) to M (h = 1),
# 'k': along [0k0] from Gamma to M (k = 1).  Panel (a) points carry the error 0.10 meV (module docstring).
_FIG13A = [("h", 0.0987, 4.17), ("h", 0.150, 5.97), ("h", 0.200, 7.68), ("h", 0.250, 8.64), ("h", 0.300, 9.76),
           ("h", 0.399, 11.02), ("h", 0.499, 11.40), ("h", 0.660, 11.23), ("h", 0.820, 11.34), ("h", 0.898, 11.35),
           ("h", 1.000, 11.69), ("k", 1.000, 11.55), ("k", 0.800, 11.33), ("k", 0.601, 10.58), ("k", 0.503, 9.28),
           ("k", 0.451, 8.55), ("k", 0.401, 7.69), ("k", 0.300, 6.19)]
_FIG13B = [("k", 0.200, 4.36, 0.03), ("k", 0.1495, 3.62, 0.10), ("k", 0.0997, 1.99, 0.08), ("k", 0.080, 1.88, 0.18),
           ("k", 0.0595, 1.42, 0.08), ("k", 0.0398, 0.94, 0.20)]
_GAP = (0.499, 0.003)                                           # meV, text of PRB 74, 094422 (Sec. I)

MNPS3_PUBLISHED = dict(
    source="Wildes et al., J. Phys.: Condens. Matter 10, 6417 (1998), as quoted in PRB 74, 094422 (2006), Sec. I",
    wildes=dict(J1=(-0.77, 0.09), J2=(-0.07, 0.03), J3=(-0.18, 0.01), gmuBHA=(0.0086, 0.0009)),
    package=dict(J1=(1.54, 0.18), J2=(0.14, 0.06), J3=(0.36, 0.02), anisotropy_field=(0.0086, 0.0009)),
    gap=_GAP, S=S_MNPS3)


def rlu_to_cartesian(direction, q):
    """Cartesian wave vectors (units of 1/d) of points along [h00] ('h') or [0k0] ('k')."""
    q = np.atleast_1d(np.asarray(q, float))
    if direction == "h":
        return np.c_[2 * np.pi * q / A_RLU, np.zeros_like(q)]
    if direction == "k":
        return np.c_[np.zeros_like(q), 2 * np.pi * q / B_RLU]
    raise ValueError("direction 'h' or 'k'")


def mnps3_dispersion(digitization=True, q_error=0.005):
    """
    The digitized MnPS3 dispersion (module docstring).  Returns dict(k (M, 2) Cartesian in 1/d, omega (M,) meV,
    sigma (M,) meV, direction, q_rlu, measured_sigma, provenance).  sigma = measurement error, plus (digitization =
    True) the reading error in energy and the q reading error propagated with the local slope of the data.
    """
    rows = [(d, q, E, 0.10, 0.03) for d, q, E in _FIG13A] + [(d, q, E, s, 0.02) for d, q, E, s in _FIG13B]
    rows.append(("k", 0.0, _GAP[0], _GAP[1], 0.0))
    dirs = np.array([r[0] for r in rows]); qr = np.array([r[1] for r in rows]); E = np.array([r[2] for r in rows])
    s_meas = np.array([r[3] for r in rows]); s_dig = np.array([r[4] for r in rows])
    slope = np.zeros_like(E)
    for d in ("h", "k"):                                       # dE/dq along each direction from the data themselves
        idx = np.flatnonzero(dirs == d)
        o = idx[np.argsort(qr[idx])]
        slope[o] = np.abs(np.gradient(E[o], qr[o]))
    slope[qr == 0.0] = 0.0                                     # the gap is a text value
    sig = np.sqrt(s_meas ** 2 + (s_dig ** 2 + (slope * q_error * (qr > 0)) ** 2 if digitization else 0.0))
    k = np.vstack([rlu_to_cartesian(d, q) for d, q in zip(dirs, qr)])
    return dict(k=k, omega=E, sigma=sig, direction=dirs, q_rlu=qr, measured_sigma=s_meas,
                provenance=__doc__.split("  * mnps3_zone_boundary()")[0].split("  * mnps3_dispersion()")[1].strip())


def mnps3_zone_boundary():
    """Table I of Wildes, Okamoto and Xiao, PRB 103, 024424 (2021) and the resolution and spin-echo numbers quoted
    there (module docstring).  Energies and widths in meV; 'point': J/N (zone corners) or P (edge centres)."""
    table = [  # |h|, |l|, centre -Q, centre +Q, FWHM -Q, FWHM +Q (meV, errors in the last digit)
        (4 / 3, 0, (11.55, 0.01), (11.46, 0.01), (1.09, 0.03), (1.06, 0.03)),
        (4 / 3, 1, (11.62, 0.02), (11.43, 0.02), (1.05, 0.06), (1.09, 0.05)),
        (1.0, 0, (11.49, 0.01), (11.40, 0.01), (1.32, 0.04), (1.28, 0.03)),
        (1.0, 1, (11.43, 0.04), (11.32, 0.03), (1.26, 0.09), (1.24, 0.07))]
    return dict(table=table, point={4 / 3: "J/N", 1.0: "P"},
                resolution_calc=0.9145, elastic_width_measured=(0.79, 0.04), elastic_width_calc=0.62,
                spin_echo_splitting=dict(J=0.064, P=0.0394),
                source="Wildes, Okamoto and Xiao, PRB 103, 024424 (2021), Table I and text; spin echo: Hicks, Keller "
                       "and Wildes, JMMM 474, 512 (2019)")
