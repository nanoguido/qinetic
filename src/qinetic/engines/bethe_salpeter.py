"""
Two-particle problems: Bethe-Salpeter (ladder) equations for bound states and final-state interactions, and the RPA
bubble sum.  Four applications, each with its own conventions below:

  1. two-magnon bound states of a ferromagnet (exact two-magnon sector; Bethe 1931, Wortis 1963, Silberglitt and
     Torrance 1970)                                                                 -> FerromagnetTwoMagnon
  2. two-magnon Raman scattering (B1g) of the square-lattice Neel antiferromagnet with final-state interactions
     (Elliott and Thorpe 1969; Canali and Girvin 1992; Chubukov and Frenkel 1995)  -> SquareAFMRaman, SeparableLadder
  3. excitons of a gapped two-band model (massive Dirac, parabolic) with a Coulomb or Rytova-Keldysh interaction,
     their optical weights and valley (circular) selection rules                    -> IsotropicExcitons
  4. RPA susceptibilities: Stoner and Neel instabilities of a lattice Hubbard model, 2D plasmon
                                                                                     -> lindhard, ElectronGas2D, ...

hbar = k_B = 1; lattice constant 1 (sections 1, 2, 4 lattice parts); e^2 = 1 (sections 3, 4 Coulomb parts).

GENERIC LADDER WITH A SEPARABLE KERNEL (SeparableLadder)
    Two particles with total momentum fixed, pair energy E_p, interaction separable in a few channels f_a(p):
        H_2 = diag(E_p) + (1/N) sum_ab f_a(p) Gamma_ab f_b(p')
    Bare pair propagator G_ab(z) = (1/N) sum_p f_a(p) f_b(p) / (z - E_p), dressed (ladder sum, all orders):
        G_full(z) = (1 - G(z) Gamma)^-1 G(z)
    A probe that creates the pair with amplitude M(p) is put in as channel 0 (f_0 = M, Gamma_0b = 0); the response is
    chi(omega) = G_full_00(omega + i0) and the spectrum -Im chi / pi.  G is built from the spectral densities
    rho_ab(nu) = (1/N) sum_p f_a f_b delta(nu - E_p) (linear triangle method) and an exact Hilbert transform of the
    piecewise-linear rho.

1. TWO-MAGNON BOUND STATES OF A FERROMAGNET (hypercubic lattice, nearest neighbours, d = 1, 2, 3)
       H = -J sum_<ij> [S^x_i S^x_j + S^y_i S^y_j + Delta S^z_i S^z_j] - D sum_i (S^z_i)^2 - h sum_i S^z_i
   (J > 0 ferromagnetic; Delta: XXZ anisotropy; D > 0 easy-axis single-ion anisotropy, Silberglitt and Torrance,
   PRB 2, 772 (1970)).  One magnon: eps(k) = J S (z Delta - gamma(k)) + D (2S - 1) + h, gamma(k) = 2 sum_b cos k_b.
   The two-spin-deviation sector is solved EXACTLY (Wortis, Phys. Rev. 132, 85 (1963)).  In boson language
   (orthonormal states |1_i 1_j> and |2_i>) it is a free boson pair plus
       -J Delta sum_<ij> n_i n_j            nearest-neighbour Ising attraction
       + U sum_i n_i (n_i - 1),  U = -D     single-ion binding of the double deviation (S >= 1)
       + c sum_<ij> (a^dag_j n_j a_i + a^dag_i n_i a_j + h.c.)   kinematic (hopping onto an occupied site)
   with c = J S (1 - sqrt(1 - 1/2S)): it turns the bosonic amplitude -J S sqrt2 of |1_i 1_j> -> |2_j> into the exact
   spin value -J sqrt(S (2S - 1)).  For S = 1/2 (c = J S) the double deviation decouples exactly; it is the
   unphysical state and is pushed away with a large U (hard core).  The four-magnon vertex, with
   H_4 = (1/N) sum_{1+2=3+4} V(1,2;3,4) a^dag_1 a^dag_2 a_3 a_4 (symmetrized), reads
       V = -J Delta [gamma(k1 - k3) + gamma(k1 - k4)]/4 + (c/2) [gamma(k1) + gamma(k2) + gamma(k3) + gamma(k4)] + U.
   vertex='hp' uses the Holstein-Primakoff vertex truncated at the quartic order (c = J/4, the 1/S expansion of the
   exact c), identical to magnon_interactions.FerromagnetQuartic.vertex.
   Two-particle (Bethe-Salpeter = Schroedinger) equation, pair state sum_q phi(q) a^dag_{K/2+q} a^dag_{K/2-q}|0>:
       E phi(q) = E_0(K, q) phi(q) + (2/N) sum_q' V(K/2+q, K/2-q; K/2+q', K/2-q') phi(q'),
       E_0 = A_0 - 4 J S sum_b cos(K_b/2) cos q_b,   A_0 = 2 [z J S Delta + D (2S - 1) + h].
   The kernel is separable in the channels f = (1, cos q_1, ..., cos q_d):
       M_00 = U, M_0b = M_b0 = 2 c cos(K_b/2), M_bb' = -J Delta delta_bb',
   so bound states (infinite lattice) are the zeros of det[1 - 2 G(E) M] outside the continuum, with the lattice
   Green functions G_ab(E) = int d^dq/(2pi)^d f_a f_b / (E - E_0(q)) (first q integral analytic).  mesh_spectrum
   diagonalizes the same equation on a finite periodic lattice N^d (it equals exact diagonalization of the spin
   Hamiltonian in the two-deviation sector).
   Closed forms (relative-coordinate solution, Bethe 1931 / Wortis 1963): chain, S = 1/2, XXZ:
       E_b(K) = J (Delta^2 - cos^2(K/2)) / Delta   (Delta = 1: E_b = J S (1 - cos K))   for |cos(K/2)| < Delta.

2. TWO-MAGNON RAMAN SCATTERING, B1g, SQUARE-LATTICE NEEL AFM (H = J sum S.S, J > 0)
   LSWT: Omega_q = 4 J S sqrt(1 - gamma_q^2), gamma_q = (cos q_x + cos q_y)/2.  Fleury-Loudon B1g operator; in the
   ladder approximation with the final-state interaction (Chubukov and Frenkel, PRB 52, 9760 (1995), Eqs. (41)-(45);
   Canali and Girvin, PRB 45, 7127 (1992)):
       H_int = -(8J/N) sum'_k sum'_l gamma_{k-l} a^dag_k b^dag_-k b_-l a_l    (B1g part: gamma~_k gamma~_l,
       gamma~ = (cos q_x - cos q_y)/2; sum' over the magnetic zone, N sites)
       R_B1g(omega) ~ -Im [I / (1 + I/4S)],  I = (1/N) sum'_q (cos q_x - cos q_y)^2 / (wbar - Omegabar_q + i0)
   with wbar = omega/8JS, Omegabar_q = sqrt(1 - gamma_q^2).  vertex='cf': M_q = cos q_x - cos q_y (their Eq. (45));
   vertex='lswt': M_q = (cos q_x - cos q_y)/sqrt(1 - gamma_q^2) (the full LSWT B1g vertex, their Eq. (39)).

3. EXCITONS (Bethe-Salpeter equation, Tamm-Dancoff, direct screened term, pair momentum Q = 0)
       E A(k) = [e_c(k) - e_v(k)] A(k) - int d^2k'/(2pi)^2 W(|k - k'|) <c k|c k'> <v k'|v k> A(k')
   W(q) = 2 pi / (eps q (1 + r0 q)) (Rytova 1967; Keldysh, JETP Lett. 29, 658 (1979)); r0 = 0: Coulomb.
   Massive Dirac valley tau:  h = v (tau k_x s_x + k_y s_y) + (Delta/2) s_z   (hBN- or TMD-like two-band model);
   parabolic two-band:  e_c - e_v = E_g + k^2/2mu (no form factor).  Both are isotropic: A(k) = a(k) e^{i m phi},
   and the form factor (c c' + s s' e^{i(phi'-phi)})^2 (c = cos theta/2, s = sin theta/2, cos theta = Delta/2e_k)
   reduces the kernel to radial harmonics W_l(k, k') = (1/2pi) int dalpha W cos(l alpha).  The Coulomb part is
   closed form (Legendre functions Q_{l-1/2}, elliptic integrals); its logarithmic diagonal singularity is
   subtracted with the exact identity int k'dk' W_0^C(k,k') (kappa^2 + k'^2)^-3/2 = 2pi/(eps kappa sqrt(kappa^2+k^2)).
   Parabolic limit (Delta >> binding): 2D hydrogen, E_n = E_g - Ry*/(n - 1/2)^2, Ry* = mu/(2 eps^2), a* = eps/mu,
   |psi_ns(0)|^2 = 1/(pi a*^2 (n - 1/2)^3) (Shinada and Sugano, J. Phys. Soc. Jpn. 21, 1936 (1966)).
   Optical selection rules (valley tau): <c|v_x + i tau v_y|v> = v (1 + cos theta) couples to m = 0 (s excitons);
   <c|v_x - i tau v_y|v> = -v (1 - cos theta) e^{-2 i tau phi} couples to m = -2 tau.  Interband circular
   polarization eta(k) = 2 tau cos theta / (1 + cos^2 theta) (Yao, Xiao and Niu, PRB 77, 235406 (2008)).

   Exciton Berry curvature and exciton Hall effect (finite centre-of-mass momentum Q; FiniteMomentumExcitons).
   Exciton at Q (W. Yao and Q. Niu, PRL 101, 106401 (2008), YN below):
       |X_Q> = sum_k F_Q(k) c^dag_{c, k + alpha Q} c_{v, k - beta Q} |0>,   alpha = m_e/M, beta = m_h/M = 1 - alpha
   (hole momentum -k + beta Q; massive Dirac: m_e = m_h, alpha = beta = 1/2).  BSE at Q (direct screened term):
       E F(k) = [e_c(k + alpha Q) - e_v(k - beta Q)] F(k)
                - int d^2k'/(2pi)^2 W(|k - k'|) <c, k+alpha Q | c, k'+alpha Q> <v, k'-beta Q | v, k-beta Q> F(k').
   It is solved on a polar grid of the relative momentum k (radial nodes of radial_grid, n_phi angles), writing the
   kernel as W M = W + W (M - 1): the pure interaction W is the radial-harmonic operator of the Q = 0 solver (closed
   form, regularized diagonal; angular harmonics |m| <= n_phi/2), the remainder W (M - 1) is bounded (M -> 1 at
   k' = k in the smooth gauge u_c = (cos theta/2, sin theta/2 e^{i tau phi}), u_v = (-sin theta/2 e^{-i tau phi},
   cos theta/2)) and is summed point by point.  At Q = 0 the energies equal the radial solver's per m.
   Berry curvature of the exciton band (A = i<X_Q|grad_Q X_Q>, Omega = d_x A_y - d_y A_x; the same sign convention as
   the band curvature Omega_c = -tau v^2 Delta / (4 d^3), d = sqrt(Delta^2/4 + v^2 k^2), of the conduction band):
   gauge-invariant plaquette (Wilson loop) of the overlaps
       <X_Q|X_Q'> = sum_k F_Q(k)^* F_Q'(k) <c, k+alpha Q|c, k+alpha Q'> <v, k-beta Q'|v, k-beta Q>,
       Omega(Q) = -arg(S_12 S_23 S_34 S_41) / delta^2      (corners counter-clockwise around Q)
   (Fukui, Hatsugai and Suzuki, J. Phys. Soc. Jpn. 74, 1674 (2005)), exact for any gauge of the Bloch states and of
   the envelope.  YN Eq. (1) splits it into the band term with the envelope weight,
       Omega_band(Q) = sum_k |F_Q(k)|^2 [alpha^2 Omega_c(k + alpha Q) + beta^2 Omega_h(-k + beta Q)],
       Omega_h(p) = -Omega_v(-p)       (hole curvature, opposite to the valence electron's; Zhou, Shan, Yao, Xiao,
                                         PRL 115, 166803 (2015))
   plus envelope terms (the Q dependence of F).  With |F|^2 normalized, the band term carries the total flux
       int d^2Q Omega_band = int d^2p Omega_c + int d^2p Omega_h = -2 pi tau   (two half-quantized Dirac fluxes),
   whatever the interaction.  Time reversal maps valley tau at Q to valley -tau at -Q: Omega_{-tau}(-Q) =
   -Omega_tau(Q), and isotropy gives a valley-odd curvature, Omega_{-tau}(Q) = -Omega_tau(Q).
   Exciton Hall effect (YN Eqs. (2a), (2b)): a force F on the centre of mass gives the anomalous velocity
   -Qdot x Omega z_hat = Omega F_x y_hat (hbar Qdot = F_x x_hat), so the exciton current density of valley tau is
       J_y = F_x sigma_tau,   sigma_tau = int d^2Q/(2pi)^2 f(E_Q - mu) Omega_tau(Q)      (hbar = 1)
   (f the Bose function); the valley Hall coefficient is sigma_+ - sigma_- = 2 sigma_+, the total sigma_+ + sigma_- = 0.
   When f is constant over the region of the curvature (k_B T much larger than the exciton kinetic energy there),
   sigma = (1/h)(Phi/2 pi) zeta/(1 - zeta), zeta = e^{mu/T}, Phi = int d^2Q Omega (YN, after Eq. (3)).

4. RPA
   Lindhard bubble (per spin, times the spin degeneracy g_s):
       chi0(q, w) = g_s (1/N) sum_k [f(e_k) - f(e_{k+q})] / (w + e_k - e_{k+q} + i eta)
   (chi0 < 0 in the static limit; density response chi = chi0 / (1 - v_q chi0)).  Hubbard U sum n_up n_dn:
   spin susceptibility chi_s = chi0_s / (1 - U chi0_s), chi0_s = -chi0/g_s >= 0 (static); instability at
   U chi0_s(q, 0) = 1: Stoner (q = 0, chi0_s = int rho (-f')) and Neel (q = (pi, pi) at half filling).
   2D electron gas, v_q = 2 pi/(eps q): plasmon from 1 = v_q Re chi0(q, w), w_p -> sqrt(2 pi n q / (eps m))
   (Stern, PRL 18, 546 (1967)).
"""
from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipe, ellipkm1, roots_legendre

from .. import parallel
from .magnon_interactions import Patch


# ====================================================================================== generic ladder machinery
def hilbert_linear(nu, rho, z):
    """int rho(nu') / (z - nu') dnu' for rho piecewise linear on the ascending grid nu (rho (..., n_nu)), at the
    complex points z (n_z,) (Im z > 0: retarded; Im z = +1e-12 gives the principal value and -i pi rho).
    Segment [a, b]: rho_a L + s [(z - a) L - (b - a)], L = ln((z - a)/(z - b)), s the slope; the bracket is
    (z - a) phi(u), phi(u) = -ln(1 - u) - u, u = (b - a)/(z - a), summed as a series for small |u| (no
    cancellation on fine grids).  Returns (..., n_z)."""
    nu = np.asarray(nu, float)
    rho = np.asarray(rho, float)
    z = np.atleast_1d(np.asarray(z, complex))
    a, b = nu[:-1], nu[1:]
    ra, rb = rho[..., :-1], rho[..., 1:]
    s = (rb - ra) / (b - a)
    za = z[:, None] - a[None, :]
    L = np.log(za) - np.log(z[:, None] - b[None, :])                       # (n_z, n_seg)
    u = (b - a)[None, :] / za
    small = np.abs(u) < 1e-2
    us = np.where(small, u, 0.0)
    series = sum(us ** k / k for k in range(2, 10))                         # -ln(1 - u) - u, error |u|^10
    phi = np.where(small, series, L - u)
    L = np.where(small, u + series, L)
    return np.einsum("...j,ij->...i", ra, L) + np.einsum("...j,ij->...i", s, za * phi)


def triangle_density(E, g, cell_area, nu, chunk=8):
    """int d^2p g(p) delta(nu - E(p)) for E (m, m) and g (n_g, m, m) given on the vertices of a regular patch grid,
    both linear on each of the two triangles of every cell (linear triangle method; the same formula as
    magnon_interactions.delta_integral, with the vertices sorted once since the order of nu - E does not depend
    on nu).  Returns (n_g, n_nu)."""
    E = np.asarray(E, float)
    g = np.asarray(g, float)
    nu = np.asarray(nu, float)
    n1, n2 = E.shape[0] - 1, E.shape[1] - 1
    A = 0.5 * cell_area
    out = np.zeros((g.shape[0], len(nu)))
    for t in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
        Ev = np.stack([E[i:i + n1, j:j + n2].ravel() for i, j in t], -1)              # (T, 3)
        Gv = np.stack([g[:, i:i + n1, j:j + n2].reshape(g.shape[0], -1) for i, j in t], -1)   # (n_g, T, 3)
        o = np.argsort(Ev, -1)
        Ev = np.take_along_axis(Ev, o, -1)
        Gv = np.take_along_axis(Gv, np.broadcast_to(o[None], Gv.shape), -1)
        e1, e2, e3 = Ev[:, 0], Ev[:, 1], Ev[:, 2]
        g1, g2, g3 = Gv[..., 0], Gv[..., 1], Gv[..., 2]
        d21, d31, d32 = e2 - e1, e3 - e1, e3 - e2
        for s in range(0, len(nu), chunk):
            x = nu[s:s + chunk][:, None]                                            # (c, 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                lo = (e1 < x) & (x <= e2)
                hi = (e2 < x) & (x <= e3)
                t31 = np.where(d31 > 0, (x - e1) / d31, 0.0)
                t21 = np.where(d21 > 0, (x - e1) / d21, 0.0)
                t32 = np.where(d32 > 0, (x - e2) / d32, 0.0)
                w_lo = np.where(lo, 2 * A * (x - e1) / (d21 * d31), 0.0)
                w_hi = np.where(hi, 2 * A * (e3 - x) / (d31 * d32), 0.0)
            g13 = g1[:, None] + t31[None] * (g3 - g1)[:, None]                       # (n_g, c, T)
            g_lo = 0.5 * (g13 + g1[:, None] + t21[None] * (g2 - g1)[:, None])
            g_hi = 0.5 * (g13 + g2[:, None] + t32[None] * (g3 - g2)[:, None])
            out[:, s:s + chunk] += np.sum(w_lo[None] * g_lo + w_hi[None] * g_hi, -1)
    return out


def _sorted_triangles(E, g):
    """Vertices of the two triangles of every cell of a patch grid, sorted by energy: (e (T, 3), G (n_g, T, 3))."""
    n1, n2 = E.shape[0] - 1, E.shape[1] - 1
    Es, Gs = [], []
    for t in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
        Ev = np.stack([E[i:i + n1, j:j + n2].ravel() for i, j in t], -1)
        Gv = np.stack([g[:, i:i + n1, j:j + n2].reshape(g.shape[0], -1) for i, j in t], -1)
        o = np.argsort(Ev, -1)
        Es.append(np.take_along_axis(Ev, o, -1))
        Gs.append(np.take_along_axis(Gv, np.broadcast_to(o[None], Gv.shape), -1))
    return Es, Gs


def _cumulative_block(Ev, Gv, A, nu):
    """triangle_cumulative of one block of sorted triangles: each triangle touches only the levels inside its
    energy range [e1, e3] (the partial areas, gathered with bincount); every level above e3 gets the full weight
    (one entry at the first such level, then a cumulative sum)."""
    n_g, n_nu = Gv.shape[0], len(nu)
    e1, e2, e3 = Ev[:, 0], Ev[:, 1], Ev[:, 2]
    g1, g2, g3 = Gv[..., 0], Gv[..., 1], Gv[..., 2]
    full = A * (g1 + g2 + g3) / 3
    ia = np.searchsorted(nu, e1, side="right")                     # first level with nu > e1
    ib = np.searchsorted(nu, e2, side="right")
    ic = np.searchsorted(nu, e3, side="right")
    out = np.zeros((n_g, n_nu + 1))
    for r in range(n_g):
        out[r] += np.bincount(ic, full[r], n_nu + 1)
    out = np.cumsum(out, axis=1)[:, :n_nu]
    for lo_part, i0, i1 in ((True, ia, ib), (False, ib, ic)):
        cnt = i1 - i0
        tri = np.repeat(np.arange(len(e1)), cnt)
        if tri.size == 0:
            continue
        lev = np.arange(tri.size) - np.repeat(np.cumsum(cnt) - cnt, cnt) + i0[tri]
        x = nu[lev]
        a1, a2, a3 = e1[tri], e2[tri], e3[tri]
        t31 = (x - a1) / (a3 - a1)
        G1, G2, G3 = g1[:, tri], g2[:, tri], g3[:, tri]
        if lo_part:                                                # e1 < x <= e2: corner at vertex 1
            t21 = (x - a1) / (a2 - a1)
            val = A * (t21 * t31) * ((G1 + (G1 + t21 * (G2 - G1)) + (G1 + t31 * (G3 - G1))) / 3)
        else:                                                      # e2 < x <= e3: whole minus the corner at 3
            t32 = (x - a2) / (a3 - a2)
            c_hi = (G3 + (G1 + t31 * (G3 - G1)) + (G2 + t32 * (G3 - G2))) / 3
            val = full[:, tri] - A * ((1 - t31) * (1 - t32)) * c_hi
        for r in range(n_g):
            out[r] += np.bincount(lev, val[r], n_nu)
    return out


def triangle_cumulative(E, g, cell_area, nu, chunk=8, block=65536, workers=None):
    """int d^2p g(p) theta(nu - E(p)) for E (m, m) and g (n_g, m, m) on the vertices of a regular patch grid, both
    linear on each of the two triangles of every cell (exact for that interpolation: the part of a triangle below
    the level nu is a triangle, or the whole minus a triangle).  Its nu-derivative is triangle_density; unlike a
    sampled density it is continuous at van Hove singularities and ends at the exact total weight.
    nu must be increasing.  Each triangle is evaluated only at the levels inside its energy range (cost ~ triangles
    + levels, not their product); blocks of `block` triangles run on parallel.pmap (workers; None: from the
    environment) and are summed in a fixed order, so the result does not depend on workers.  chunk: unused (kept
    for backward compatibility).  Returns (n_g, n_nu)."""
    E = np.asarray(E, float)
    g = np.asarray(g, float)
    nu = np.asarray(nu, float)
    if np.any(np.diff(nu) < 0):
        raise ValueError("triangle_cumulative: nu must be increasing")
    A = 0.5 * cell_area
    Es, Gs = _sorted_triangles(E, g)
    jobs = [(t, sl) for t in range(2) for sl in (slice(s, s + block) for s in range(0, len(Es[t]), block))]
    nw = 1 if len(Es[0]) + len(Es[1]) < 4 * block else workers               # small grids: no pool
    parts = parallel.pmap(lambda j: _cumulative_block(Es[j[0]][j[1]], Gs[j[0]][:, j[1]], A, nu), jobs, workers=nw)
    out = np.zeros((g.shape[0], len(nu)))
    for part in parts:
        out += part
    return out


def hilbert_histogram(nu, dens, z):
    """sum_segments dens_j int_{nu_j}^{nu_j+1} dnu' / (z - nu') for a piecewise-constant density dens (..., n_nu - 1)
    (= weight of the segment / its width), at the complex points z (n_z,).  Returns (..., n_z)."""
    nu = np.asarray(nu, float)
    z = np.atleast_1d(np.asarray(z, complex))
    a, b = nu[:-1], nu[1:]
    za = z[:, None] - a[None, :]
    u = (b - a)[None, :] / za
    small = np.abs(u) < 1e-2
    us = np.where(small, u, 0.0)
    L = np.where(small, sum(us ** k / k for k in range(1, 10)), np.log(za) - np.log(z[:, None] - b[None, :]))
    return np.einsum("...j,ij->...i", np.asarray(dens, float), L)


class SeparableLadder:
    """Ladder sum of a two-particle problem with a separable kernel (see the module docstring), from the cumulative
    spectral weights W_ab(nu) = (1/N) sum_p f_a f_b theta(nu - E_p) (n_ch, n_ch, n_nu) on the grid nu (the total
    weight is kept exactly: the density is the histogram of W on the grid)."""

    def __init__(self, nu, cumulative):
        self.nu = np.asarray(nu, float)
        self.cumulative = np.asarray(cumulative, float)

    @property
    def nu_mid(self):
        return 0.5 * (self.nu[1:] + self.nu[:-1])

    @property
    def rho(self):
        """Spectral densities rho_ab on the segments (centres nu_mid)."""
        return np.diff(self.cumulative, axis=-1) / np.diff(self.nu)

    @classmethod
    def from_patches(cls, energy, channels, patches, measure, nu, chunk=8):
        """W_ab(nu) = measure * sum_patches int d^2p f_a(p) f_b(p) theta(nu - E(p)) (linear triangles).
        energy(p) and channels[a](p) take Cartesian points (..., 2); measure: 1/area of the zone (times symmetry
        factors) so that the weights are per pair state.  The grid nu must reach above the largest E."""
        nu = np.asarray(nu, float)
        n = len(channels)
        pairs = [(a, b) for a in range(n) for b in range(a, n)]
        W = np.zeros((n, n, len(nu)))
        for P in patches:
            V = P.vertices()
            E = energy(V)
            F = [f(V) for f in channels]
            g = np.stack([F[a] * F[b] for a, b in pairs])                   # (n_pairs, m, m)
            val = triangle_cumulative(E, g, P.area() / P.n ** 2, nu, chunk) * measure
            for i, (a, b) in enumerate(pairs):
                W[a, b] += val[i]
        for a, b in pairs:
            W[b, a] = W[a, b]
        return cls(nu, W)

    def green(self, omega, eta=1e-12):
        """Bare pair propagator G_ab(omega + i eta), (n_omega, n_ch, n_ch).  Real part: Hilbert transform of the
        weight-conserving histogram.  Imaginary part on the real axis (eta -> 0): -pi rho_ab(omega) with rho
        interpolated linearly between the segment centres; the histogram value itself is a staircase, whose steps
        (~ rho' d nu) would move the maximum of a sharp response by a fraction of a segment."""
        omega = np.atleast_1d(np.asarray(omega, float))
        G = hilbert_histogram(self.nu, self.rho, omega + 1j * eta)
        if eta < 1e-8:
            mid, rho = self.nu_mid, self.rho
            inside = (omega > self.nu[0]) & (omega < self.nu[-1])
            im = np.zeros(rho.shape[:-1] + omega.shape)
            for idx in np.ndindex(rho.shape[:-1]):
                im[idx] = np.interp(omega, mid, rho[idx])
            G = G.real + 1j * np.where(inside, -pi * im, G.imag)
        return np.moveaxis(G, -1, 0)

    def response(self, omega, Gamma, source=0, eta=1e-12):
        """chi(omega) = [(1 - G Gamma)^-1 G]_{source, source} (complex); -Im chi / pi is the spectrum."""
        G = self.green(omega, eta)
        Gamma = np.asarray(Gamma, float)
        n = G.shape[-1]
        X = np.linalg.solve(np.eye(n)[None] - G @ Gamma[None], G)
        return X[:, source, source]


def peak(x, y):
    """Position and height of the maximum of y(x) (parabola through the largest sample and its neighbours)."""
    i = int(np.argmax(y))
    i = min(max(i, 1), len(y) - 2)
    x0, x1, x2 = x[i - 1:i + 2]
    y0, y1, y2 = y[i - 1:i + 2]
    den = (x0 - x1) * (x0 - x2) * (x1 - x2)
    A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
    B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
    C = y1 - A * x1 * x1 - B * x1
    xp = -B / (2 * A)
    return float(xp), float(A * xp * xp + B * xp + C)


def peak_fit(x, y, frac=0.03):
    """Maximum of a broad peak sampled with small noise (e.g. the staircase of a histogram density): cubic
    least-squares fit to the contiguous samples within frac of the largest one, and its stationary point."""
    i = int(np.argmax(y))
    lo, hi = i, i
    while lo > 0 and y[lo - 1] > (1 - frac) * y[i]:
        lo -= 1
    while hi < len(y) - 1 and y[hi + 1] > (1 - frac) * y[i]:
        hi += 1
    if hi - lo < 6:
        return peak(x, y)
    xs = x[lo:hi + 1] - x[i]
    c = np.polyfit(xs, y[lo:hi + 1], 3)
    r = np.roots(np.polyder(c))
    r = r[np.isreal(r)].real
    r = r[(r >= xs[0]) & (r <= xs[-1])]
    xp = r[np.argmax(np.polyval(c, r))]
    return float(xp + x[i]), float(np.polyval(c, xp))


# ====================================================================================== 1. two-magnon bound states
def _ring_integrals(zp, B):
    """int dq/2pi cos^n q / (zp + B cos q), n = 0, 1, 2, for |zp| > |B| (outside the band)."""
    zp = np.asarray(zp, float)
    B = float(B)
    beta = B / zp
    small = np.abs(beta) < 1e-3
    with np.errstate(divide="ignore", invalid="ignore"):
        I0 = np.sign(zp) / np.sqrt(zp * zp - B * B)
        I1 = (1 - zp * I0) / B
        I2 = -zp * I1 / B
    b2 = beta * beta
    I0s = (1 + b2 / 2 + 3 * b2 * b2 / 8 + 5 * b2 ** 3 / 16) / zp
    I1s = -beta * (0.5 + 3 * b2 / 8 + 5 * b2 * b2 / 16) / zp
    I2s = (0.5 + 3 * b2 / 8 + 5 * b2 * b2 / 16) / zp
    return np.where(small, I0s, I0), np.where(small, I1s, I1), np.where(small, I2s, I2)


def _clustered_ring(n, a=0.99):
    """Trapezoid nodes and weights of int dq/2pi over the ring [-pi, pi), clustered at q = 0 and pi
    (q = u - (a/2) sin 2u; periodic map, so the rule stays spectrally accurate)."""
    u = -pi + 2 * pi * np.arange(n) / n
    return u - 0.5 * a * np.sin(2 * u), (1 - a * np.cos(2 * u)) / n


class FerromagnetTwoMagnon:
    """Exact two-magnon sector of the nearest-neighbour XXZ ferromagnet with single-ion anisotropy on the d-dimensional
    hypercubic lattice (module docstring, section 1)."""

    def __init__(self, d=1, S=0.5, J=1.0, Delta=1.0, D=0.0, h=0.0, vertex="exact", hardcore_U=1e5):
        self.d, self.z = int(d), 2 * int(d)
        self.S, self.J, self.Delta, self.D, self.h = float(S), float(J), float(Delta), float(D), float(h)
        self.kind = vertex
        self.hardcore = vertex == "exact" and abs(self.S - 0.5) < 1e-12
        if vertex == "exact":
            self.c = self.J * self.S * (1 - sqrt(max(0.0, 1 - 1 / (2 * self.S))))
        elif vertex == "hp":
            self.c = self.J / 4
        else:
            raise ValueError("vertex: 'exact' or 'hp'")
        self.U = hardcore_U * self.J if self.hardcore else -self.D
        self.A0 = 2 * (self.z * self.J * self.S * self.Delta + self.D * (2 * self.S - 1) + self.h)

    @classmethod
    def from_config(cls, cfg, d=None, **kw):
        """From a Qinetic input (package conventions H = sum J S.S with J < 0 ferromagnetic, K (S^z)^2 with K < 0
        easy axis, field [field] Bz): J -> -J, D = -K, h = Bz.  d: 2 for a square lattice by default."""
        S = float(cfg["model"]["S"])
        J = -float(cfg["interaction"][0]["J"])
        D = -float(cfg.get("anisotropy", {}).get("K", 0.0))
        h = float(cfg.get("field", {}).get("Bz", 0.0))
        return cls(d=d or 2, S=S, J=J, D=D, h=h, **kw)

    # ---------------------------------------------------------------- one and two magnons
    def gamma(self, k):
        return 2 * np.sum(np.cos(np.asarray(k, float)), -1)

    def eps(self, k):
        """One-magnon energy (exact)."""
        return (self.J * self.S * (self.z * self.Delta - self.gamma(k)) + self.D * (2 * self.S - 1) + self.h)

    def vertex(self, k1, k2, k3, k4):
        """Symmetrized V(1,2;3,4) of H_4 = (1/N) sum V a^dag_1 a^dag_2 a_3 a_4 (module docstring)."""
        g = self.gamma
        return (-self.J * self.Delta * (g(k1 - k3) + g(k1 - k4)) / 4
                + 0.5 * self.c * (g(k1) + g(k2) + g(k3) + g(k4)) + self.U)

    def continuum(self, K):
        """Lower and upper edge of the two-magnon continuum at total momentum K."""
        B = 4 * self.J * self.S * np.abs(np.cos(0.5 * np.atleast_1d(np.asarray(K, float))))
        return self.A0 - float(np.sum(B)), self.A0 + float(np.sum(B))

    # ---------------------------------------------------------------- finite periodic lattice
    def mesh_spectrum(self, nK, N, vectors=False):
        """Two-magnon energies at K = 2 pi nK / N on the periodic N^d lattice (exact; equals exact diagonalization
        of the spin Hamiltonian in the two-deviation sector with momentum K).  For S = 1/2 the unphysical double
        occupancy (energy ~ 2U) is removed."""
        d = self.d
        nK = np.atleast_1d(np.asarray(nK, int)) % N
        n = np.stack(np.meshgrid(*[np.arange(N)] * d, indexing="ij"), -1).reshape(-1, d)
        idx = lambda m: np.ravel_multi_index(tuple(m.T), (N,) * d)
        partner = idx((nK[None, :] - n) % N)
        me = np.arange(len(n))
        keep = me <= partner
        cols = []
        for i in me[keep]:
            v = np.zeros(len(n))
            if partner[i] == i:
                v[i] = 1.0
            else:
                v[i] = v[partner[i]] = 1 / sqrt(2)
            cols.append(v)
        Q = np.array(cols).T
        p = 2 * pi * n / N
        K = 2 * pi * nK / N
        Ep = self.eps(p) + self.eps(K[None, :] - p)
        V = self.vertex(p[:, None], (K - p)[:, None], p[None, :], (K - p)[None, :])
        H = np.diag(Ep) + 2.0 / N ** d * V
        Hs = Q.T @ H @ Q
        E, X = np.linalg.eigh(Hs)
        if self.hardcore:
            ok = E < self.A0 + self.U
            E, X = E[ok], X[:, ok]
        return (E, Q @ X) if vectors else E

    # ---------------------------------------------------------------- infinite lattice: T-matrix
    def kernel_matrix(self, K):
        """M of V(q, q') = sum_ab f_a(q) M_ab f_b(q'), channels f = (1, cos q_1, ..., cos q_d)."""
        K = np.atleast_1d(np.asarray(K, float))
        M = np.zeros((self.d + 1, self.d + 1))
        M[0, 0] = self.U
        for b in range(self.d):
            M[0, b + 1] = M[b + 1, 0] = 2 * self.c * np.cos(K[b] / 2)
            M[b + 1, b + 1] = -self.J * self.Delta
        return M

    def green(self, K, E, n=2048):
        """Lattice pair Green functions G_ab(E) = int d^dq/(2pi)^d f_a f_b / (E - E_0(K, q)), E outside the
        continuum (q_1 analytic, the others by a clustered trapezoid rule with n points per direction)."""
        K = np.atleast_1d(np.asarray(K, float))
        B = 4 * self.J * self.S * np.cos(K / 2)                 # E - E_0 = (E - A0) + sum_b B_b cos q_b
        z = E - self.A0
        d = self.d
        G = np.zeros((d + 1, d + 1))
        if d == 1:
            I0, I1, I2 = _ring_integrals(np.array([z]), B[0])
            G[0, 0], G[0, 1], G[1, 1] = I0[0], I1[0], I2[0]
            G[1, 0] = G[0, 1]
            return G
        q, w = _clustered_ring(n)
        grids = np.meshgrid(*[q] * (d - 1), indexing="ij")
        W = np.ones_like(grids[0])
        for wb in np.meshgrid(*[w] * (d - 1), indexing="ij"):
            W = W * wb
        cosq = [np.cos(g) for g in grids]                     # directions 2..d
        zp = z + sum(B[b + 1] * cosq[b] for b in range(d - 1))
        I0, I1, I2 = _ring_integrals(zp, B[0])
        f = [None, None] + cosq                               # f_0 = 1, f_1 = cos q_1 (analytic), f_b (b >= 2)
        for a in range(d + 1):
            for b in range(a, d + 1):
                n1 = (a == 1) + (b == 1)
                I = (I0, I1, I2)[n1]
                val = I * W
                for c in (a, b):
                    if c >= 2:
                        val = val * f[c]
                G[a, b] = G[b, a] = float(np.sum(val))
        return G

    def _branches(self, K, E, side, n):
        G = self.green(K, E, n)
        R = np.linalg.cholesky(side * G)                       # G = side R R^T (definite outside the continuum)
        M = self.kernel_matrix(K)
        return np.linalg.eigvalsh(np.eye(len(M)) - 2 * side * R.T @ M @ R)

    def bound_states(self, K, n=2048, n_scan=240, span=None):
        """Bound (below) and antibound (above the continuum) two-magnon states at total momentum K (infinite lattice):
        zeros of the eigenvalues of 1 - 2 R^T M R (det[1 - 2 G M] = 0, G = +-R R^T).  Returns sorted energies
        (degenerate states repeated)."""
        lo, hi = self.continuum(K)
        if span is None:
            span = 4 * (self.z * self.J * (self.S + abs(self.Delta)) + 2 * abs(self.D) + self.J)
        out = []
        for side, edge in ((-1, lo), (1, hi)):
            t = np.geomspace(1e-9 * self.J, span, n_scan)
            E = edge + side * t
            lam = np.array([self._branches(K, e, side, n) for e in E])
            for i in range(lam.shape[1]):
                for j in np.nonzero(np.sign(lam[:-1, i]) != np.sign(lam[1:, i]))[0]:
                    f = lambda e: self._branches(K, e, side, n)[i]
                    out.append(brentq(f, min(E[j], E[j + 1]), max(E[j], E[j + 1]), xtol=1e-14, rtol=1e-13))
        return np.sort(np.array(out))


# ====================================================================================== 2. two-magnon Raman
class SquareAFMRaman:
    """B1g two-magnon Raman spectrum of the square-lattice Neel AFM, LSWT + ladder (module docstring, section 2)."""

    def __init__(self, S=0.5, J=1.0, vertex="cf"):
        self.S, self.J, self.kind = float(S), float(J), vertex
        if vertex not in ("cf", "lswt"):
            raise ValueError("vertex: 'cf' or 'lswt'")
        self._ladder = None

    @staticmethod
    def gamma(q):
        q = np.asarray(q, float)
        return 0.5 * (np.cos(q[..., 0]) + np.cos(q[..., 1]))

    def omega_bar(self, q):
        """Omegabar_q = Omega_q / 4JS = sqrt(1 - gamma^2) (pair energy at zero momentum, units of 8JS)."""
        return np.sqrt(np.clip(1 - self.gamma(q) ** 2, 0.0, None))

    def vertex(self, q):
        q = np.asarray(q, float)
        M = np.cos(q[..., 0]) - np.cos(q[..., 1])
        if self.kind == "lswt":
            with np.errstate(divide="ignore", invalid="ignore"):
                M = np.where(self.omega_bar(q) > 0, M / np.maximum(self.omega_bar(q), 1e-300), 0.0)
        return M

    def ladder(self, n=None, n_nu=None, chunk=8):
        """SeparableLadder with channels (vertex M, kernel channel gamma~), on the quarter zone [0, pi]^2 (all
        functions are even in q_x and q_y); (1/N) sum' = (1/2) <.>_BZ.  Built once (default n = 600 cells per
        side, n_nu = 1601 energies) and reused unless another n or n_nu is asked for."""
        if self._ladder is not None and n is None and n_nu is None:
            return self._ladder[1]
        n, n_nu = n or 600, n_nu or 1601
        if self._ladder is None or self._ladder[0] != (n, n_nu):
            t = np.linspace(0.0, 1.0, n_nu)
            nu = np.sin(0.5 * pi * t)                               # dense near the zone-boundary edge nu = 1
            chans = [self.vertex, lambda q: 0.5 * (np.cos(q[..., 0]) - np.cos(q[..., 1]))]
            P = Patch(np.zeros(2), np.array([pi, 0.0]), np.array([0.0, pi]), int(n))
            lad = SeparableLadder.from_patches(self.omega_bar, chans, [P], 0.5 / pi ** 2, nu, chunk)
            self._ladder = ((n, n_nu), lad)
        return self._ladder[1]

    def kernel(self):
        """Gamma in the channels (M, gamma~): H_int/8JS = -(1/SN) gamma~_k gamma~_l."""
        return np.array([[0.0, 0.0], [0.0, -1.0 / self.S]])

    def chi(self, omega, interacting=True, eta=1e-12, **kw):
        """Raman susceptibility chi(omega) (omega in units of J); I(wbar) of Chubukov-Frenkel for 'cf' without
        interaction, I/(1 + I/4S) with it."""
        wbar = np.asarray(omega, float) / (8 * self.J * self.S)
        Gam = self.kernel() if interacting else np.zeros((2, 2))
        return self.ladder(**kw).response(wbar, Gam, 0, eta)

    def intensity(self, omega, interacting=True, **kw):
        """-Im chi / pi (arbitrary units, per unit wbar)."""
        return -np.imag(self.chi(omega, interacting, **kw)) / pi

    def peak(self, interacting=True, window=(0.5, 4.2), n=1400, **kw):
        """Peak position (units of J) of the B1g spectrum: coarse scan, then a cubic least-squares fit to the top
        10 % of a fine scan around the maximum.  The mesh density has a ~1e-3 relative ripple (histogram of the
        triangle weights); a three-point parabola would follow it and move the maximum of the broad, asymmetric
        interacting peak by a few 1e-3 J."""
        w = np.linspace(window[0], window[1], n) * self.J * 2 * self.S
        x, _ = peak(w, self.intensity(w, interacting, **kw))
        h = 0.05 * self.J * 2 * self.S
        wf = np.linspace(x - h, x + h, 401)
        x, _ = peak_fit(wf, self.intensity(wf, interacting), frac=0.1)
        return x


# ====================================================================================== 3. excitons
def _coulomb_harmonic(l, z, n_far=96):
    """J_l(z) = int_0^pi cos(l alpha) / sqrt(z - cos alpha) dalpha (z > 1) = sqrt2 Q_{l-1/2}(z)."""
    l = abs(int(l))
    z = np.asarray(z, float)
    out = np.empty_like(z)
    near = z < 1.5
    if np.any(near):
        zn = z[near]
        p = (zn - 1) / (zn + 1)                                    # 1 - m, m = 2/(z + 1)
        J0 = 2 * ellipkm1(p) / np.sqrt(zn + 1)
        J1 = zn * J0 - 2 * np.sqrt(zn + 1) * ellipe(1 - p)
        if l == 0:
            out[near] = J0
        else:
            Jm, Jc = J0, J1
            for i in range(1, l):
                Jm, Jc = Jc, (4 * i * zn * Jc - (2 * i - 1) * Jm) / (2 * i + 1)
            out[near] = Jc
    far = ~near
    if np.any(far):
        a = 2 * pi * np.arange(n_far) / n_far
        zf = z[far][..., None]
        out[far] = 0.5 * (2 * pi / n_far) * np.sum(np.cos(l * a) / np.sqrt(zf - np.cos(a)), -1)
    return out


class IsotropicExcitons:
    """Bethe-Salpeter excitons of an isotropic two-band model (module docstring, section 3).
    kind='dirac': massive Dirac cone (gap Delta, velocity v, valley +-1); kind='parabolic': gap Eg, reduced mass mu.
    Interaction: Coulomb (r0 = 0) or Rytova-Keldysh with screening length r0, background dielectric constant eps."""

    def __init__(self, kind="dirac", Delta=1.0, v=1.0, valley=1, Eg=None, mu=None, eps=1.0, r0=0.0):
        self.kind = kind
        self.Delta, self.v, self.valley = float(Delta), float(v), int(valley)
        self.eps, self.r0 = float(eps), float(r0)
        if kind == "dirac":
            self.Eg = self.Delta
            self.mu = self.Delta / (4 * self.v ** 2)               # m_e = m_h = Delta / 2v^2
        elif kind == "parabolic":
            self.Eg = float(Eg if Eg is not None else Delta)
            self.mu = float(mu)
        else:
            raise ValueError("kind: 'dirac' or 'parabolic'")

    # ---------------------------------------------------------------- hydrogen units of the parabolic limit
    @property
    def rydberg(self):
        return self.mu / (2 * self.eps ** 2)

    @property
    def bohr(self):
        return self.eps / self.mu

    # ---------------------------------------------------------------- bands
    def pair_energy(self, k):
        k = np.asarray(k, float)
        if self.kind == "dirac":
            return 2 * np.sqrt(0.25 * self.Delta ** 2 + (self.v * k) ** 2)
        return self.Eg + k * k / (2 * self.mu)

    def cos_theta(self, k):
        if self.kind == "dirac":
            return self.Delta / self.pair_energy(k)
        return np.ones_like(np.asarray(k, float))

    def bloch(self, kx, ky):
        """h(k) (..., 2, 2) of the Dirac valley (parabolic: diag(Eg/2 + k^2/4mu, -Eg/2 - k^2/4mu))."""
        kx, ky = np.asarray(kx, float), np.asarray(ky, float)
        H = np.zeros(kx.shape + (2, 2), complex)
        if self.kind == "dirac":
            H[..., 0, 0], H[..., 1, 1] = 0.5 * self.Delta, -0.5 * self.Delta
            H[..., 0, 1] = self.v * (self.valley * kx - 1j * ky)
            H[..., 1, 0] = np.conj(H[..., 0, 1])
        else:
            e = 0.5 * self.pair_energy(np.hypot(kx, ky))
            H[..., 0, 0], H[..., 1, 1] = e, -e
        return H

    def interband_circular(self, kx, ky):
        """|<c|v_x + i v_y|v>|^2, |<c|v_x - i v_y|v>|^2 and eta = (P+ - P-)/(P+ + P-) from numerical eigenvectors
        (gauge free), velocity v_a = dh/dk_a."""
        H = self.bloch(kx, ky)
        _, U = np.linalg.eigh(H)
        vb, cb = U[..., :, 0], U[..., :, 1]
        sx = np.array([[0, 1], [1, 0]], complex)
        sy = np.array([[0, -1j], [1j, 0]])
        vx, vy = self.valley * self.v * sx, self.v * sy
        el = lambda O: np.einsum("...i,ij,...j->...", np.conj(cb), O, vb)
        Pp, Pm = np.abs(el(vx + 1j * vy)) ** 2, np.abs(el(vx - 1j * vy)) ** 2
        return Pp, Pm, (Pp - Pm) / (Pp + Pm)

    def band_berry_curvature(self, kx, ky):
        """Berry curvature of the conduction band, Omega_c(k) = -tau v^2 Delta / (4 d^3), d = sqrt(Delta^2/4 +
        v^2 k^2) (Omega = d_x A_y - d_y A_x, A = i<u|grad u>); the valence band has Omega_v = -Omega_c and a hole
        Omega_h(p) = -Omega_v(-p) = Omega_c(p) (Zhou et al. 2015: Omega_e = Omega_h).  Parabolic: zero."""
        k2 = np.asarray(kx, float) ** 2 + np.asarray(ky, float) ** 2
        if self.kind != "dirac":
            return np.zeros_like(k2)
        d = np.sqrt(0.25 * self.Delta ** 2 + self.v ** 2 * k2)
        return -self.valley * self.v ** 2 * self.Delta / (4 * d ** 3)

    def smooth_bloch(self, kx, ky):
        """Conduction and valence eigenvectors (..., 2) of the Dirac valley in the gauge smooth at k = 0:
        u_c = (cos theta/2, sin theta/2 e^{i tau phi}), u_v = (-sin theta/2 e^{-i tau phi}, cos theta/2)."""
        kx, ky = np.asarray(kx, float), np.asarray(ky, float)
        k = np.hypot(kx, ky)
        ct = self.cos_theta(k)
        c, sn = np.sqrt(0.5 * (1 + ct)), np.sqrt(np.clip(0.5 * (1 - ct), 0, None))
        ph = np.exp(1j * self.valley * np.arctan2(ky, kx))
        uc = np.stack([c + 0j, sn * ph], -1)
        uv = np.stack([-sn * np.conj(ph), c + 0j], -1)
        return uc, uv

    def pair_bands(self, kx, ky):
        """Conduction and valence energies e_c(k), e_v(k) (particle-hole symmetric, e_c - e_v = pair_energy)."""
        e = 0.5 * self.pair_energy(np.hypot(kx, ky))
        return e, -e

    # ---------------------------------------------------------------- radial kernel
    def _form(self, k1, k2):
        """C_0, C_1, C_2 of the form factor (c c' + s s' e^{i alpha})^2 = sum_n C_n e^{i n alpha}."""
        c1, c2 = self.cos_theta(k1), self.cos_theta(k2)
        a1, b1 = np.sqrt(0.5 * (1 + c1)), np.sqrt(np.clip(0.5 * (1 - c1), 0, None))
        a2, b2 = np.sqrt(0.5 * (1 + c2)), np.sqrt(np.clip(0.5 * (1 - c2), 0, None))
        return (a1 * a2) ** 2, 2 * a1 * a2 * b1 * b2, (b1 * b2) ** 2

    def _harmonic(self, l, k1, k2, n_alpha=96):
        """W_l(k, k') = (1/2pi) int dalpha W(|k - k'|) cos(l alpha), off the diagonal (Coulomb part closed form,
        Keldysh remainder -(2 pi r0/eps)/(1 + r0 q) by Gauss-Legendre in alpha = pi t^2)."""
        z = (k1 * k1 + k2 * k2) / (2 * k1 * k2)
        W = sqrt(2) * _coulomb_harmonic(l, z) / (self.eps * np.sqrt(k1 * k2))
        if self.r0 > 0:
            W = W + self._keldysh_remainder(l, k1, k2, n_alpha)
        return W

    def _keldysh_remainder(self, l, k1, k2, n_alpha=96):
        t, wt = roots_legendre(n_alpha)
        t, wt = 0.5 * (t + 1), 0.5 * wt
        al = pi * t * t
        wa = 2 * pi * t * wt
        k1, k2 = np.asarray(k1, float)[..., None], np.asarray(k2, float)[..., None]
        q = np.sqrt(np.clip(k1 * k1 + k2 * k2 - 2 * k1 * k2 * np.cos(al), 0, None))
        return -(2 * self.r0 / self.eps) * np.sum(wa * np.cos(l * al) / (1 + self.r0 * q), -1)

    def radial_grid(self, N, kscale=None):
        """Gauss-Legendre nodes k = kscale tan(pi t/2), t in (0, 1), and weights."""
        kscale = kscale or 1.0 / self.bohr
        t, w = roots_legendre(N)
        t, w = 0.5 * (t + 1), 0.5 * w
        k = kscale * np.tan(0.5 * pi * t)
        return k, w * kscale * 0.5 * pi / np.cos(0.5 * pi * t) ** 2

    def hamiltonian(self, m, N=240, kscale=None):
        """Symmetrized radial BSE matrix for angular momentum m (in valley +1 units; valley -1 uses -m), on the
        radial grid.  Returns (H, k, w): eigenvectors b give a(k) = b / sqrt(w k / 2pi)."""
        m_eff = self.valley * int(m)
        k, w = self.radial_grid(N, kscale)
        kap = kscale or 1.0 / self.bohr
        K1, K2 = k[:, None], k[None, :]
        off = ~np.eye(N, dtype=bool)
        C = self._form(K1, K2)
        Kmat = np.zeros((N, N))
        W0C = np.zeros((N, N))
        z = (K1 ** 2 + K2 ** 2) / (2 * K1 * K2)
        zz = np.where(off, z, 2.0)
        W0C[off] = (sqrt(2) * _coulomb_harmonic(0, zz) / (self.eps * np.sqrt(K1 * K2)))[off]
        for n_ in range(3):
            if self.kind == "parabolic" and n_ > 0:
                continue
            Wl = np.zeros((N, N))
            Wl[off] = self._harmonic(m_eff + n_, np.broadcast_to(K1, (N, N))[off], np.broadcast_to(K2, (N, N))[off])
            Kmat += C[n_] * Wl
        # diagonal: limit of K - W_0^C at k' = k
        L = np.zeros(N)
        Cd = self._form(k, k)
        for n_ in range(3):
            if self.kind == "parabolic" and n_ > 0:
                continue
            l = abs(m_eff + n_)
            Hl = sum(1.0 / (2 * j - 1) for j in range(1, l + 1))
            Ld = -4 * Hl / (self.eps * k)
            if self.r0 > 0:
                Ld = Ld + self._keldysh_remainder(m_eff + n_, k, k)
            L += Cd[n_] * Ld
        G = ((kap ** 2 + k[:, None] ** 2) / (kap ** 2 + k[None, :] ** 2)) ** 1.5
        I = 2 * pi * (kap ** 2 + k ** 2) / (self.eps * kap)
        wk = w * k
        diag_int = wk * L + I - np.sum(np.where(off, wk[None, :] * W0C * G, 0.0), 1)
        s = np.sqrt(wk / (2 * pi))
        H = -(s[:, None] * Kmat * s[None, :])
        H[np.diag_indices(N)] = self.pair_energy(k) - diag_int / (2 * pi)
        return H, k, w

    def solve(self, m=0, N=240, kscale=None, n_states=None):
        """Exciton energies and radial amplitudes a(k) (normalized int k dk/2pi a^2 = 1) of angular momentum m.
        Returns (E, a (N, n), k, w)."""
        H, k, w = self.hamiltonian(m, N, kscale)
        E, b = np.linalg.eigh(H)
        a = b / np.sqrt(w * k / (2 * pi))[:, None]
        a = a * np.sign(np.sum((w * k)[:, None] * a, 0) + 1e-300)
        if n_states:
            E, a = E[:n_states], a[:, :n_states]
        return E, a, k, w

    def optical_amplitude(self, m, a, k, w, pol):
        """<lambda| e.v |0> for circular light pol = +1 / -1 (sigma+-), in units of v (parabolic: the envelope
        psi(r = 0)).  Selection rules: sigma^tau couples to m = 0, sigma^-tau to m = -2 tau (valley tau)."""
        tau = self.valley
        wk = (w * k / (2 * pi))[:, None]
        if self.kind == "parabolic":
            return np.sum(wk * a, 0) if m == 0 else np.zeros(a.shape[1])
        ct = self.cos_theta(k)[:, None]
        if pol == tau and m == 0:
            return np.sum(wk * a * (1 + ct), 0)
        if pol == -tau and m == -2 * tau:
            return np.sum(wk * a * (1 - ct), 0)
        return np.zeros(a.shape[1])

    def absorption(self, omega, pol, N=240, gamma=None, ms=(0, -2, 2)):
        """Elliott absorption sum_lambda |P_lambda|^2 L(omega - E_lambda) (Lorentzian of width gamma; the
        discretized continuum included)."""
        gamma = gamma or 0.05 * self.rydberg
        omega = np.asarray(omega, float)
        out = np.zeros_like(omega)
        for m in ms:
            E, a, k, w = self.solve(m, N)
            P = self.optical_amplitude(m, a, k, w, pol)
            out += np.sum(np.abs(P) ** 2 * (gamma / pi) / ((omega[:, None] - E) ** 2 + gamma ** 2), -1)
        return out


class FiniteMomentumExcitons:
    """Excitons of an IsotropicExcitons model at finite centre-of-mass momentum Q, their Berry curvature and the
    exciton (valley) Hall coefficient (module docstring, section 3, 'Exciton Berry curvature').
        exc      : IsotropicExcitons (kind 'dirac' or 'parabolic')
        N        : radial nodes (radial_grid of exc, scale kscale)
        n_phi    : angles (even); the pure interaction is kept for angular harmonics -n_phi/2 < m <= n_phi/2
        alpha    : electron mass fraction m_e/M (default 1/2: the particle-hole symmetric Dirac model)
    Units of exc (hbar = 1, e^2 = 1)."""

    def __init__(self, exc, N=60, n_phi=32, kscale=None, alpha=0.5):
        if n_phi % 2:
            raise ValueError("n_phi must be even")
        self.exc, self.N, self.n_phi, self.alpha = exc, int(N), int(n_phi), float(alpha)
        self.beta = 1.0 - self.alpha
        self.kscale = kscale or 1.0 / exc.bohr
        k, w = exc.radial_grid(self.N, self.kscale)
        self.phi = 2 * pi * np.arange(self.n_phi) / self.n_phi
        self.kr, self.wr = k, w
        K, P = np.meshgrid(k, self.phi, indexing="ij")
        self.kx, self.ky = (K * np.cos(P)).ravel(), (K * np.sin(P)).ravel()
        self.mu = np.repeat(w * k / (2 * pi * self.n_phi), self.n_phi)     # d^2k/(2pi)^2 per point
        self._V = None

    # ---------------------------------------------------------------- the pure interaction on the polar grid
    def interaction(self):
        """-W in the symmetrized polar basis (sqrt(mu) F): sum_m V_m (radial, closed-form harmonics with the
        regularized diagonal of IsotropicExcitons.hamiltonian, no form factor) x e^{i m (phi - phi')}/n_phi."""
        if self._V is None:
            helper = IsotropicExcitons("parabolic", Eg=0.0, mu=1.0, eps=self.exc.eps, r0=self.exc.r0)
            n, nr = self.n_phi, self.N
            ms = np.arange(-n // 2 + 1, n // 2 + 1)
            dphi = self.phi[:, None] - self.phi[None, :]
            V = np.zeros((nr, n, nr, n), complex)
            for m in ms:
                H, k, _ = helper.hamiltonian(int(m), nr, self.kscale)
                Vm = H - np.diag(helper.pair_energy(k))
                V += np.einsum("ab,jl->ajbl", Vm, np.exp(1j * m * dphi) / n)
            self._V = V.reshape(nr * n, nr * n)
        return self._V

    # ---------------------------------------------------------------- BSE at Q
    def bloch(self, Q, gauge_phases=None):
        """u_c(k + alpha Q), u_v(k - beta Q) on the grid (smooth gauge), optionally times phases (P, 2) (a gauge
        transformation, for tests)."""
        Q = np.asarray(Q, float)
        if self.exc.kind == "dirac":
            uc, _ = self.exc.smooth_bloch(self.kx + self.alpha * Q[0], self.ky + self.alpha * Q[1])
            _, uv = self.exc.smooth_bloch(self.kx - self.beta * Q[0], self.ky - self.beta * Q[1])
        else:
            uc = np.tile([1.0 + 0j, 0.0], (len(self.kx), 1))
            uv = np.tile([0.0 + 0j, 1.0], (len(self.kx), 1))
        if gauge_phases is not None:
            uc = uc * gauge_phases[:, 0, None]
            uv = uv * gauge_phases[:, 1, None]
        return uc, uv

    def hamiltonian(self, Q):
        """Hermitian BSE matrix at Q in the symmetrized basis b = sqrt(mu) F (smooth gauge), and the Bloch vectors
        used."""
        Q = np.asarray(Q, float)
        uc, uv = self.bloch(Q)
        ec, _ = self.exc.pair_bands(self.kx + self.alpha * Q[0], self.ky + self.alpha * Q[1])
        _, ev = self.exc.pair_bands(self.kx - self.beta * Q[0], self.ky - self.beta * Q[1])
        M = (np.conj(uc) @ uc.T) * (np.conj(uv) @ uv.T).T                    # <c,p|c,p'> <v,h'|v,h>
        dx = self.kx[:, None] - self.kx[None, :]
        dy = self.ky[:, None] - self.ky[None, :]
        q = np.hypot(dx, dy)
        np.fill_diagonal(q, 1.0)
        Wq = 2 * pi / (self.exc.eps * q * (1 + self.exc.r0 * q))
        R = -np.sqrt(self.mu)[:, None] * Wq * (M - 1.0) * np.sqrt(self.mu)[None, :]
        np.fill_diagonal(R, 0.0)
        H = np.diag(ec - ev).astype(complex) + self.interaction() + R
        return 0.5 * (H + H.conj().T), uc, uv

    def solve(self, Q, n_states=1, gauge_phases=None):
        """Lowest n_states excitons at Q: (E (n,), b (P, n) symmetrized envelopes, uc, uv).  gauge_phases (P, 2):
        multiply the Bloch vectors by these phases and the envelope covariantly (|X_Q> unchanged)."""
        from scipy.linalg import eigh
        H, uc, uv = self.hamiltonian(Q)
        E, b = eigh(H, subset_by_index=[0, n_states - 1])
        if gauge_phases is not None:
            # c^dag_c c_v -> (phase_c conj(phase_v)) c^dag_c c_v: F -> F conj(phase_c) phase_v keeps |X_Q>
            b = b * (np.conj(gauge_phases[:, 0]) * gauge_phases[:, 1])[:, None]
            uc, uv = uc * gauge_phases[:, 0, None], uv * gauge_phases[:, 1, None]
        return E, b, uc, uv

    @staticmethod
    def overlap(sa, sb, state=0):
        """<X_a|X_b> = sum_k F_a^* F_b <c_a|c_b> <v_b|v_a> for solve() results sa, sb."""
        _, ba, uca, uva = sa
        _, bb, ucb, uvb = sb
        mc = np.sum(np.conj(uca) * ucb, -1)
        mv = np.sum(np.conj(uvb) * uva, -1)
        return np.sum(np.conj(ba[:, state]) * bb[:, state] * mc * mv)

    def berry_curvature(self, Q, delta=None, state=0, rng=None, workers=None):
        """Omega(Q) of exciton `state` from the Wilson loop of a square plaquette of side delta (default
        0.02 kscale) centred at Q; rng: a numpy Generator to give every corner independent random gauges (test).
        The four corner problems run on parallel.pmap (workers; None: from the environment).
        Returns (Omega, mean energy of the four corners)."""
        Q = np.asarray(Q, float)
        d = delta or 0.02 * self.kscale
        corners = [Q + 0.5 * d * np.array(s) for s in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        phases = [None if rng is None else np.exp(2j * pi * rng.random((len(self.kx), 2))) for _ in corners]
        self.interaction()                                                  # built once, before the workers start
        sols = parallel.pmap(lambda cp: self.solve(cp[0], state + 1, cp[1]), list(zip(corners, phases)),
                             workers=workers)
        return self._plaquette(sols, d, state)

    def _plaquette(self, sols, d, state):
        loop = 1.0 + 0j
        for a in range(4):
            loop *= self.overlap(sols[a], sols[(a + 1) % 4], state)
        return -np.angle(loop) / d ** 2, float(np.mean([s_[0][state] for s_ in sols]))

    def berry_curvatures(self, Qs, delta=None, state=0, workers=None):
        """berry_curvature at every momentum of Qs (n, 2), the 4 n corner problems on one parallel.pmap (workers;
        None: from the environment).  Returns (Omega (n,), mean corner energies (n,)), equal to the one-by-one
        values."""
        Qs = np.atleast_2d(np.asarray(Qs, float))
        d = delta or 0.02 * self.kscale
        sq = [np.array(s) for s in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        corners = [Q + 0.5 * d * s_ for Q in Qs for s_ in sq]
        self.interaction()
        sols = parallel.pmap(lambda c: self.solve(c, state + 1), corners, workers=workers)
        res = [self._plaquette(sols[4 * i:4 * i + 4], d, state) for i in range(len(Qs))]
        return np.array([r[0] for r in res]), np.array([r[1] for r in res])

    def band_term(self, Q, state=0, sol=None):
        """YN Eq. (1), band term: sum_k |F_Q(k)|^2 [alpha^2 Omega_c(k + alpha Q) + beta^2 Omega_h(-k + beta Q)]
        with Omega_h(-k + beta Q) = -Omega_v(k - beta Q) = Omega_c(k - beta Q) (two-band model, Omega_v = -Omega_c).
        sol: a solve(Q) result to reuse."""
        Q = np.asarray(Q, float)
        _, b, _, _ = sol if sol is not None else self.solve(Q, state + 1)
        Oc = self.exc.band_berry_curvature(self.kx + self.alpha * Q[0], self.ky + self.alpha * Q[1])
        Oh = self.exc.band_berry_curvature(self.kx - self.beta * Q[0], self.ky - self.beta * Q[1])
        w = np.abs(b[:, state]) ** 2
        return float(np.sum(w * (self.alpha ** 2 * Oc + self.beta ** 2 * Oh)) / np.sum(w))


def exciton_hall_coefficient(Q, omega, energy, T, mu=None, density_zeta=None):
    """sigma = int d^2Q/(2pi)^2 f(E_Q - mu) Omega(Q) for an isotropic exciton band sampled on the radial nodes Q
    (trapezoidal rule in Q, 2 pi Q dQ), f the Bose function, hbar = 1 (J_y = F_x sigma for a force F_x on the
    centre of mass).  mu: exciton chemical potential (below min E), or density_zeta = zeta = e^{(mu - E_min)/T}."""
    Q, omega, energy = (np.asarray(x, float) for x in (Q, omega, energy))
    if mu is None:
        mu = float(np.min(energy)) + T * np.log(density_zeta)
    f = 1.0 / np.expm1((energy - mu) / T)
    y = Q * f * omega
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(Q))) / (2 * pi)


def yao_niu_hall(flux, zeta):
    """YN closed form for an exciton gas whose occupation is constant over the curvature: sigma = (1/h)(Phi/2pi)
    zeta/(1 - zeta) = Phi zeta / (4 pi^2 (1 - zeta)) for hbar = 1."""
    return flux * zeta / (4 * pi ** 2 * (1 - zeta))


# ====================================================================================== 4. RPA
def fermi(E, T):
    E = np.asarray(E, float)
    if T <= 0:
        return (E < 0).astype(float) + 0.5 * (E == 0)
    return 0.5 * (1 - np.tanh(0.5 * E / T))


def minus_fermi_derivative(E, T):
    return 0.25 / T / np.cosh(0.5 * np.asarray(E, float) / T) ** 2


def square_lattice_dos(E, t=1.0):
    """DOS per spin and site of e_k = -2t (cos k_x + cos k_y): K(1 - E^2/16t^2) / (2 pi^2 t) (parameter m)."""
    E = np.asarray(E, float)
    p = np.clip(E * E / (16 * t * t), 1e-300, 1.0)                    # 1 - m, accurate near the van Hove point
    return np.where(np.abs(E) < 4 * t, ellipkm1(p) / (2 * pi ** 2 * t), 0.0)


def chemical_potential(eps_k, filling, T, spin=2):
    """mu with spin * mean f(e_k - mu) = filling (electrons per site)."""
    eps_k = np.asarray(eps_k, float).ravel()
    g = lambda mu: spin * np.mean(fermi(eps_k - mu, T)) - filling
    return brentq(g, eps_k.min() - 20 * T - 1, eps_k.max() + 20 * T + 1, xtol=1e-14, rtol=1e-14)


def lindhard_static(eps_k, eps_kq, mu, T):
    """Static per-spin susceptibility chi0_s = (1/N) sum_k [f(e_k) - f(e_k+q)] / (e_k+q - e_k) >= 0 (the derivative
    -f' where e_k+q = e_k)."""
    a, b = np.asarray(eps_k, float) - mu, np.asarray(eps_kq, float) - mu
    d = b - a
    deg = np.abs(d) < 1e-9 * max(T, 1e-300)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(deg, minus_fermi_derivative(0.5 * (a + b), T), (fermi(a, T) - fermi(b, T)) / np.where(deg, 1, d))
    return float(np.mean(val))


def lindhard(eps, k, w, q, omega, mu, T, eta=0.0, spin=2):
    """chi0(q, omega) = spin sum_k w_k [f(e_k) - f(e_k+q)] / (omega + e_k - e_k+q + i eta) for a dispersion eps(k)
    on the points k (P, d) with weights w (sum w = 1/area per cell or 1/N)."""
    k = np.asarray(k, float)
    e1, e2 = eps(k) - mu, eps(k + np.asarray(q, float)) - mu
    df = fermi(e1, T) - fermi(e2, T)
    om = np.atleast_1d(np.asarray(omega, float))[:, None]
    return spin * np.sum(w * df / (om + e1 - e2 + 1j * eta), -1)


def disk_quadrature(kF, nr=160, nphi=192):
    """Points and weights of int d^2k/(2pi)^2 over the disk |k| < kF (Gauss-Legendre in |k|, uniform in angle)."""
    t, wt = roots_legendre(nr)
    r = 0.5 * kF * (t + 1)
    wr = 0.5 * kF * wt
    phi = 2 * pi * np.arange(nphi) / nphi
    R, P = np.meshgrid(r, phi, indexing="ij")
    k = np.stack([R * np.cos(P), R * np.sin(P)], -1).reshape(-1, 2)
    w = (np.outer(wr * r, np.full(nphi, 2 * pi / nphi)) / (2 * pi) ** 2).ravel()
    return k, w


class ElectronGas2D:
    """2D electron gas e_k = k^2/2m, Fermi wave vector kF, Coulomb v_q = 2 pi/(eps q), spin degeneracy 2 (T = 0)."""

    def __init__(self, m=1.0, kF=1.0, eps=1.0, spin=2, nr=160, nphi=192):
        self.m, self.kF, self.eps, self.spin = float(m), float(kF), float(eps), int(spin)
        self.k, self.w = disk_quadrature(self.kF, nr, nphi)

    @property
    def density(self):
        return self.spin * self.kF ** 2 / (4 * pi)

    def energy(self, k):
        k = np.asarray(k, float)
        return np.sum(k * k, -1) / (2 * self.m)

    def coulomb(self, q):
        return 2 * pi / (self.eps * q)

    def chi0(self, q, omega, eta=0.0):
        """chi0(q, omega) at T = 0 from the occupied disk:  spin sum_occ [1/(w + e_k - e_k+q) - 1/(w + e_k-q - e_k)]."""
        qv = np.array([q, 0.0])
        e0 = self.energy(self.k)
        ep, em = self.energy(self.k + qv), self.energy(self.k - qv)
        om = np.atleast_1d(np.asarray(omega, float))[:, None] + 1j * eta
        return self.spin * np.sum(self.w * (1 / (om + e0 - ep) - 1 / (om + em - e0)), -1)

    def continuum_edge(self, q):
        return q * self.kF / self.m + q * q / (2 * self.m)

    def plasmon(self, q):
        """RPA plasmon: 1 = v_q Re chi0(q, omega) above the particle-hole continuum."""
        f = lambda w: 1 - self.coulomb(q) * float(np.real(self.chi0(q, w)[0]))
        lo = self.continuum_edge(q)
        ws = lo * (1 + np.geomspace(1e-3, 1e3, 200))
        vals = np.array([f(x) for x in ws])
        j = np.nonzero((vals[:-1] < 0) & (vals[1:] > 0))[0]
        if len(j) == 0:
            raise ValueError("no plasmon above the continuum at this q")
        j = j[-1]
        return brentq(f, ws[j], ws[j + 1], xtol=1e-14, rtol=1e-13)

    def plasmon_long_wavelength(self, q):
        """w_p = sqrt(2 pi n q / (eps m)) (Stern 1967)."""
        return np.sqrt(2 * pi * self.density * np.asarray(q, float) / (self.eps * self.m))


__all__ = ["hilbert_linear", "hilbert_histogram", "triangle_density", "triangle_cumulative", "SeparableLadder", "peak",
           "peak_fit", "FerromagnetTwoMagnon", "SquareAFMRaman", "IsotropicExcitons",
           "fermi", "minus_fermi_derivative", "square_lattice_dos", "chemical_potential", "lindhard_static", "lindhard",
           "disk_quadrature", "ElectronGas2D"]
