"""
Extrinsic (disorder-induced) contributions to the second-order response to a temperature gradient, from the quantum
kinetic equation with the disorder collision integral in the Born approximation: the side-jump, anomalous-distribution
and skew-scattering terms that are of zeroth order in the relaxation time (tau^0) and compete with the intrinsic
(quantum-metric) tau^0 coefficient of engines.responses.second_order.

KINETIC EQUATION
----------------
Density matrix N (orbital basis, the convention of engines.kinetic: dN/dt = -i [K, N], K = eta H, expectation values
nambu Tr[(eta A) N]), Wigner representation N(r, k), uniform statistical drive (temperature T(r) = T0 + r.grad T):
    dN/dt = -i [K, N] - (1/2) {V_a, d_a N} + (i/8) [W_ab, d_a d_b N] + J[N].
The first three terms are those of QKTGrid.realgrad_series; the relaxation-time term -(N - N_loc)/tau is replaced by
the disorder collision integral of the Born approximation (D. Culcer, A. Sekine and A. H. MacDonald, PRB 96,
035106 (2017); R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eqs. (1), (2)):
    J[N] = -i < [W, g] >,     g = -i int_0^inf dt e^{-i K t} [W, N] e^{i K t},       W = eta U_imp,
disorder average < > over impurities at random positions (concentration n, <V^2> = V0^2, profile U of
impurity.ImpurityChannel), the time integral keeping the energy-conserving part pi delta(L_n - L_m) (the principal
part is dropped as in Culcer et al.; Gaussian delta of width sigma on a grid; principal=True keeps it).  This is the
stationary form (form='stationary', the default; BORN FORMS below).  For massive Dirac fermions it gives the
side jump, the anomalous distribution and the whole Gaussian skew scattering omega^(4a) of Sinitsyn et al.
(tests/test_born_forms.py, tutorials 67 and 72).
Adaptations, stated explicitly:
  * bosons: the equation of motion of N is linear with the generator K = eta H (para-unitary, not Hermitian), so the
    Born-Markov reduction is the same as for fermions with the spectral projectors P_n = T e_n e_n^T T^-1 of K
    (particle and hole columns, signed energies L_n): e^{-iKt} = sum_n P_n e^{-i L_n t}.  The impurity enters the
    dynamics as eta U.  On the populations the result is the golden rule 2 pi n V0^2 |t_n^dag U t_m|^2 delta of
    impurity.ImpurityChannel (para-unitary columns).  The particle-hole channels (an impurity creating or
    absorbing a pair of magnons, delta(w + w'), w, w' >= gap > 0) are energetically closed for elastic scattering
    and are removed explicitly: the tail of the broadened delta would open them, break number conservation at the
    level e^-(gap/sigma)^2/2 and, through the nearly singular kinetic operator, give a step-dependent, C3-breaking
    tau^0 current.
  * thermal drive: there is no external potential in H (statistical drive), so the field-corrected collision
    integral J_E of the electric case (Atencia et al., Eq. (3)) has no counterpart; instead the density matrix is
    inhomogeneous and J acts on it in the Wigner representation.  For one Fourier component N(r, k) = e^{iq.r} X(k),
    J[N] = e^{iq.r} J_q[X] with the momenta k +- q/2 in the Bloch matrices, the projectors and the energies of the
    delta functions (position-including gauge, the basis of the Wigner function), so that
        J[N](r = 0) = J_0[N] + g_a J1^a[d_T N] + (1/2) g_a g_b J2^ab[d_T^2 N] + ...,
        J1^a = -i d_{q_a} J_q |_0,      J2^ab = - d_{q_a} d_{q_b} J_q |_0       (finite differences in q).
    J1 carries the coordinate shift of the scattering (side jump, the anomalous distribution of the energy current:
    the in-scattering from the displaced local equilibrium), J2 its square (delta r^2 term).
Expansion in the gradient g = grad T (rho_loc = N0(T(r)), every elastic operator T independent):
    (i[K,.] - J_0) rho1   = drift(d_T N0) + J1_g[d_T N0]
    (i[K,.] - J_0) rho2   = drift(d_T rho1) + M2(d_T^2 N0) + J1_g[d_T rho1] + (1/2) J2_gg[d_T^2 N0]
with drift(X) = -(1/2){V.g, X} and M2 the Moyal term of QKTGrid._moyal2.  Currents j_c = nambu sum_k Tr[(1/2){O, V_c}
rho2] (O = K heat, O = eta S^z spin), the current operators of the clean crystal: site impurities (a local magnon
potential) do not change the particle current; the impurity energy in the heat current and the real part of the
self energy (band renormalization) are left out (as in Sinitsyn et al. 2007 and Culcer et al. 2017).

ORDERS IN THE DISORDER
----------------------
J = lambda j with lambda = n V0^2 (Gaussian disorder): rho1 ~ 1/lambda, rho2 ~ 1/lambda^2, so the current is
    j2(lambda) = a_-2 / lambda^2 + a_-1 / lambda + a_0 + O(lambda)                (tau^2, tau^1, tau^0).
The coefficients are extracted exactly (no fit) from the Cauchy integral on a circle of complex disorder strengths
z lambda (|z| = r below the first singularity, M points; aliasing ~ (r / r_c)^M): a_m = (1/M) sum_j j2(z_j) z_j^-m.
a_0 is independent of n and V0 (only the impurity profile enters): it is the whole tau^0 coefficient, intrinsic and
extrinsic, of the Born theory.  The conservation of the particle number on every connected set of scattering states
(alpha and beta magnons separately: S^z) makes i[K,.] - J_0 singular; its null vectors (populations constant on the
set) are removed with a bordered system (no change of the particle number), as Lifetimes.solve does.

MECHANISMS (variants of the collision integral, `variant`)
  'rta'        J = -Gamma o rho, Gamma_nm = (1/tau_n + 1/tau_m)/2, tau_n(k) the Born quasiparticle time: the
               relaxation-time theory of engines.responses (its tau^0 coefficient is the intrinsic one of the paper).
  'boltzmann'  Born scattering of the populations (in- and out-scattering, the full linearized Boltzmann operator),
               coherences relaxing at Gamma_nm: no extrinsic insertion.
  'shift'      'boltzmann' + J1, J2 (coordinate shift: anomalous distribution and the displaced in-scattering at
               second order, delta r^2).
  'coherent'   the complete Born J_0 (population <-> coherence blocks: disorder-induced interband coherence, i.e. the
               side-jump velocity and the Gaussian (intrinsic) skew scattering, and the Born damping of coherences),
               without J1, J2.
  'full'       'coherent' + J1, J2: the complete theory.
The extrinsic tau^0 heat current is a_0('full') - a_0('rta'); the differences between consecutive variants give its
parts (the variants do not commute: these parts depend on the order; 'full' alone is the theory).  j1_scale and
j2_scale multiply J1 and J2 (j1 = -1, j2 = 1 reverses every coordinate shift: the part of a_0 odd in it is linear in
the coordinate shift, allowed in the heat current when it multiplies a band-geometric (PT-odd) factor).

At linear order the tau^0 part of rho1 splits exactly (linear_parts):
    rho1_D^(0) = -j_DD^-1 [b1_D + j_DO G b0_O] + j_DD^-1 j_DO G j_OD j_DD^-1 b0_D,    rho1_O^(0) = G b0_O + G j_OD rho1_D^(-1)
(G = (i Delta L)^-1 on the coherences, b0 = drift source, b1 = J1 source): 'intrinsic' G b0_O, 'side_jump'
(G j_OD rho_D^(-1), the disorder-induced coherence = side-jump velocity), 'adist' (-j_DD^-1 b1_D), 'skew'
(j_DD^-1 j_DO G j_OD j_DD^-1 b0_D) and 'coherence' (-j_DD^-1 j_DO G b0_O, the intrinsic coherence fed back into the
populations), checked against the semiclassical side jump, anomalous distribution and skew scattering of
impurity.ImpurityTransport (N. A. Sinitsyn et al., PRB 75, 045315 (2007)) and the massive-Dirac closed forms.

TRANSPORT CURRENTS (as engines.responses.second_order(transport=True)): the Moyal current of the local equilibrium
(disorder free) is added to a_0, and the curl of the magnetization carried by the band-diagonal first-order
distribution is removed: its 1/lambda part (Drude) at tau^1 as tau1_magnetization_tensor, its lambda^0 part (the
anomalous distribution, skew and coherence feed-back populations) at tau^0, with the same formula
(magnetization_curl).

NON-GAUSSIAN DISORDER (third=True)
---------------------------------
Impurities of one fixed strength have <V^3> = V1^3 != 0 (impurity.ImpurityChannel.nV3 = n V1^3).  The leading
non-Gaussian term is the skew scattering of the populations by the antisymmetric third-order rate of the T matrix
(N. A. Sinitsyn et al., PRB 75, 045315 (2007), Eq. (9); Z. Z. Du et al., Nat. Commun. 10, 3047 (2019), Eq. (5)),
    d rho_l/dt |_3 = sum_l' m_l' omega^(3a)_{ll'} (rho_l' + rho_l),
added to the population block of J_0 with the same disorder scaling z (n V1^3 is linear in n): BornCollisions.
skew_rates3, superoperator3; ExtrinsicNonlinear(third=True), set_third_scale(s) (s = +-1: the part odd in V1^3).
Adaptations, stated explicitly: (i) matrix elements G = T^-1 (eta U) T of the generator (bosons; equal to the
para-unitary t_l^dag U t_l' on particle columns); (ii) momentum local: the V^3 correction to the coordinate shift
and to the interband coherences is not included (as in the semiclassical theory); a time-convolutionless third-order
term with only the energy-conserving parts of both time integrals gives Sinitsyn's rate only up to an O(1) factor
(the products of principal parts also carry the antisymmetric loop), so the literature rate is used instead.
Counting powers of the concentration: one omega^(3a) insertion (~ n) with two Born inverses (~ 1/n each) and one
coordinate-shift insertion (J1 ~ n) gives a tau^1 (1/n_i) second-order current; in a PT-symmetric magnet it is
PT-even (skew and shift both reverse between alpha and beta), so it survives in the heat current.
A single-site (rank-1) profile has a factorized T matrix and no skew scattering (impurity.site_impurities);
cluster impurities (impurity.cluster_impurity) have.

BORN FORMS (form) AND THE FOURTH ORDER (fourth)
-----------------------------------------------
'stationary' (default): the propagator acts on the whole commutator, g = -i int e^{-iKt} [W, N] e^{iKt}, exact in the
Born approximation for a stationary density matrix (the dc response) and the form of the fluctuating part in
Atencia, Xiao and Culcer 2023, Eq. (2) (also the g0 of J_E below).  'redfield': the Born-Markov (Redfield)
approximation J[N] = - int_0^inf dt <[W, [e^{-iKt} W e^{iKt}, N]]>, which assumes that the coherences precess freely
during the collision (Culcer, Sekine and MacDonald 2017; the behaviour of versions <= 1.1).  The two forms agree on
the populations; on an interband coherence rho_nm they differ by which energy enters the delta function of the
out-scattering terms (the energy of the output state in the stationary form, the partner energy L_m in Redfield).
Consequences (tests/test_born_forms.py, tutorial 72):
  * the stationary J_DO G J_OD (population -> disorder-induced coherence -> population) is the complete Gaussian skew
    rate omega^(4a) of Sinitsyn et al. (PRB 75, 045315 (2007), Sec. IV.C): the ladder part (c) and the T^(1)* T^(3)
    terms (a, b), the on-shell Born self-energy next to a virtual interband state.  The Redfield form keeps (c) only
    (1/3 of omega^(4a) for massive Dirac fermions, 14 % of sigma_xy at Delta/E = 0.43);
  * fourth=True adds the (a + b) rates explicitly as a population term (BornCollisions.skew_rates4_ab,
    superoperator4; scaled as z^2 on the Cauchy circle); default: on for 'redfield', off for 'stationary' (which
    contains them).  Redfield + fourth and stationary give the same massive-Dirac sigma_xy (to 3e-5 here);
  * the Fermi-sea terms cancel in the stationary form: the populations that J_0 feeds from the intrinsic (Fermi-sea)
    coherence and the interband (virtual screening) part of J_E[N0] cancel state by state, so in a band insulator
    the tau^0 Hall conductivity is the clean (TKNN) value up to O(sigma^2) and there is no symmetric part (Keldysh:
    engines.keldysh, tutorial 72).  In the Redfield form they do not cancel (a spurious tau^0 current); there the
    interband J_E[N0] is left out (fermi_surface=True).  Defaults: fermi_surface = True for 'redfield' and
    = not sea (the Fermi-sea J_E[N0] kept with the interband drift) for 'stationary'.
In Keldysh language the Redfield form is a closure of the Kadanoff-Baym type (free precession of the coherence
during the collision), while the stationary form needs none at Born order for a dc state.  E. Trukhan and N. H. Protik,
arXiv:2512.04835 (2025) derive the interband terms of the matrix Boltzmann equation from the Keldysh equation with
band non-diagonal impurity and phonon self-energies and a symmetrized ansatz G^K = -(i/2){A, h}, and work out
carefully which approximations such equations need.  Their scope (linear, homogeneous, first Born) does not
include Hall, skew or Fermi-sea terms, so there is no number to compare; they also find occupations and coherences
interdependent and the rule Gamma_nm = (Gamma_n + Gamma_m)/2 not general, as the full collision operator here does.
The gradient corrections J1, J2 (thermal drive) use the same form at finite q (the Wigner pair k +- q/2, intermediate
states of the out-scattering terms at k').  For the thermal drive the stationary form moves the anomalous
distribution from J1 into the feedback of the intrinsic coherence ('coherence' in linear_parts), with the same sum.

CROSSED DIAGRAMS
----------------
Gaussian skew scattering beyond the ladder comes from pairs of close impurities (the X and Psi diagrams of I. A. Ado,
I. A. Dmitriev, P. M. Ostrovsky and M. Titov, EPL 111, 37004 (2015)); they are not in the Born collision integral.
Variant 'nofeed' ('full' with the coherence -> population block of J_0 removed: no Born skew, no intrinsic coherence
fed back) isolates the skew-type part of the tau^0 current, the part such terms would correct.

ELECTRIC DRIVE (fermions, unit metric): linear_parts(drive='electric'), run_electric
------------------------------------------------------------------------------------
A uniform force F = q E (potential Phi = -F.r) enters as the drift -F.D_k N (Bands.covariant_dk; Bands.deriv
differentiates a field on the k points: the grid derivative of a QKTGrid, PolarDerivative on a polar grid) and through
the field-corrected collision integral of R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eq. (3): the
first order in Phi of the Born term with the fluctuating density matrix propagated by K + Phi
(BornCollisions.field_correction).  On the equilibrium, J_E[N0] is made of the static response of the density to an
impurity (field_correction_equilibrium); its intraband part is the anomalous distribution of the side-jump theory
(equal to the side jump for massive Dirac fermions, Sinitsyn et al. 2007, Eq. (58): "J_E doubles the side jump",
R. B. Atencia, Q. Niu and D. Culcer, PRR 4, 013001 (2022)), its interband part is the virtual screening cloud of the
filled bands, a Fermi-sea term: in the stationary form it cancels the populations fed by the intrinsic coherence
(BORN FORMS); in the Redfield form it does not and is left out (fermi_surface=True).  Second order: (i[K,.] - z J) rho2 = -F.D_k rho1 + z J_E[rho1], Laurent coefficients as for the thermal
drive (run_electric); J_E2[N0] (second order in F) is not included.

Units: hbar = k_B = 1; second-order coefficients per cell, j_c = -sum kappa^(2)_{c;ab} d_aT d_bT (responses).
"""
import itertools
import os

import numpy as np
import scipy.linalg as sla

from .. import parallel
from . import responses as RS
from . import statistics as STAT
from .diagonalize import colpa_grid
from .impurity import ImpurityChannel, _channels

VARIANTS = ("rta", "boltzmann", "shift", "coherent", "full", "nofeed")
DIRS = {"x": np.array([1.0, 0.0]), "y": np.array([0.0, 1.0]), "s": np.array([1.0, 1.0])}


# ====================================================================== band data on a flat list of k points
class Bands:
    """Flat band data: k (P, 2), measure meas (P,) (sum_k meas = int d^2k/(2 pi)^2), K, V_a in the periodic orbital
    basis with covariant velocities (engines.kinetic), eigen-decomposition L, T, Ti (columns of K), metric eta (d,),
    positions (d, 2) (position-including gauge of the Wigner function), statistics, nambu, cell area (per-cell
    outputs) and a function eig(k) for shifted momenta.  Build with from_grid (lattice model, a QKTGrid) or
    continuum (a Hamiltonian function, e.g. a Dirac model)."""

    def __init__(self, k, meas, H, eta, positions, stats, nambu, K, V, L, T, Ti, Q=None, cell_area=1.0, grid=None,
                 deriv=None):
        self.deriv = deriv              # deriv(X, F) = F . d_k X of a field X (P, d, d) on the k points (electric drive)
        self.k = np.asarray(k, float)
        self.P = len(self.k)
        self.meas = np.broadcast_to(np.asarray(meas, float), (self.P,)).copy()
        self.Hf, self.eta, self.pos = H, np.asarray(eta, float), np.asarray(positions, float)
        self.stats, self.nambu = stats, float(nambu)
        self.K, self.V, self.L, self.T, self.Ti = K, V, L, T, Ti
        self.d = self.L.shape[1]
        self.Q, self.cell_area, self.grid = Q, float(cell_area), grid
        self.herm = bool(np.allclose(self.eta, 1.0))

    @classmethod
    def from_grid(cls, g):
        """From a kinetic.QKTGrid (same k points and band order as g, flattened)."""
        P, d = g.N1 * g.N2, g.d
        fl = lambda X: np.asarray(X).reshape((P,) + np.asarray(X).shape[2:])
        eta = np.asarray(g.eta, float)
        eta = np.diag(eta).copy() if eta.ndim == 2 else eta
        Q = None
        if not g.herm and g.model.spin is not None:
            Sz = np.asarray(g.model.spin, float)
            Q = eta[:, None] * (np.diag(Sz) if Sz.ndim == 1 else Sz)
        def deriv(X, F):
            Xg = np.asarray(X).reshape((g.N1, g.N2) + np.asarray(X).shape[1:])
            return sum(F[a] * g.dk(Xg, a) for a in (0, 1) if F[a] != 0).reshape(np.asarray(X).shape)
        return cls(fl(g.k), np.full(P, g.meas), g.model.H, eta, g.rhat, g.stats, g.nambu, fl(g.K),
                   [fl(g.V[0]), fl(g.V[1])], fl(g.L), fl(g.T), fl(g.Ti), Q=Q, cell_area=g.cell_area, grid=g,
                   deriv=deriv)

    @classmethod
    def continuum(cls, H, dH, k, meas, stats="fermi", eta=None, positions=None, nambu=1.0, deriv=None):
        """Continuum model on a list of k points with weights meas (e.g. a polar grid): H(k) (P, d, d), dH(k, a).
        stats: 'fermi', 'bose' or an object with occ_dT(L, T) -> (d_T w, d_T^2 w) (and occ(L, T) for the electric
        drive).  deriv(X, F) = F . d_k X on the k points (PolarGrid.deriv), needed at second order in the field."""
        k = np.atleast_2d(np.asarray(k, float))
        d = np.asarray(H(k[:1])).shape[-1]
        eta = np.ones(d) if eta is None else np.asarray(eta, float)
        pos = np.zeros((d, 2)) if positions is None else np.asarray(positions, float)
        if isinstance(stats, str):
            st = STAT.Fermi() if stats == "fermi" else STAT.Bose()
        else:
            st = stats                       # any object with occ_dT(L, T) (e.g. an energy window for shell kernels)
        b = cls(k, meas, H, eta, pos, st, nambu, None, None, np.zeros((len(k), d)), None, None, deriv=deriv)
        L, T, Ti = b.eig(k)
        Hk = np.asarray(H(k), complex)
        b.K = eta[None, :, None] * Hk
        b.V = [eta[None, :, None] * np.asarray(dH(k, a), complex) for a in (0, 1)]
        b.L, b.T, b.Ti = L, T, Ti
        return b

    def eig(self, k):
        """(L, T, Ti) of K(k) = eta H(k) at arbitrary momenta (periodic gauge): eigh for a unit metric, Colpa
        otherwise (particles first, decreasing signed energy, as QKTGrid)."""
        H = np.asarray(self.Hf(np.asarray(k, float)), complex)
        if self.herm:
            L, T = np.linalg.eigh(H)
            return L, T, np.conj(np.swapaxes(T, -1, -2))
        return colpa_grid(H, self.eta, self.Q)

    def phase(self, k):
        """Phi(k) = e^{i k.r_o} (P, d): periodic -> position-including gauge, X_pi = Phi^* X Phi^T."""
        return np.exp(1j * np.asarray(k, float) @ self.pos.T)

    # ---- basis changes (eigenbasis of K at the grid points)
    def to_qp(self, X):
        return self.Ti @ X @ self.T

    def from_qp(self, Xt):
        return self.T @ Xt @ self.Ti

    def drift(self, X, g):
        """-(1/2) sum_a g_a {V_a, X} (periodic orbital basis)."""
        return -0.5 * sum(g[a] * (self.V[a] @ X + X @ self.V[a]) for a in (0, 1) if g[a] != 0)

    def dT_N0(self, T):
        w1, w2 = self.stats.occ_dT(self.L, T)
        return self.T @ (w1[:, :, None] * self.Ti), self.T @ (w2[:, :, None] * self.Ti)

    # ---- electric drive: uniform force F on the carriers (F = q E), potential Phi = -F.r
    def N0_at(self, k, T):
        """Equilibrium density matrix sum_n f(L_n) P_n (periodic orbital basis) at arbitrary momenta k."""
        L, Tm, Ti = self.eig(k)
        return Tm @ (self.stats.occ(L, T)[..., :, None] * Ti)

    def covariant_dk(self, X, F, k_deriv=None):
        """F . D_k X of a k-diagonal operator in the periodic orbital basis (X (..., P, d, d)): the derivative of its
        position-including Wigner symbol, F . d_k X - i [F.r_o, X] (r_o the intracell positions, zero for a continuum
        model).  k_deriv: F . d_k X if known (else self.deriv(X, F)).  The drift of the kinetic equation is
        -i[Phi, X] = -F . D_k X (semiclassically dk/dt = F)."""
        F = np.asarray(F, float)
        dX = self.deriv(X, F) if k_deriv is None else k_deriv
        Fr = self.pos @ F
        if np.any(Fr):
            dX = dX - 1j * (Fr[:, None] * X - X * Fr[None, :])
        return dX

    def dN0(self, T, F, h=1e-4):
        """F . d_k N0 (periodic orbital basis) by central differences of the exact N0(k +- h F) (gauge free)."""
        F = np.asarray(F, float)
        hh = h / max(1.0, float(np.linalg.norm(F)))
        return (self.N0_at(self.k + hh * F, T) - self.N0_at(self.k - hh * F, T)) / (2 * hh)

    def charge(self, observable):
        if observable == "heat":
            return self.K
        if self.grid is not None:
            return np.broadcast_to(self.grid.charge(observable), self.K.shape)
        if observable in ("number", "charge"):
            return np.broadcast_to(np.diag(self.eta).astype(complex), self.K.shape)
        raise ValueError(f"observable {observable!r} not available for this model")

    def current_vertices(self, observable):
        """j_c in the eigenbasis, jt_c = Ti (1/2){O, V_c} T (2, P, d, d): current = nambu sum meas Tr[jt rho~]."""
        O = self.charge(observable)
        return np.stack([self.Ti @ (0.5 * (O @ self.V[c] + self.V[c] @ O)) @ self.T for c in (0, 1)])

    def current(self, jt, Xt):
        """Complex current functional nambu sum_k meas_k Tr[jt_c Xt] for every c (2,); Xt (..., P, d, d)."""
        return self.nambu * np.einsum("p,cpab,...pba->...c", self.meas, jt, Xt)


# ====================================================================== the Born collision integral
def _channel_sites(ch, pos):
    """Positions rho_c (n, 2) of the sites of an impurity channel (cell offset + intracell position) and the
    selection matrix S (n, d), S[c, o_c] = 1."""
    n = ch.U.shape[0]
    d = pos.shape[0]
    idx = np.arange(n) if ch.orbitals is None else ch.orbitals
    off = np.zeros((n, 2)) if ch.offsets is None else ch.offsets
    S = np.zeros((n, d))
    S[np.arange(n), idx] = 1.0
    return off + pos[idx], S


def _sandwich(A, W, B):
    """[A_i W_ij B_j] (I, J, d, d) for A (I, d, d), W (I, J, d, d), B (J, d, d): einsum 'iab,ijbc,jcd->ijad' as
    batched matrix products (contiguous in the pair index, much faster than the strided einsum loops)."""
    return np.matmul(np.matmul(A[:, None], W), B[None, :])


def _pair_loop(m, L, R):
    """sum_j m_j L_ij R_ji (I, d, d) for L (I, J, d, d) and R (J, I, d, d): einsum 'j,ijab,jibc->iac'."""
    Z = np.matmul(L, np.swapaxes(R, 0, 1))
    return np.einsum("j,ijac->iac", m, Z)


def _pair_loop_x(m, L, X, R):
    """sum_j m_j L_ij X_j R_ji (..., I, d, d) for X (..., J, d, d): einsum 'j,ijab,...jbc,jicd->...iad'."""
    Z = np.matmul(np.matmul(L, X[..., None, :, :, :]), np.swapaxes(R, 0, 1))
    return np.einsum("j,...ijad->...iad", m, Z)


class BornCollisions:
    """The Born collision integral J_q of impurity channels on Bands (module text), the superoperator of J_0 on the
    eigenbasis of K and the finite-difference gradient corrections J1_g, J2_gg."""

    FORMS = ("redfield", "stationary")

    def __init__(self, bands, channels, sigma, cutoff=8.0, h=2e-3, principal=False, third=False, form="redfield"):
        self.b = bands
        self.principal = bool(principal)
        if form not in self.FORMS:
            raise ValueError(f"BornCollisions: form must be one of {self.FORMS}")
        self.form = form                # J_0 on coherences: Redfield or stationary (module text, BORN FORMS)
        self.channels = [c for c in _channels(channels) if isinstance(c, ImpurityChannel) and c.nV2 != 0]
        if not self.channels:
            raise ValueError("BornCollisions: no impurity channel with n V0^2 != 0")
        self.sigma, self.cutoff, self.h = float(sigma), float(cutoff), float(h)
        self.pair_free = bool(np.any(np.asarray(bands.eta) < 0))
        self.sites = [_channel_sites(c, bands.pos) for c in self.channels]
        # third-order (non-Gaussian, n <V^3>) term: only on request (module text, NON-GAUSSIAN DISORDER)
        self.third_idx = [i for i, c in enumerate(self.channels) if third and c.nV3 != 0]

    def _I(self, x, principal=None):
        """int_0^inf dt e^{-i x t}: pi delta_sigma(x) (Gaussian, cut at cutoff sigma: the default 8 keeps the jump at
        the cut, e^-32, far below the finite-difference resolution of J1, J2; particle-hole pairs are closed
        separately in _Y, see pair_free); with principal=True also
        -i P(1/x), regularized consistently with the Gaussian (a Gaussian time cut-off e^{-sigma^2 t^2 / 2}):
        -i (sqrt 2 / sigma) F(x / (sqrt 2 sigma)), F the Dawson function."""
        s = self.sigma
        d = x / s                                                       # in place: one temporary only
        d *= d
        far = d >= self.cutoff ** 2
        d *= -0.5
        np.exp(d, out=d)
        d *= np.pi / (np.sqrt(2 * np.pi) * s)
        d[far] = 0.0
        if not (self.principal if principal is None else principal):
            return d
        from scipy.special import dawsn
        return d - 1j * (np.sqrt(2) / s) * dawsn(x / (np.sqrt(2) * s))

    def _W(self, i, kA, kB):
        """W(kA_i, kB_j) = eta M_pi (PA, PB, d, d) of channel i (position-including gauge)."""
        rho, S = self.sites[i]
        U = self.channels[i].U
        EA = np.exp(-1j * kA @ rho.T)
        EB = np.exp(-1j * kB @ rho.T)
        M = EA[:, None, :, None] * U[None, None] * np.conj(EB)[None, :, None, :]
        if not (S.shape[0] == S.shape[1] and np.array_equal(S, np.eye(S.shape[0]))):
            M = np.matmul(np.matmul(S.T, M), S)                            # S^T M S: sites -> orbitals
        if not np.all(self.b.eta == 1.0):
            M *= self.b.eta[None, None, :, None]
        return M

    def _eig_pi(self, k):
        L, T, Ti = self.b.eig(k)
        ph = self.b.phase(k)
        return L, np.conj(ph)[:, :, None] * T, Ti * ph[:, None, :]

    def _Y(self, eA, eB, W, principal=None):
        """Y(A, B)[i, j] = sum_nm P_n(A_i) W_ij P_m(B_j) pi delta(L_n(A_i) - L_m(B_j))."""
        LA, TA, TiA = eA
        LB, TB, TiB = eB
        G = _sandwich(TiA, W, TB)
        x = LA[:, None, :, None] - LB[None, :, None, :]
        I = self._I(x, principal)
        if self.pair_free:
            # particle-hole (pair creation/annihilation) channels: delta(w + w') with w, w' >= gap > 0 vanishes
            # identically for elastic scattering; only the tail of the broadened delta could reach it, and that tail,
            # a violation of number conservation of order e^-(gap/sigma)^2/2, is removed here
            I = np.where(LA[:, None, :, None] * LB[None, :, None, :] > 0, I, 0.0)
        G = G * I
        return _sandwich(TA, G, TiB)

    def apply_q(self, Xper, q, workers=None, block=None):
        """J_q[X] (unit-weight channels n V0^2 as given): X (..., P, d, d) periodic orbital Wigner symbols at the grid
        points; returns the same shape, periodic orbital basis.  Rows k in blocks (block, default ~P/48) on
        parallel.pmap (workers; None: from the environment); the result does not depend on workers."""
        b = self.b
        P = b.P
        q = np.asarray(q, float)
        if self.form == "stationary":               # through the superoperator (Sup_q @ to_qp(X) = to_qp(J_q[X]))
            Sup = self.superoperator(q, workers=workers, block=block)[0]
            Xt = b.to_qp(np.asarray(Xper, complex))
            sh = Xt.shape
            out = (Sup @ Xt.reshape(-1, P * b.d * b.d).T).T.reshape(sh)
            return b.from_qp(out)
        ph = b.phase(b.k)
        X = np.conj(ph)[:, :, None] * np.asarray(Xper) * ph[:, None, :]       # periodic -> position including
        ctx = self._eig_context(q)
        if block is None:
            block = max(8, -(-P // 48))
        blocks = [np.arange(s, min(s + block, P)) for s in range(0, P, block)]
        parts = parallel.pmap(lambda r: self._apply_rows(X, q, r, ctx), blocks, workers=workers)
        out = np.concatenate(parts, axis=-3)
        return ph[:, :, None] * out * np.conj(ph)[:, None, :]                  # back to periodic

    def _eig_context(self, q):
        """Eigen-decompositions (position-including gauge) at k, k + q/2, k - q/2, shared by all row blocks."""
        k = self.b.k
        e0 = self._eig_pi(k)
        ep = e0 if not np.any(q) else self._eig_pi(k + 0.5 * q)
        em = e0 if not np.any(q) else self._eig_pi(k - 0.5 * q)
        return e0, ep, em

    def _vertices_rows(self, i, q, r, ctx):
        """The vertices of channel i needed by the rows r of J_q: (W_p0, Y_0p, Y_m0, W_0m, W_pp, Y_mm, Y_pp, W_mm),
        those indexed [k, k'] sliced by rows, those indexed [k', k] by columns."""
        k = self.b.k
        kp, km = k + 0.5 * q, k - 0.5 * q
        e0, ep, em = ctx
        sub = lambda e: tuple(x[r] for x in e)
        W_p0 = self._W(i, kp[r], k)
        Y_0p = self._Y(e0, sub(ep), self._W(i, k, kp[r]))
        Y_m0 = self._Y(sub(em), e0, self._W(i, km[r], k))
        W_0m = self._W(i, k, km[r])
        W_pp = self._W(i, kp[r], kp)
        W_mm = self._W(i, km, km[r])
        Y_mm = self._Y(em, sub(em), W_mm)
        Y_pp = self._Y(sub(ep), ep, W_pp)
        return W_p0, Y_0p, Y_m0, W_0m, W_pp, Y_mm, Y_pp, W_mm

    def _apply_rows(self, X, q, r, ctx):
        """Rows r of J_q[X] (position-including basis in and out)."""
        m = self.b.meas
        out = 0.0
        for i, ch in enumerate(self.channels):
            W_p0, Y_0p, Y_m0, W_0m, W_pp, Y_mm, Y_pp, W_mm = self._vertices_rows(i, q, r, ctx)
            A1 = _pair_loop(m, W_p0, Y_0p)
            A4 = _pair_loop(m, Y_m0, W_0m)
            Xr = X[..., r, :, :]
            t1 = A1 @ Xr
            t4 = Xr @ A4
            t2 = _pair_loop_x(m, W_pp, X, Y_mm)
            t3 = _pair_loop_x(m, Y_pp, X, W_mm)
            out = out - ch.nV2 * (t1 - t2 - t3 + t4)
        return out

    # ---- third order in the impurity potential (non-Gaussian disorder, n <V^3>): skew scattering of populations
    def skew_rates3(self):
        """Antisymmetric third-order rates omega^(3a) (P d, P d), flat index (k, n), rate density from (p, m) into
        (k, n) (no measure): N. A. Sinitsyn et al., PRB 75, 045315 (2007), Eq. (9) (impurity.skew_rates_third), with
        the matrix elements G = T^-1 W T of the generator perturbation W = eta U between the columns of K:
            omega_{l l'} = (2 pi)^2 n <V^3> sum_l'' m_l'' delta(L_l - L_l'') delta(L_l - L_l')
                           Im[G_{l' l} G_{l l''} G_{l'' l'}],   antisymmetrized.
        Particle-hole pairs are closed as in _Y.  Zero without channels with third=True."""
        b = self.b
        P, d = b.P, b.d
        n = P * d
        out = np.zeros((n, n))
        if not self.third_idx:
            return out
        ph = b.phase(b.k)
        Tpi, Tipi = np.conj(ph)[:, :, None] * b.T, b.Ti * ph[:, None, :]
        L = b.L.reshape(-1)
        D = self._I(L[:, None] - L[None, :]) / np.pi                     # delta_sigma(L_l - L_l')
        if self.pair_free:
            D = np.where(L[:, None] * L[None, :] > 0, D, 0.0)
        mflat = np.repeat(b.meas, d)
        for i in self.third_idx:
            G = np.swapaxes(_sandwich(Tipi, self._W(i, b.k, b.k), Tpi), 1, 2).reshape(n, n)
            loop = ((G * D) * mflat[None, :]) @ G                       # [l, l'] = sum_l'' m G_ll'' d(l,l'') G_l''l'
            om = (2 * np.pi) ** 2 * self.channels[i].nV3 * D * np.imag(G.T * loop)
            out += 0.5 * (om - om.T)
        return out

    def superoperator3(self, q=(0.0, 0.0)):
        """Population block of the third-order term on the eigenbasis of K (superoperator layout):
        d rho_l / dt = sum_l' m_l' omega^(3a)_{ll'} (rho_l' + rho_l)   (the skew source of impurity.ImpurityTransport).
        Momentum-local (q = 0): the coordinate shift of the third-order rates (a V^3 correction to the side jump) is
        not included, as in the semiclassical theory (module text)."""
        b = self.b
        P, d = b.P, b.d
        Sup = np.zeros((P, d, d, P, d, d), complex)
        if not self.third_idx:
            return Sup.reshape(P * d * d, P * d * d)
        om = self.skew_rates3() * np.repeat(b.meas, d)[None, :]
        om = om + np.diag(om.sum(axis=1))
        om = om.reshape(P, d, P, d)
        n_ = np.arange(d)
        for a in range(d):
            Sup[:, a, a, :, n_, n_] = np.transpose(om[:, a, :, :], (2, 0, 1))
        return Sup.reshape(P * d * d, P * d * d)

    # ---- fourth order in the impurity potential (Gaussian): the T^(1)* T^(3) skew rates that J_0 cannot produce
    def skew_rates4_ab(self):
        """Antisymmetric fourth-order rates omega^(4a)_(a+b) (P d, P d), flat index (k, n), rate density from (p, m)
        into (k, n) (no measure): the T^(1)* x T^(3) terms of the Gaussian golden rule (N. A. Sinitsyn et al., PRB 75,
        045315 (2007), Sec. IV.C, diagrams (a) and (b) of omega^(4a); impurity.skew_rates_fourth, parts 'ab'),
        in the eigenbasis of K with the matrix elements G^s_{ll'} = (T^-1 W_s T)_{ll'} of every channel s:
            omega_{ll'} = (2 pi)^2 sum_{s,t} n_s V_s^2 n_t V_t^2 delta(L_l - L_l')
                          Im{ G^s_{l'l} [ sum_{m != n'} G^s_{l,(k'm)} Z^t_{(k'm),l'} / (L_l' - L_m(k'))
                                         + sum_{m != n} Z^t_{l,(km)} / (L_l - L_m(k)) G^s_{(km),l'} ] },
            Z^t_{x,y} = sum_l'' m_l'' G^t_{x,l''} delta(L - L_l'') G^t_{l'',y}      (L = L_l' in the first term, L_l in
        the second): the on-shell (imaginary) part of the Born self-energy next to a virtual interband state of the
        same momentum, antisymmetrized.  Degenerate partners (|L_n - L_m| <= 1e-7 max|L|) are left out of the reduced
        resolvent.  Particle-hole pairs are closed as in _Y.  The ladder part (c) of omega^(4a) is already in J_0
        (the population -> coherence -> population blocks); these (a + b) terms are 2/3 of omega^(4a) for massive
        Dirac fermions."""
        b = self.b
        P, d = b.P, b.d
        n = P * d
        ph = b.phase(b.k)
        Tpi, Tipi = np.conj(ph)[:, :, None] * b.T, b.Ti * ph[:, None, :]
        L = b.L.reshape(-1)
        D = self._I(L[:, None] - L[None, :], principal=False) / np.pi     # delta_sigma(L_l - L_l')
        if self.pair_free:
            D = np.where(L[:, None] * L[None, :] > 0, D, 0.0)
        mflat = np.repeat(b.meas, d)
        dL = b.L[:, None, :] - b.L[:, :, None]                          # [k, m, n] = L_n(k) - L_m(k)
        tol = 1e-7 * max(1.0, float(np.max(np.abs(b.L))))
        Rinv = np.where(np.abs(dL) > tol, 1.0 / np.where(np.abs(dL) > tol, dL, 1.0), 0.0)
        G = [np.swapaxes(_sandwich(Tipi, self._W(i, b.k, b.k), Tpi), 1, 2).reshape(n, n)
             for i in range(len(self.channels))]
        kk = np.arange(P)
        out = np.zeros((n, n))
        for s, cs in enumerate(self.channels):
            Gs = G[s]
            for t, ct in enumerate(self.channels):
                Gt = G[t]
                # (a): Z^t with the delta at the energy of the column state l'
                Za = (Gt @ ((mflat[:, None] * D) * Gt)).reshape(P, d, P, d)[kk, :, kk, :]       # [k', m, n']
                first = np.einsum("lkm,kmn->lkn", Gs.reshape(n, P, d), Za * Rinv).reshape(n, n)
                # (b): Z^t with the delta at the energy of the row state l
                Zb = (((Gt * D) * mflat[None, :]) @ Gt).reshape(P, d, P, d)[kk, :, kk, :]       # [k, n, m]
                second = np.einsum("knm,kml->knl", Zb * np.swapaxes(Rinv, 1, 2),
                                   Gs.reshape(P, d, n)).reshape(n, n)
                om = (2 * np.pi) ** 2 * cs.nV2 * ct.nV2 * D * np.imag(Gs.T * (first + second))
                out += 0.5 * (om - om.T)
        return out

    def superoperator4(self):
        """Population block of the fourth-order (a + b) skew term (skew_rates4_ab) on the eigenbasis of K, the
        superoperator layout of superoperator3: d rho_l / dt = sum_l' m_l' omega_{ll'} (rho_l' + rho_l).  It scales
        as (n V0^2)^2 (z^2 on the Cauchy circle).  Momentum local: its coordinate shift (a correction to the side
        jump at the next order in the disorder) is not included."""
        b = self.b
        P, d = b.P, b.d
        Sup = np.zeros((P, d, d, P, d, d), complex)
        om = self.skew_rates4_ab() * np.repeat(b.meas, d)[None, :]
        om = om + np.diag(om.sum(axis=1))
        om = om.reshape(P, d, P, d)
        n_ = np.arange(d)
        for a in range(d):
            Sup[:, a, a, :, n_, n_] = np.transpose(om[:, a, :, :], (2, 0, 1))
        return Sup.reshape(P * d * d, P * d * d)

    def J1(self, Xper, g):
        """sum_a g_a J1^a[X] = -i d/de J_{e g}[X] at e = 0 (central difference)."""
        g = np.asarray(g, float)
        h = self.h / max(1.0, float(np.linalg.norm(g)))
        return -1j * (self.apply_q(Xper, h * g) - self.apply_q(Xper, -h * g)) / (2 * h)

    def J2(self, Xper, g):
        """sum_ab g_a g_b J2^ab[X] = -d^2/de^2 J_{e g}[X] at e = 0."""
        g = np.asarray(g, float)
        h = self.h / max(1.0, float(np.linalg.norm(g)))
        return -(self.apply_q(Xper, h * g) - 2 * self.apply_q(Xper, 0 * g) + self.apply_q(Xper, -h * g)) / h ** 2

    # ---- electric field: the field-corrected collision integral J_E (Atencia, Xiao and Culcer 2023, Eq. (3))
    def _g0(self, e, W, X):
        """g0(k_i, k_j) = -i int_0^inf ds e^{-iKs} [W, X] e^{iKs} (position-including basis, (P, P, d, d)) for a
        k-diagonal X (P, d, d): [W, X](i, j) = W_ij X_j - X_i W_ij (Atencia et al., Eq. (2))."""
        C = np.matmul(W, X[None]) - np.matmul(X[:, None], W)
        return -1j * self._Y(e, e, C, principal=True)

    def _g0_static(self, e, W, T, fermi_surface=True, eB=None, scale=None):
        """g0 of the equilibrium N0 = f(K) (position-including basis, (P, P, d, d)): the energy-conserving part of
        [W, f(K)] vanishes on shell and g0 is the static response of the density to the impurity,
            g0_nm(k, k') = -(f(L_m(k')) - f(L_n(k))) / (L_n(k) - L_m(k')) W_nm      (-f'(L) at L_n = L_m),
        the sigma -> 0 limit of _g0 evaluated exactly (divided differences: no broadening of the Fermi function).
        fermi_surface=True keeps the intraband pairs (n = m) only: the interband part, (f_v - f_c) / (L_c - L_v), is
        the virtual (Fermi-sea) screening cloud of the filled bands; inserted in J_E it would be relaxed by J_0 as if
        it were a real population of the empty states by the Redfield J_0; in the stationary form it cancels the
        intrinsic coherence fed back by J_0 state by state (BORN FORMS; tests/test_born_forms.py).  Default
        (fermi_surface=None at the callers): left out for form='redfield', kept with the interband drift for
        'stationary'.
        eB: the eigen-data of the second momentum (default e; row/column slices), scale: the energy scale of the
        degeneracy tests (default max(1, max |L|) of e and eB; pass the full grid's for slices)."""
        LA_, TmA, TiA = e
        LB_, TmB, TiB = e if eB is None else eB
        occ = lambda x: self.b.stats.occ(x, T)
        fA, fB = occ(LA_), occ(LB_)
        G = _sandwich(TiA, W, TmB)
        LA, LB = LA_[:, None, :, None], LB_[None, :, None, :]
        x = LA - LB
        if scale is None:
            scale = max(1.0, float(np.max(np.abs(LA_))), float(np.max(np.abs(LB_))))
        small = np.abs(x) < 1e-7 * scale
        dd = -(fB[None, :, None, :] - fA[:, None, :, None]) / np.where(small, 1.0, x)
        hh = 1e-6 * scale
        fp = (occ(0.5 * (LA + LB) + hh) - occ(0.5 * (LA + LB) - hh)) / (2 * hh)
        dd = np.where(small, fp, dd)
        if fermi_surface:
            dd = dd * np.eye(dd.shape[-1])[None, None]
        return _sandwich(TmA, G * dd, TiB)

    def field_correction_equilibrium(self, T, F, outer_principal=None, fermi_surface=None, workers=None,
                                     block=None):
        """J_E[N0] of the equilibrium density matrix (field_correction with X = N0 = f(K)), with g0 from the exact
        static response (_g0_static) at the shifted momenta k + h F, k' + h F (N0 shifted with the bands, so no
        separate F . D_k N0 term): the anomalous distribution of the electric drive.  With more than one worker
        (parallel.workers()) the rows k run in blocks on parallel.pmap.
        For a massive Dirac cone the Fermi-surface part equals the semiclassical side-jump source
        f0'(e_k) F . sum_k' w_kk' dr_k'k (Sinitsyn et al., PRB 75, 045315 (2007), Eqs. 19 and 24; Du et al., Nat. Commun.
        10, 3047 (2019)) state by state, with or without tilt.  Its s-wave tilt part is a zero mode of the elastic J_0:
        solve with number conservation on every energy shell, the constraint rows weighted by the k-measure
        (energy_modes, _weighted)."""
        b = self.b
        if not b.herm:
            raise NotImplementedError("field_correction: electrons (unit metric) only")
        F = np.asarray(F, float)
        k = b.k
        P = b.P
        if fermi_surface is None:
            fermi_surface = self.form == "redfield"
        h = self.h / max(1.0, float(np.linalg.norm(F)))
        ph = b.phase(k)
        e0 = self._eig_pi(k)
        ep, em = self._eig_pi(k + h * F), self._eig_pi(k - h * F)
        sp = max(1.0, float(np.max(np.abs(ep[0]))))
        sm = max(1.0, float(np.max(np.abs(em[0]))))
        m = b.meas
        kph, kmh = k + h * F, k - h * F

        def rows(r):
            full = r is None
            sub = (lambda e: e) if full else (lambda e: tuple(x[r] for x in e))
            kr = slice(None) if full else r
            out = 0.0
            for i, ch in enumerate(self.channels):
                D = lambda rA, rB, eA, eB: (
                    self._g0_static(eA[0], self._W(i, kph[rA], kph[rB]), T, fermi_surface, eA[1], sp)
                    - self._g0_static(eB[0], self._W(i, kmh[rA], kmh[rB]), T, fermi_surface, eB[1], sm)) / (2 * h)
                Dr = D(kr, slice(None), (sub(ep), ep), (sub(em), em))
                Gr = self._Y(sub(e0), e0, -1j * Dr, principal=outer_principal)
                del Dr
                if full:
                    W0r = W0c = self._W(i, k, k)
                    Gc = Gr
                else:
                    W0r, W0c = self._W(i, k[r], k), self._W(i, k, k[r])
                    Dc = D(slice(None), kr, (ep, sub(ep)), (em, sub(em)))
                    Gc = self._Y(e0, sub(e0), -1j * Dc, principal=outer_principal)
                    del Dc
                out = out - ch.nV2 * (_pair_loop(m, W0r, Gc) - _pair_loop(m, Gr, W0c))
            return out

        nw = parallel.workers() if workers is None else max(1, int(workers))
        if nw <= 1:
            out = rows(None)
        else:
            if block is None:
                block = max(8, -(-P // 48))
            blocks = [np.arange(s_, min(s_ + block, P)) for s_ in range(0, P, block)]
            out = np.concatenate(parallel.pmap(rows, blocks, workers=nw), axis=0)
        return ph[:, :, None] * out * np.conj(ph)[:, None, :]

    def field_correction(self, Xper, F, dXper=None, outer_principal=None):
        """Field correction J_E[X] of the Born collision integral for a uniform force F (potential Phi = -F.r) on a
        k-diagonal density matrix X (P, d, d), periodic orbital basis in and out; dXper = F . D_k X (Bands.covariant_dk,
        computed if not given).  First order in Phi of the Born term with the propagation of the fluctuating part
        under K + Phi (R. B. Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eq. (3); written in time):
            g0 = -i int_0^inf ds e^{-iKs} [W, X] e^{iKs},     Gamma = int_0^inf du e^{-iKu} [Phi, g0] e^{iKu},
            J_E[X] = - < [W, Gamma] >   (the right-hand side of dN/dt; Atencia's -J_E),
        with [Phi, g0](k, k') = -i F.(d_k + d_k') g0(k, k') in the position-including basis: the derivative along a
        common shift of both momenta, by central differences in the Bloch data (step h) plus g0[F . D_k X].
        g0 keeps the principal part (Gaussian-regularized, _I): for X = f(K) the energy-conserving part of [W, X]
        vanishes on shell and g0 is the static response -(f_m - f_n)/(L_n - L_m) W_nm of the density to the impurity,
        which is what J_E[N0] (the anomalous distribution) is made of.  The outer integral keeps pi delta only (the
        convention of J_0; principal=True keeps both), so every term is local in the pair (k, k').  Unit metric
        (fermions) only."""
        b = self.b
        if not b.herm:
            raise NotImplementedError("field_correction: electrons (unit metric) only")
        F = np.asarray(F, float)
        if dXper is None:
            dXper = b.covariant_dk(Xper, F)
        k = b.k
        h = self.h / max(1.0, float(np.linalg.norm(F)))
        ph = b.phase(k)
        to_pi = lambda Y: np.conj(ph)[:, :, None] * Y * ph[:, None, :]
        X, dX = to_pi(np.asarray(Xper, complex)), to_pi(np.asarray(dXper, complex))
        e0 = self._eig_pi(k)
        ep, em = self._eig_pi(k + h * F), self._eig_pi(k - h * F)
        m = b.meas
        out = np.zeros(X.shape, complex)
        for i, ch in enumerate(self.channels):
            W0 = self._W(i, k, k)
            D = (self._g0(ep, self._W(i, k + h * F, k + h * F), X)
                 - self._g0(em, self._W(i, k - h * F, k - h * F), X)) / (2 * h)
            D += self._g0(e0, W0, dX)
            Gam = self._Y(e0, e0, -1j * D, principal=outer_principal)
            del D
            t1 = _pair_loop(m, W0, Gam)
            t2 = _pair_loop(m, Gam, W0)
            out -= ch.nV2 * (t1 - t2)
        return ph[:, :, None] * out * np.conj(ph)[:, None, :]

    def superoperator(self, q=(0.0, 0.0), workers=None, block=None, form=None):
        """J_q on the eigenbasis of K at the grid points (the Bands' own T, Ti; input rho~(k'), output at k):
        matrix (P d^2, P d^2), index (k, a, b) of rho~_ab(k), so that Sup_q @ to_qp(X) = to_qp(apply_q(X)).  At
        q = 0 (J_0) also the out-scattering (quasiparticle) rates 1/tau_n(k) (P, d); otherwise rates is None.
        Built in blocks of rows k (superoperator_rows; block: rows per block, default ~P/48), on parallel.pmap
        (workers; None: from the environment); the blocks do not depend on workers, nor does the result."""
        b = self.b
        P, d = b.P, b.d
        q = np.asarray(q, float)
        ctx = self._sup_context(q)
        if block is None:
            block = max(8, -(-P // 48))
        blocks = [np.arange(s, min(s + block, P)) for s in range(0, P, block)]
        parts = parallel.pmap(lambda r: self.superoperator_rows(q, r, ctx, form), blocks, workers=workers)
        Sup = np.concatenate([x[0] for x in parts], axis=0)
        rates = np.concatenate([x[1] for x in parts], axis=0) if not np.any(q) else None
        return Sup.reshape(P * d * d, P * d * d), rates

    def _sup_context(self, q):
        """Eigen-decompositions at k, k + q/2, k - q/2 (position-including gauge) shared by all row blocks."""
        b = self.b
        k = b.k
        ph = b.phase(k)
        Tpi, Tipi = np.conj(ph)[:, :, None] * b.T, b.Ti * ph[:, None, :]
        e0 = (b.L, Tpi, Tipi)
        ep = e0 if not np.any(q) else self._eig_pi(k + 0.5 * q)
        em = e0 if not np.any(q) else self._eig_pi(k - 0.5 * q)
        return e0, ep, em

    def _stationary_rows(self, r, ctx):
        """Rows r of the q = 0 superoperator in the stationary form (module text, BORN FORMS):
            J[X] = - < [W, I o [W, X]] >,     (I o M)(k', k) = sum_nm P_n(k') M P_m(k) I(L_n(k') - L_m(k)),
        the fluctuating part g = -i int_0^inf ds e^{-iKs} [W, X] e^{iKs} of a stationary density matrix (R. B. Atencia,
        D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eq. (2); the g0 of field_correction).  In the eigenbasis,
        G(k, k') = T^-1(k) W T(k'), I_{nm}(k', k) = I(L_n(k') - L_m(k)):
            t1: y_ad(k) += sum m' G_an(k,k') G_nb(k',k) I_nd(k',k) x_bd(k)         t4: x_ab(k) G_bn(k,k') I_an(k,k') G_nd(k',k)
            t2: y_am(k) += sum m' G_an(k,k') x_nb(k') G_bm(k',k) I_nm(k',k)        t3: G_an(k,k') x_nc(k') G_cm(k',k) I_ac(k,k')
        J = -n V0^2 (t1 - t2 - t3 + t4).  On populations (x diagonal) it is the Redfield form exactly."""
        b = self.b
        P, d = b.P, b.d
        k = b.k
        L, Tpi, Tipi = ctx[0]
        m = b.meas
        R = len(r)
        Sup = np.zeros((R, d, d, P, d, d), complex)
        rates = np.zeros((R, d))
        idx = np.arange(R)
        Dc = self._I(L[:, None, :, None] - L[r][None, :, None, :])       # [k', k, n, m] = I(L_n(k') - L_m(k))
        Dr = self._I(L[r][:, None, :, None] - L[None, :, None, :])       # [k, k', a, n] = I(L_a(k) - L_n(k'))
        if self.pair_free:
            Dc = np.where(L[:, None, :, None] * L[r][None, :, None, :] > 0, Dc, 0.0)
            Dr = np.where(L[r][:, None, :, None] * L[None, :, None, :] > 0, Dr, 0.0)
        for i, ch in enumerate(self.channels):
            lam = ch.nV2
            G = _sandwich(Tipi[r], self._W(i, k[r], k), Tpi)              # (R, P, d, d): G(k, k')
            Gt = _sandwich(Tipi, self._W(i, k, k[r]), Tpi[r])             # (P, R, d, d): G(k', k)
            T1 = np.einsum("j,ijan,jinb,jind->iabd", m, G, Gt, Dc, optimize=True)
            T4 = np.einsum("j,ijbn,ijan,jind->iabd", m, G, Dr, Gt, optimize=True)
            for a_ in range(d):
                for d_ in range(d):
                    Sup[idx, a_, d_, r, :, d_] += -lam * T1[:, a_, :, d_]          # input (b, d)
                    Sup[idx, a_, d_, r, a_, :] += -lam * T4[:, a_, :, d_]          # input (a, b)
            rates += lam * 2 * np.real(np.einsum("iaaa->ia", T1))
            mm = m[None, None, None, :, None, None]
            Sup += lam * mm * np.einsum("ijan,jibm,jinm->iamjnb", G, Gt, Dc, optimize=True)      # t2
            Sup += lam * mm * np.einsum("ijan,jicm,ijac->iamjnc", G, Gt, Dr, optimize=True)      # t3
        return Sup, rates

    def _stationary_rows_q(self, q, r, ctx):
        """Rows r of the superoperator J_q in the stationary form at finite q (Wigner pair k + q/2, k - q/2; module
        text, BORN FORMS).  With X(k) = <k+|rho|k-> and intermediate momenta k' (unshifted) in the out-scattering
        terms, as the Redfield form:
            t1 = sum_k' W(k+,k') I_{k',k-} o [W(k',k+) X(k)]            t4 = sum_k' I_{k+,k'} o [X(k) W(k-,k')] W(k',k-)
            t2 = sum_k' W(k+,k'+) I_{k'+,k-} o [X(k') W(k'-,k-)]          t3 = sum_k' I_{k+,k'-} o [W(k+,k'+) X(k')] W(k'-,k-)
        J_q = -n V0^2 (t1 - t2 - t3 + t4), written on the eigenbasis of K at the grid points (input and output) with the
        projectors of I o at the shifted momenta (overlaps B+- = T0^-1 T+-)."""
        b = self.b
        P, d = b.P, b.d
        k = b.k
        kp, km = k + 0.5 * q, k - 0.5 * q
        (L0, T0, Ti0), (Lp, Tp, Tip), (Lm, Tm, Tim) = ctx
        m = b.meas
        R = len(r)
        Sup = np.zeros((R, d, d, P, d, d), complex)
        idx = np.arange(R)
        Bp, Bpi, Bm, Bmi = Ti0 @ Tp, Tip @ T0, Ti0 @ Tm, Tim @ T0

        def II(LA, LB):                                 # [A, B, n, m] = I(LA_n - LB_m)
            x = LA[:, None, :, None] - LB[None, :, None, :]
            out = self._I(x)
            if self.pair_free:
                out = np.where(LA[:, None, :, None] * LB[None, :, None, :] > 0, out, 0.0)
            return out

        I1, I4 = II(L0, Lm[r]), II(Lp[r], L0)           # [k', k], [k, k']
        I2, I3 = II(Lp, Lm[r]), II(Lp[r], Lm)           # [k'+, k-], [k+, k'-]
        mm = m[None, None, None, :, None, None]
        for i, ch in enumerate(self.channels):
            lam = ch.nV2
            G1 = _sandwich(Ti0[r], self._W(i, kp[r], k), T0)             # [k, k'] = T0^-1(k) W(k+, k') T0(k')
            G2 = _sandwich(Ti0, self._W(i, k, kp[r]), T0[r])             # [k', k]
            T1 = np.einsum("j,ijan,jinb,jinm->iabm", m, G1, G2, I1, optimize=True)
            C1 = np.einsum("iabm,icm,imd->iadbc", T1, Bm[r], Bmi[r], optimize=True)
            G4a = _sandwich(Ti0[r], self._W(i, km[r], k), T0)            # [k, k']: W(k-, k')
            G4b = _sandwich(Ti0, self._W(i, k, km[r]), T0[r])            # [k', k]: W(k', k-)
            T4 = np.einsum("j,ijcm,jimd,ijnm->incd", m, G4a, G4b, I4, optimize=True)
            C4 = np.einsum("ian,inb,incd->iadbc", Bp[r], Bpi[r], T4, optimize=True)
            Sup[idx, :, :, r, :, :] += -lam * (C1 + C4)
            H2a = _sandwich(Ti0[r], self._W(i, kp[r], kp), Tp)           # [k, k']: W(k+, k'+), T+(k')
            H2b = _sandwich(Ti0, self._W(i, km, km[r]), Tm[r])           # [k', k]: W(k'-, k-), T-(k)
            Sup += lam * mm * np.einsum("ijan,jnp,jicm,imd,jinm->iadjpc", H2a, Bpi, H2b, Bmi[r], I2, optimize=True)
            H3a = _sandwich(Tip[r], self._W(i, kp[r], kp), T0)           # [k, k']: T+^-1(k) W(k+, k'+) T0(k')
            H3b = _sandwich(Tim, self._W(i, km, km[r]), T0[r])           # [k', k]: T-^-1(k') W(k'-, k-) T0(k)
            Sup += lam * mm * np.einsum("ian,ijnp,jcm,jimd,ijnm->iadjpc", Bp[r], H3a, Bm, H3b, I3, optimize=True)
        return Sup, np.zeros((R, d))

    def superoperator_rows(self, q, rows, ctx=None, form=None):
        """Rows k in `rows` of superoperator(q): (Sup (R, d, d, P, d, d), rates (R, d) or zeros).  Every row needs
        the vertices from its own momentum to all others and back (W, Y sliced by rows and by columns).
        form: "redfield" or "stationary" (default self.form; module text, BORN FORMS)."""
        b = self.b
        P, d = b.P, b.d
        q = np.asarray(q, float)
        r = np.asarray(rows, dtype=int)
        ctx = self._sup_context(q) if ctx is None else ctx
        if form is None:
            form = self.form
        if form == "stationary":
            return self._stationary_rows(r, ctx) if not np.any(q) else self._stationary_rows_q(q, r, ctx)
        Tpi, Tipi = ctx[0][1], ctx[0][2]
        m = b.meas
        R = len(r)
        Sup = np.zeros((R, d, d, P, d, d), complex)
        rates = np.zeros((R, d))
        eye = np.eye(d)
        idx = np.arange(R)
        mm = m[None, None, None, :, None, None]
        for i, ch in enumerate(self.channels):
            lam = ch.nV2
            W_p0, Y_0p, Y_m0, W_0m, W_pp, Y_mm, Y_pp, W_mm = self._vertices_rows(i, q, r, ctx)
            A1 = Tipi[r] @ _pair_loop(m, W_p0, Y_0p) @ Tpi[r]
            A4 = Tipi[r] @ _pair_loop(m, Y_m0, W_0m) @ Tpi[r]
            del W_p0, Y_0p, Y_m0, W_0m
            # local terms: (A1 X)_ad = A1_ab X_bd ; (X A4)_ad = X_ac A4_cd   -> Sup[k, a, d, k, b, c]
            loc = np.einsum("iab,cd->iabcd", A1, eye) + np.einsum("ab,icd->iabcd", eye, A4)
            Sup[idx, :, :, r, :, :] += -lam * np.transpose(loc, (0, 1, 4, 2, 3))
            if not np.any(q):
                rates += lam * 2 * np.real(np.diagonal(A1, axis1=1, axis2=2))
            # nonlocal: L(k,k')_ab X_bc(k') R(k',k)_cd for (W_pp, Y_mm) and (Y_pp, W_mm): L rows, R columns;
            # Sup[k, a, d, k', b, c] += lam m_k' L[k, k', a, b] R[k', k, c, d]
            for Lv, Rv in ((W_pp, Y_mm), (Y_pp, W_mm)):
                Lq = _sandwich(Tipi[r], Lv, Tpi)                            # (R, P, a, b)
                Rq = np.swapaxes(_sandwich(Tipi, Rv, Tpi[r]), 0, 1)         # (R, P, c, d)
                Sup += lam * (mm * Lq.transpose(0, 2, 1, 3)[:, :, None, :, :, None]
                              * Rq.transpose(0, 3, 1, 2)[:, None, :, :, None, :])
            del W_pp, Y_mm, Y_pp, W_mm
        return Sup, rates

    def gradient_superoperators(self, g, J0=None, third=False):
        """(J1_g, J2_g) superoperators (eigenbasis): -i d/de J_{e g} and -d^2/de^2 J_{e g} at e = 0, central
        differences with step h (module text); third=True: those of the third-order term J3 instead."""
        g = np.asarray(g, float)
        h = self.h / max(1.0, float(np.linalg.norm(g)))
        op = self.superoperator3 if third else (lambda q: self.superoperator(q)[0])
        Sp = op(h * g)
        Sm = op(-h * g)
        J0 = op(np.zeros(2)) if J0 is None else J0
        J1 = (-1j / (2 * h)) * (Sp - Sm)
        Sp += Sm
        Sp -= 2 * J0
        Sp *= -1.0 / h ** 2
        return J1, Sp


# ====================================================================== the kinetic solver
class ExtrinsicNonlinear:
    """Second-order (and linear) response to a uniform temperature gradient with the Born collision integral (module
    text).  bands: Bands (from_grid(QKTGrid) for a lattice model); channels: impurity channels (ImpurityChannel,
    e.g. impurity.site_impurities); sigma: width of the energy delta.  Everything that does not depend on T is built
    once (the superoperator, the null vectors)."""

    def __init__(self, bands, channels, sigma, cutoff=8.0, h=2e-3, n_cauchy=12, radius=None, degen_tol=1e-7,
                 principal=False, third=False, third_scale=1.0, form="stationary", fourth=None):
        self.b = bands
        self.coll = BornCollisions(bands, channels, sigma, cutoff, h, principal, third, form=form)
        self.form = form
        self.J0b, self.rates = self.coll.superoperator()
        self.J03 = self.coll.superoperator3() if self.coll.third_idx else None
        self.third_scale = float(third_scale)
        self.J0 = self.J0b if self.J03 is None else self.J0b + self.third_scale * self.J03
        # fourth order (Gaussian, T^(1)* T^(3)): the (a + b) skew rates of omega^(4a), ~ (n V0^2)^2 (module text)
        self.fourth = (form == "redfield") if fourth is None else bool(fourth)
        self.J04 = self.coll.superoperator4() if self.fourth else None
        b = bands
        P, d = b.P, b.d
        self.n = P * d * d
        Lqp = b.L[:, :, None] - b.L[:, None, :]
        self.Delta = (1j * Lqp).reshape(-1)
        a_, c_ = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
        self.isD = np.tile((a_ == c_).reshape(-1), P)
        self.isO = (~self.isD) & (np.abs(Lqp.reshape(-1)) > degen_tol)
        self.n_cauchy = int(n_cauchy)
        self._null()
        if radius is None:
            gap = np.min(np.abs(self.Delta[self.isO])) if np.any(self.isO) else 1.0
            norm = np.max(np.sum(np.abs(self.J0b), axis=1))
            if self.J03 is not None:          # bound for any third_scale up to max(1, |third_scale|)
                norm += max(1.0, abs(self.third_scale)) * np.max(np.sum(np.abs(self.J03), axis=1))
            radius = 0.25 * gap / max(norm, 1e-300)
            if self.J04 is not None:          # r norm + r^2 norm4 = gap / 4
                n4 = float(np.max(np.sum(np.abs(self.J04), axis=1)))
                if n4 > 0:
                    radius = min(radius, 0.5 * gap / (norm + np.sqrt(norm ** 2 + n4 * gap)))
        self.radius = float(radius)
        floor = 1e-12 * max(float(np.max(self.rates)), 1e-300)
        self.tau = 1.0 / np.maximum(self.rates, floor)

    # ---- null space of the elastic collision operator (number conservation on connected sets)
    def _null(self):
        b = self.b
        P, d = b.P, b.d
        Dpos = np.flatnonzero(self.isD)                                       # flat index of (k, n, n)
        JDD = self.J0b[np.ix_(Dpos, Dpos)]           # Born part: J3 has the same null vectors (module text)
        from scipy.sparse.csgraph import connected_components
        top = max(float(np.max(np.abs(JDD))), 1e-300)
        # sets of states linked by more than 1e-9 of the largest rate: the Gaussian tails below that (energies more
        # than ~6.4 sigma apart) would only add nearly-null modes (ill conditioning) and are cut
        A = np.abs(JDD) > 1e-9 * top
        A = A | A.T
        _, lab = connected_components(A, directed=False)
        cols = []
        for c in np.unique(lab):
            idx = np.flatnonzero(lab == c)
            leak = np.max(np.abs(JDD[:, idx].sum(axis=1)))
            if leak <= 1e-6 * top:
                u = np.zeros(self.n)
                u[Dpos[idx]] = 1.0
                cols.append(u)
        self.U = np.array(cols).T if cols else np.zeros((self.n, 0))

    def operator(self, z, variant="full"):
        """i[K,.] - z J (flat superoperator) for the variant (module text)."""
        if variant in ("full", "coherent"):
            J = self.J0
        elif variant == "nofeed":
            # 'full' without the coherence -> population block of J_0 (no Born skew, no intrinsic coherence fed
            # back into the populations; the side-jump velocity stays): isolates the skew-type part (module text)
            J = self.J0.copy()
            J[np.ix_(np.flatnonzero(self.isD), np.flatnonzero(~self.isD))] = 0.0
        else:
            tau = self.tau.reshape(self.b.P, self.b.d)
            Gam = (0.5 * (1 / tau[:, :, None] + 1 / tau[:, None, :])).reshape(-1)
            if variant == "rta":
                J = np.diag(-Gam).astype(complex)
            elif variant in ("boltzmann", "shift"):
                J = np.diag(-Gam).astype(complex)
                Dp = np.flatnonzero(self.isD)
                J[np.ix_(Dp, Dp)] = self.J0[np.ix_(Dp, Dp)]
            else:
                raise ValueError(f"variant must be one of {VARIANTS}")
        A = np.diag(self.Delta) - z * J
        if self.J04 is not None and variant in ("full", "coherent"):
            A -= z ** 2 * self.J04                  # (a + b) skew of omega^(4a): second power of the disorder
        return A

    def energy_modes(self, modes=None):
        """Null-space columns extended by the energy distributions: on every number-conserving set of populations
        (self.U) the Legendre polynomials P_j(E), j < modes (default: one per sigma of the set's energy range).  The
        elastic Born operator conserves the number on every energy shell; with the Gaussian delta these are nearly
        null modes.  A second-order electric source has a shell average (Joule heating), which elastic scattering
        cannot relax: its energy distribution is fixed by inelastic processes and carries no current on an exact
        shell, but here it would be amplified by (energy range / sigma)^2 and leak into the currents through the
        truncated k window.  run_electric solves orthogonally to these modes (bordered system, as for self.U)."""
        L = self.b.L.reshape(-1)
        Dpos = np.flatnonzero(self.isD)
        E = np.zeros(self.n)
        E[Dpos] = L
        cols = []
        for c in range(self.U.shape[1]):
            idx = np.flatnonzero(self.U[:, c])
            lo, hi = float(E[idx].min()), float(E[idx].max())
            n = int(np.ceil((hi - lo) / self.coll.sigma)) + 1 if modes is None else int(modes)
            n = max(1, min(n, len(idx) // 4))
            x = 2 * (E[idx] - lo) / max(hi - lo, 1e-300) - 1
            V = np.polynomial.legendre.legvander(x, n - 1)
            for j in range(n):
                u = np.zeros(self.n)
                u[idx] = V[:, j]
                cols.append(u)
        return np.array(cols).T if cols else np.zeros((self.n, 0))

    def _weighted(self, U):
        """Constraint rows of the bordered solves: the left null vectors of J_0 carry the k-measure
        (sum_k meas_k J_0[k, k'] = 0), so the conserved number of x is sum_k meas_k x_k, not sum_k x_k.  On a uniform
        grid the weights are exactly 1 (results unchanged); on a polar or other non-uniform grid the unweighted rows
        fixed the zero modes (e.g. the s-wave tilt part of the anomalous distribution) with the wrong measure."""
        w = np.repeat(self.b.meas, self.b.d * self.b.d)
        return U * (w / np.max(w))[:, None]

    def _factor(self, z, variant, U=None):
        A = self.operator(z, variant)
        if U is None:
            U = self.U
        U = U if variant not in ("rta",) else np.zeros((self.n, 0))
        nc = U.shape[1]
        if nc:
            B = np.zeros((self.n + nc, self.n + nc), complex)
            B[:self.n, :self.n] = A
            B[:self.n, self.n:] = U
            B[self.n:, :self.n] = self._weighted(U).T
            A = B
        return sla.lu_factor(A), nc

    def _solve(self, fac, src):
        """src (..., P, d, d) eigenbasis -> rho~ (..., P, d, d)."""
        lu, nc = fac
        sh = src.shape
        rhs = src.reshape(-1, self.n).T
        if nc:
            rhs = np.vstack([rhs, np.zeros((nc, rhs.shape[1]))])
        x = sla.lu_solve(lu, rhs)[:self.n]
        return x.T.reshape(sh)

    def _z_workers(self, workers=None):
        """Processes for the Cauchy points: the requested (or environment) number, capped so that the dense operators
        of the running points (about four n x n complex matrices each: operator, bordered copy, LU) fit in half of
        the memory of the job (SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU, else the physical memory)."""
        nw = parallel.workers() if workers is None else max(1, int(workers))
        if nw <= 1:
            return 1
        per = 4.0 * 16.0 * float(self.n + self.U.shape[1]) ** 2
        mem = None
        if os.environ.get("SLURM_MEM_PER_NODE"):
            mem = float(os.environ["SLURM_MEM_PER_NODE"]) * 2 ** 20
        elif os.environ.get("SLURM_MEM_PER_CPU") and os.environ.get("SLURM_CPUS_PER_TASK"):
            mem = float(os.environ["SLURM_MEM_PER_CPU"]) * float(os.environ["SLURM_CPUS_PER_TASK"]) * 2 ** 20
        else:
            try:
                mem = float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            except (ValueError, OSError, AttributeError):
                mem = None
        if mem is not None:
            nw = min(nw, max(1, int(0.5 * mem // per)))
        return nw

    def _zs(self):
        """Points of the Cauchy circle |z| = radius (z = 1: the physical disorder)."""
        M = self.n_cauchy
        return self.radius * np.exp(2j * np.pi * (np.arange(M) + 0.5) / M)

    # ---- order-by-order solution at every z
    def _gradient_ops(self):
        """J1_g superoperators and J2_g[d_T^2 N0]-ready superoperators for the gradients x, y, x + y (cached)."""
        # the third-order skew term is momentum-local (superoperator3): only the Born J_q has gradient corrections
        if getattr(self, "_grad_b", None) is None:
            self._grad_b = {}
            for key, gv in DIRS.items():
                J1, J2 = self.coll.gradient_superoperators(gv, self.J0b)
                self._grad_b[key] = (J1.astype(np.complex64), J2.astype(np.complex64))   # memory; 1e-7 is enough
        return self._grad_b

    def _fs_kw(self, sea=True):
        """Keyword of the equilibrium field corrections J_E[N0], J_E2[N0]: the Redfield form keeps their intraband
        (Fermi-surface) part only (its default); the stationary form keeps their Fermi-sea part exactly when the
        interband (Fermi-sea) drift is kept (sea=True), so that the two Fermi-sea population sources cancel (module
        text, BORN FORMS)."""
        return {} if self.form == "redfield" else {"fermi_surface": not sea}

    def set_third_scale(self, s):
        """Multiply the third-order (n <V^3>) term by s (e.g. +-s for the part linear in V1^3) without rebuilding."""
        self.third_scale = float(s)
        if self.J03 is not None:
            self.J0 = self.J0b + self.third_scale * self.J03

    def run(self, temperatures, observables=("heat",), variants=("full",), j1_scale=1.0, j2_scale=1.0, moyal=True,
            workers=None):
        """Laurent coefficients of the first- and second-order currents for every temperature, observable and variant.
        Returns {variant: {T: {observable: dict(first={m: (2, 2)}, second={m: (2, 2, 2)}, diag1={m: (2, P, d)})}}},
        m = -2, -1, 0 (powers of the disorder; z = 1 is the physical disorder).  first[m][c, b]: current along c per
        unit d_bT; second[m][c, a, b]: per d_aT d_bT (symmetric, from gradients x, y, x + y); diag1[m][a]: the
        populations of rho1 per unit d_aT.  Local currents (no transport corrections; see coefficients).
        j1_scale, j2_scale multiply J1 and J2 (the coordinate-shift terms) in the variants that have them.
        workers: processes for the points of the Cauchy circle (None: from the environment; capped by memory)."""
        b = self.b
        P, d = b.P, b.d
        Ts = list(np.atleast_1d(temperatures))
        nT = len(Ts)
        dN = [b.dT_N0(T) for T in Ts]
        Dd = b.to_qp(np.stack([x[0] for x in dN])).reshape(nT, -1)            # eigenbasis, flat
        D2 = b.to_qp(np.stack([x[1] for x in dN])).reshape(nT, -1)
        jts = {o: b.current_vertices(o) for o in observables}
        grad = self._gradient_ops() if any(v in ("shift", "coherent", "full", "nofeed") for v in variants) else None
        src = {}
        for key, gv in DIRS.items():
            dr1 = b.to_qp(b.drift(np.stack([x[0] for x in dN]), gv)).reshape(nT, -1)
            dr2 = b.to_qp(b.drift(np.stack([x[1] for x in dN]), gv)).reshape(nT, -1)
            if moyal and b.grid is not None:
                gr = b.grid
                M2 = np.stack([b.to_qp(gr._moyal2(x[1].reshape(gr.N1, gr.N2, d, d), gv).reshape(P, d, d))
                               for x in dN]).reshape(nT, -1)
            else:
                M2 = np.zeros_like(dr1)
            if grad is not None:
                J1, J2 = grad[key]
                src[key] = dict(dr1=dr1, dr2=dr2, M2=M2, J1d1=Dd @ J1.T, J1d2=D2 @ J1.T, J2d2=0.5 * (D2 @ J2.T))
            else:
                src[key] = dict(dr1=dr1, dr2=dr2, M2=M2)
        zs = self._zs()
        M = len(zs)
        keys = list(DIRS)
        out = {}
        for v in variants:
            s1 = j1_scale if v in ("shift", "full", "nofeed") else 0.0
            s2 = j2_scale if v in ("shift", "full", "nofeed") else 0.0
            acc1 = {o: {mm: np.zeros((nT, 3, 2), complex) for mm in (-2, -1, 0)} for o in observables}
            acc2 = {o: {mm: np.zeros((nT, 3, 2), complex) for mm in (-2, -1, 0)} for o in observables}
            accd = {mm: np.zeros((nT, 3, P, d), complex) for mm in (-2, -1, 0)}
            def one_z(z):
                # everything at one point z of the Cauchy circle: (populations of rho1, currents) per gradient
                fac = self._factor(z, v)
                rows = []
                for key in keys:
                    sk = src[key]
                    rhs1, rhs1T = sk["dr1"], sk["dr2"]
                    if s1:
                        rhs1 = rhs1 + z * s1 * sk["J1d1"]
                        rhs1T = rhs1T + z * s1 * sk["J1d2"]
                    r1 = self._solve(fac, rhs1.reshape(nT, P, d, d))
                    r1T = self._solve(fac, rhs1T.reshape(nT, P, d, d))
                    rhs2 = b.to_qp(b.drift(b.from_qp(r1T), DIRS[key])).reshape(nT, -1) + sk["M2"]
                    if s1:
                        rhs2 = rhs2 + z * s1 * (r1T.reshape(nT, -1) @ grad[key][0].T)
                    if s2:
                        rhs2 = rhs2 + z * s2 * sk["J2d2"]
                    r2 = self._solve(fac, rhs2.reshape(nT, P, d, d))
                    rows.append((np.diagonal(r1, axis1=-2, axis2=-1).copy(),
                                 {o: (b.current(jts[o], r1), b.current(jts[o], r2)) for o in observables}))
                return rows

            # the points z are independent (one factorization each): on parallel.pmap, summed here in order
            for z, rows in zip(zs, parallel.pmap(one_z, list(zs), workers=self._z_workers(workers))):
                w = {mm: z ** (-mm) / M for mm in (-2, -1, 0)}
                for ik, (dg, cur) in enumerate(rows):
                    for mm in (-2, -1, 0):
                        accd[mm][:, ik] += dg * w[mm]
                    for o in observables:
                        c1, c2 = cur[o]
                        for mm in (-2, -1, 0):
                            acc1[o][mm][:, ik] += c1 * w[mm]
                            acc2[o][mm][:, ik] += c2 * w[mm]
            res = {}
            for it, T in enumerate(Ts):
                res[T] = {}
                for o in observables:
                    first = {mm: np.real(acc1[o][mm][it, :2].T) for mm in (-2, -1, 0)}   # [c, b]
                    second = {}
                    for mm in (-2, -1, 0):
                        cx, cy, cs = (np.real(acc2[o][mm][it, i]) for i in range(3))
                        cxy = 0.5 * (cs - cx - cy)
                        X2 = np.zeros((2, 2, 2))
                        for c in (0, 1):
                            X2[c] = [[cx[c], cxy[c]], [cxy[c], cy[c]]]
                        second[mm] = X2
                    res[T][o] = dict(first=first, second=second,
                                     diag1={mm: np.real(accd[mm][it, :2]) for mm in (-2, -1, 0)})
            out[v] = res
        return out

    def coefficients(self, temperatures, observables=("heat",), variants=("full",), j1_scale=1.0, j2_scale=1.0,
                     transport=True):
        """Second-order coefficients per cell in the convention of responses.second_order (j_c = -sum kappa_cab
        d_aT d_bT; spin in units of -hbar z): {variant: {T: {observable: {2, 1, 0: (2, 2, 2)}}}} (tau^2, tau^1, tau^0
        contributions at the physical disorder).  transport=True adds the Moyal current to 0 and removes the curl of
        the magnetization of the band-diagonal rho1 (1/lambda part at 1, lambda^0 part at 0), lattice models only.
        Also returns the raw run (key 'run')."""
        raw = self.run(temperatures, observables, variants, j1_scale, j2_scale)
        A = self.b.cell_area
        out = {"run": raw}
        g = self.b.grid
        for v in variants:
            out[v] = {}
            for T in raw[v]:
                out[v][T] = {}
                for o in observables:
                    sg = RS._sign(o)
                    r = raw[v][T][o]
                    co = {2: -A * sg * r["second"][-2], 1: -A * sg * r["second"][-1], 0: -A * sg * r["second"][0]}
                    if transport and g is not None:
                        co[0] = co[0] - A * sg * RS.moyal_tensor(g, T, o)
                        for n_, mm in ((1, -1), (0, 0)):
                            co[n_] = co[n_] + magnetization_curl(g, T, o, self.lam_from_diag(T, r["diag1"][mm]))
                    out[v][T][o] = co
        return out

    def lam_from_diag(self, T, diag):
        """Lambda_a(k, n) with rho1_nn = -Lambda_a d_T w(L_n) per unit d_aT (diag (2, P, d)), shaped (2, N1, N2, d)."""
        w1, _ = self.b.stats.occ_dT(self.b.L, T)
        big = np.abs(w1) > 1e-12 * max(float(np.max(np.abs(w1))), 1e-300)
        lam = np.where(big[None], -diag / np.where(big, w1, 1.0)[None], 0.0)
        g = self.b.grid
        return lam.reshape(2, g.N1, g.N2, self.b.d) if g is not None else lam

    # ---- linear order, explicit split of the tau^0 part
    def linear_parts(self, T, observable="heat", shift=True, drive="thermal", je_principal=None, fermi_surface=None):
        """Hall-type split of the tau^0 linear response (module text): dict {part: (2, 2) L_cb} with the current
        along c per unit (-d_bT), local; parts 'drude' (the 1/lambda term), 'intrinsic', 'side_jump', 'adist',
        'skew', 'coherence', and 'total0' (their tau^0 sum).  drive='electric': response to a uniform force F_b
        (current per unit F_b; source -F.D_k N0, 'adist' from the field-corrected collision integral
        J_E[N0] of BornCollisions.field_correction instead of J1; observable 'number')."""
        b = self.b
        P, d = b.P, b.d
        jt = b.current_vertices(observable)
        Dp, Op = np.flatnonzero(self.isD), np.flatnonzero(self.isO)
        J = self.J0
        JDD, JDO, JOD = J[np.ix_(Dp, Dp)], J[np.ix_(Dp, Op)], J[np.ix_(Op, Dp)]
        Ginv = 1.0 / self.Delta[Op]
        UD = self.U[Dp]
        nc = UD.shape[1]
        Bm = np.zeros((len(Dp) + nc, len(Dp) + nc), complex)
        Bm[:len(Dp), :len(Dp)] = JDD
        Bm[:len(Dp), len(Dp):] = UD
        Bm[len(Dp):, :len(Dp)] = self._weighted(self.U)[Dp].T
        lu = sla.lu_factor(Bm)

        def jinv(x):
            return sla.lu_solve(lu, np.concatenate([x, np.zeros(nc)]))[:len(Dp)]

        electric = drive == "electric"
        if electric:
            N0 = b.N0_at(b.k, T)
        else:
            d1, _ = b.dT_N0(T)
        J4DD = self.J04[np.ix_(Dp, Dp)] if self.J04 is not None else None
        parts = {k: np.zeros((2, 2)) for k in ("drude", "intrinsic", "side_jump", "adist", "skew", "skew4ab",
                                               "coherence")}
        for bb in (0, 1):
            gv = np.eye(2)[bb]
            if electric:
                dN = b.covariant_dk(N0, gv, b.dN0(T, gv))
                b0 = b.to_qp(-dN).reshape(-1)
                b1 = b.to_qp(self.coll.field_correction_equilibrium(T, gv, je_principal, fermi_surface)).reshape(-1) if shift else \
                    np.zeros(self.n, complex)
            else:
                b0 = b.to_qp(b.drift(d1, gv)).reshape(-1)
                b1 = b.to_qp(self.coll.J1(d1, gv)).reshape(-1) if shift else np.zeros(self.n, complex)
            rD = -jinv(b0[Dp])
            pieces = {"drude": (Dp, rD), "intrinsic": (Op, Ginv * b0[Op]),
                      "side_jump": (Op, Ginv * (JOD @ rD)), "adist": (Dp, -jinv(b1[Dp])),
                      "skew": (Dp, -jinv(JDO @ (Ginv * (JOD @ rD)))),
                      "coherence": (Dp, -jinv(JDO @ (Ginv * b0[Op]))),
                      "skew4ab": (Dp, -jinv(J4DD @ rD) if J4DD is not None else np.zeros(len(Dp)))}
            for key, (pos, vals) in pieces.items():
                X = np.zeros(self.n, complex)
                X[pos] = vals
                cur = np.real(b.current(jt, X.reshape(P, d, d)))
                parts[key][:, bb] = cur if electric else -cur                  # per unit F_b / (-d_bT)
        parts["total0"] = sum(parts[k] for k in ("intrinsic", "side_jump", "adist", "skew", "skew4ab", "coherence"))
        return parts


    # ---- second order in a uniform force (electric field)
    def run_electric(self, T, variants=("rta", "full"), observable="number", sea=True, energy_modes=None,
                     workers=None):
        """Laurent coefficients (powers of the disorder, as run) of the first- and second-order currents in a uniform
        force F (F = q E; potential -F.r) with the Born collision integral and its field correction J_E (R. B.
        Atencia, D. Xiao and D. Culcer, PRB 108, L201115 (2023), Eqs. (1)-(3)):
            (i[K,.] - z J) rho1 = -F.D_k N0 + z J_E[N0],      (i[K,.] - z J) rho2 = -F.D_k rho1 + z J_E[rho1].
        J_E enters the variants 'shift', 'full' and 'nofeed' (it is the coordinate shift of the electric drive: the
        anomalous distribution), not 'rta', 'boltzmann', 'coherent'.  The second-order collision term J_E2[N0]
        (second order in F, a Fermi-sea correction in Atencia et al.) is not included.  sea=False removes the
        interband part of the first-order drift source (the intrinsic Fermi-sea coherence, which on a k window, e.g.
        a polar annulus around the Fermi surface, is truncated): every remaining term is then a Fermi-surface term,
        except the J_E[N0] populations away from the Fermi level.  On a single Dirac cone near the Fermi surface they
        nearly cancel the intrinsic Hall current.  In the stationary Born form (default) the Fermi-sea J_E[N0] is
        kept and cancels the intrinsic coherence fed back by J_0 (a band insulator keeps its clean first-order Hall
        conductivity); at second order the insulator still leaves a tau^0 current
        (test_insulator_fermi_sea_terms_cancel, strict xfail).  Needs Bands.deriv at second order.  Returns {variant: dict(first={m: (2, 2)} current
        along c per unit F_b, second={m: (2, 2, 2)} with j_c = sum_ab X[c, a, b] F_a F_b, symmetric in a, b)},
        m = -2, -1, 0; currents of the observable's charge (number: the particle current, multiply by q).
        Every solve is orthogonal to the energy distributions of the conserving sets (energy_modes(); energy_modes=0:
        only the particle numbers, as run).  workers: processes for the points of the Cauchy circle (as run)."""
        b = self.b
        P, d = b.P, b.d
        jt = b.current_vertices(observable)
        N0 = b.N0_at(b.k, T)
        keys = list(DIRS)
        src = {}
        for key in keys:
            F = DIRS[key]
            dN = b.covariant_dk(N0, F, b.dN0(T, F))
            s0 = b.to_qp(-dN)
            if not sea:
                s0 = s0 * np.eye(d)[None]
            src[key] = (s0.reshape(-1),
                        b.to_qp(self.coll.field_correction_equilibrium(T, F, **self._fs_kw(sea))).reshape(-1))
        UE = self.U if energy_modes == 0 else self.energy_modes(energy_modes)
        zs = self._zs()
        M = len(zs)
        out = {}
        for v in variants:
            je = 1.0 if v in ("shift", "full", "nofeed") else 0.0
            acc1 = {mm: np.zeros((3, 2), complex) for mm in (-2, -1, 0)}
            acc2 = {mm: np.zeros((3, 2), complex) for mm in (-2, -1, 0)}
            def one_z(z):
                fac = self._factor(z, v, UE)
                rows = []
                for key in keys:
                    F = DIRS[key]
                    s0, sE = src[key]
                    r1 = self._solve(fac, (s0 + z * je * sE).reshape(P, d, d))
                    r1p = b.from_qp(r1)
                    dr1 = b.covariant_dk(r1p, F)
                    rhs2 = b.to_qp(-dr1)
                    if je:
                        rhs2 = rhs2 + z * b.to_qp(self.coll.field_correction(r1p, F, dr1))
                    r2 = self._solve(fac, rhs2)
                    rows.append((b.current(jt, r1), b.current(jt, r2)))
                return rows

            for z, rows in zip(zs, parallel.pmap(one_z, list(zs), workers=self._z_workers(workers))):
                w = {mm: z ** (-mm) / M for mm in (-2, -1, 0)}
                for ik, (c1, c2) in enumerate(rows):
                    for mm in (-2, -1, 0):
                        acc1[mm][ik] += c1 * w[mm]
                        acc2[mm][ik] += c2 * w[mm]
            first = {mm: np.real(acc1[mm][:2].T) for mm in (-2, -1, 0)}
            second = {}
            for mm in (-2, -1, 0):
                cx, cy, cs = (np.real(acc2[mm][i]) for i in range(3))
                cxy = 0.5 * (cs - cx - cy)
                second[mm] = np.array([[[cx[c], cxy[c]], [cxy[c], cy[c]]] for c in (0, 1)])
            out[v] = dict(first=first, second=second)
        return out


# ====================================================================== magnetization of a band-diagonal distribution
def magnetization_curl(g, T, observable, Lam):
    """Correction -(eps_cb G'_a + eps_ca G'_b)/2 to a second-order coefficient from the curl of the equilibrium
    magnetization formula (responses.magnetization) evaluated on the band-diagonal distribution rho_n(k) ->
    Lambda_a(k, n) d_T rho (per unit -d_aT): responses.drude_magnetization_dT with tau v_a replaced by Lambda_a
    (2, N1, N2, d).  Lambda = tau v gives tau1_magnetization_tensor exactly."""
    L, Om, _ = RS.geometry(g)
    Lm, Ln = L[..., :, None], L[..., None, :]
    q = 1.0
    if observable != "heat":
        q = RS._band_charges(g, observable)
    w = 0.25 * (Ln ** 2 - Lm ** 2) if observable == "heat" else 0.5 * (q[..., None, :] if np.ndim(q) else q) * (Ln - Lm)
    m = np.sum(w * Om, -1)
    Omu = np.sum(Om, -1)
    s, d2rho, d2I0, d2I1 = STAT.band_integrals(g.stats, L, T, order=2)
    integ = s * d2I1 if observable == "heat" else q * d2I0
    dG = np.zeros(2)
    for a in (0, 1):
        v = Lam[a]
        dG[a] = float(np.sum(s * v * d2rho * m - Omu * v * integ)) * g.meas * g.cell_area * g.nambu
    eps = np.array([[0.0, 1.0], [-1.0, 0.0]])
    out = np.zeros((2, 2, 2))
    for c, a, b in itertools.product((0, 1), repeat=3):
        out[c, a, b] = -0.5 * (eps[c, b] * dG[a] + eps[c, a] * dG[b])
    return out


class PolarDerivative:
    """F . d_k X on the polar grid of polar_grid(k_lo, k_hi, n_r, n_phi) (flat index r * n_phi + phi): radial
    derivative by second-order finite differences (one-sided at the edges: X must be negligible there, as a
    Fermi-surface quantity on an annulus around the Fermi surface), angular derivative spectral (FFT);
    d_x = cos(phi) d_r - sin(phi) d_phi / r, d_y = sin(phi) d_r + cos(phi) d_phi / r.  Use as Bands.deriv."""

    def __init__(self, k_lo, k_hi, n_r, n_phi):
        self.n_r, self.n_phi = int(n_r), int(n_phi)
        self.dr = (k_hi - k_lo) / n_r
        self.r = k_lo + (np.arange(n_r) + 0.5) * self.dr
        self.phi = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
        self.q = 1j * np.fft.fftfreq(self.n_phi, 1.0 / self.n_phi)
        if self.n_phi % 2 == 0:
            self.q[self.n_phi // 2] = 0.0                       # Nyquist mode: no derivative (real symmetric)

    def __call__(self, X, F):
        X = np.asarray(X)
        sh = X.shape
        Y = X.reshape((self.n_r, self.n_phi) + sh[1:])
        dr = np.gradient(Y, self.dr, axis=0)
        dp = np.fft.ifft(self.q.reshape((1, -1) + (1,) * (Y.ndim - 2)) * np.fft.fft(Y, axis=1), axis=1)
        if not np.iscomplexobj(Y):
            dp = dp.real
        ex = (1,) * (Y.ndim - 2)
        c, s = np.cos(self.phi).reshape((1, -1) + ex), np.sin(self.phi).reshape((1, -1) + ex)
        ir = (1.0 / self.r).reshape((-1, 1) + ex)
        out = F[0] * (c * dr - s * ir * dp) + F[1] * (s * dr + c * ir * dp)
        return out.reshape(sh)


def polar_grid(k_lo, k_hi, n_r, n_phi, center=(0.0, 0.0)):
    """k points and weights (k dk dphi / (2 pi)^2) of a polar grid (midpoint rule) for continuum models."""
    r = k_lo + (np.arange(n_r) + 0.5) * (k_hi - k_lo) / n_r
    ph = 2 * np.pi * (np.arange(n_phi) + 0.5) / n_phi
    R, PH = np.meshgrid(r, ph, indexing="ij")
    k = np.c_[(R * np.cos(PH)).ravel(), (R * np.sin(PH)).ravel()] + np.asarray(center, float)
    w = (R * (k_hi - k_lo) / n_r * 2 * np.pi / n_phi).ravel() / (2 * np.pi) ** 2
    return k, w
