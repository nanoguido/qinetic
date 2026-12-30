"""
Real-time kinetics: the time-dependent (linearized and nonlinear) Boltzmann equation on the collision operators of
the package, the coherent linear dynamics of the density matrix behind ac_response, temperature models of pump-probe
experiments (two-, three-temperature and the microscopic three-temperature model) and the optical Bloch dynamics of
a two- (or more-) band crystal in a light pulse (shift and injection currents in real time).

Units: hbar = k_B = 1; energies in the model unit, times in its inverse, lengths in the lattice unit.

1. LINEARIZED BOLTZMANN EQUATION IN REAL TIME (LinearBoltzmann)
----------------------------------------------------------------
Every linearized collision operator of the package has the symmetric form
        W d(phi)/dt = - C phi + b F(t),       C = C^T >= 0 (positive semidefinite),   W = diag(w) > 0,
with phi the deviation variable of the distribution and W its thermal measure:
  * lifetimes.Lifetimes: psi with g = (-df0/dE) psi; W = s = m (-df0/dE) (m alone for elastic channels without T),
    C = s C_life (symmetrized), source b = s X v_b for a force F_b (X the conjugate charge), current o = s Q v_a;
  * interspecies.Interspecies: delta n = w phi, w = f0 (1 + s f0), C = sum_p P e e^T (+ diag(w/tau) intrinsic);
    source b = w Q v / T, current o = w Q v / (N A_c) (coupled_response);
  * phonon_scattering.collision_matrix: W = m n0 (n0 + 1), C = Sigma.
The generalized symmetric eigenproblem C u = lambda W u gives the relaxation modes, W-orthonormal, with rates
lambda >= 0 (P. Resibois and M. De Leener, "Classical Kinetic Theory of Fluids" (1977), Ch. 3; J. M. Ziman, "Electrons
and Phonons" (1960), Ch. 7).  The zero modes are the conserved quantities of the collisions (particle number of
number-conserving processes, crystal momentum of normal processes, energy on shell, S^z), and
        phi(t) = sum_j u_j e^{-lambda_j t} (u_j^T W phi(0))                      (free relaxation),
        phi(t) = sum_j u_j (u_j^T b) [K_j * F](t)                               (driven, K_j(t) = e^{-lambda_j t} theta(t)),
with closed forms for delta, step and Gaussian drives.  Entropy: the second-order entropy deficit
Delta S = -(1/2T) phi^T W phi <= 0 and its production dS/dt = (1/T) phi^T C phi >= 0 (H theorem; T = 1 in the
variable psi of the Lifetimes, which already carries 1/T).  The Fourier transform of the impulse response,
X(omega) = int X(t) e^{i omega t} dt (the e^{-i omega t} convention of ac_response), is
        chi(omega) = o^T (C - i omega W)^{-1} b = sum_j (o.u_j)(u_j.b) / (lambda_j - i omega),
which at omega -> 0 is the DC solution of the Boltzmann equation (Lifetimes.conductivity, coupled_response,
phonon_scattering.thermal_conductivity) and, for a single rate C = W / tau, the Drude part of ac_response.linear_ac.
Large operators (mode 'krylov', automatic from engines.linalg.SPARSE_MIN active modes): no eigenvectors are formed.
With A = W^-1/2 C W^-1/2 (sparse) and y = W^1/2 phi, free relaxation is y(t) = e^{-A t} y(0) and the step response
the first block of exp(-t [[A, -b~], [0, 0]]) (0, 1)^T, b~ = W^-1/2 b, both by the action of the matrix
exponential (A. H. Al-Mohy and N. J. Higham, SIAM J. Sci. Comput. 33, 488 (2011)); chi(omega) is one sparse complex
solve per frequency and the DC limit a preconditioned conjugate-gradient solve (engines.linalg).  The spectrum
(rates, zero_modes, Gaussian drives) is then computed on demand by the dense eigen-decomposition.
Operators too large to store (mode 'matrix_free'): C is only applied, C X on the fly (engines.matrix_free:
OperatorForm, e.g. lifetimes_form of a Lifetimes or the structured Callaway operator of phonon_scattering).  The same
algorithms run on the operator: the exponential actions by expm_multiply on a LinearOperator with the exact trace
(matrix_free.expm_action_operator), chi(omega) by Jacobi-preconditioned GMRES on (C - i omega W) and the DC limit by
Jacobi-preconditioned block conjugate gradients (matrix_free.MatrixFreeSolver), all to relative residual ~1e-13:
results equal the sparse path to round-off (tests/test_time_dependent_matrix_free.py).  An exact zero mode that
overlaps the source makes the DC solve stall: inf is returned, as in the other modes.

2. COHERENT LINEAR DYNAMICS OF THE DENSITY MATRIX (CoherentResponse)
---------------------------------------------------------------------
In the eigenbasis of K = eta H of a kinetic.QKTGrid the linearized Liouville equation of ac_response is diagonal:
every column pair e = (q, p) evolves as dy_e/dt = -(i L_qp + Gamma_qp) y_e + F(t), and the current is
J_a(t) = c sum_e j~^a_pq S~^b_qp y_e(t) (ac_response.poles).  CoherentResponse integrates it in real time for any
sampled field F_b(t) (exact exponential integrator for a piecewise-linear field); the Fourier transform of the
current over that of the field is ac_response.linear_ac(...)['sigma'] (Drude and interband, Hall part included).

3. NONLINEAR BOLTZMANN EQUATION (NonlinearBoltzmann)
----------------------------------------------------
Occupations n_l of all modes (several species concatenated; per-mode statistics s = +1 Bose, -1 Fermi; frozen modes
act as baths).  Terms:
  * Processes "in -> out" with symmetric golden-rule rate Gamma (the same for the reverse process):
        F = Gamma [ prod_in n prod_out (1 + s n) - prod_out n prod_in (1 + s n) ],   dn_in -= F, dn_out += F,
    built from interspecies.Interspecies (A + B -> A', and A + A <-> B for Bogoliubov carriers; Ziman Ch. 7,
    Allen PRB 17, 3725 (1978)) and from the four-magnon Born processes of a ferromagnet (channels.FourMagnonChannel,
    {1, 2} <-> {3, 4}).  Collinear antiferromagnets (afm_four_magnon_processes, AntiferromagnetQuartic): every
    physical 2-2 ({1, 2} <-> {3, 4}) and 1-3 ({1} <-> {2, 3, 4}) process once, Gamma = 2 pi |M|^2 g_sigma(dE) /
    (N^2 n_in! n_out!); the 2-2 processes conserve N_alpha and N_beta, the 1-3 processes only S^z = N_beta - N_alpha
    (alpha <-> alpha alpha beta).  Phonons (three_phonon_processes, phonon_scattering.ThreePhononTriples): a <-> b + c
    with Gamma = A_abc / 2 per ordered triple; normal processes conserve the crystal momentum sum n q exactly.
    linearized_operator gives C = sum_p sqrt(A_p B_p) e_p e_p^T: at a stationary state (balance_T = T) it equals
    AntiferromagnetQuartic.process_matrix and n0 (n0 + 1) ThreePhononTriples.matrix(T) (W dphi/dt = -C phi,
    delta n = W phi, W = n (1 + s n)).  End states are generalized Gibbs states (gibbs_fit, gibbs_occupation)
        n = 1 / (exp((E - sum_c mu_c Q_c) / T) - s)
    with the conserved charges Q: (N_alpha, N_beta) after 2-2 scattering, S^z with 1-3 processes, the crystal momentum
    after normal phonon processes (drifting Planck distribution, u the drift velocity; J. Callaway, Phys. Rev. 113, 1046
    (1959); R. A. Guyer and J. A. Krumhansl, Phys. Rev. 148, 766 (1966)).  Linear invariants (numbers, S^z, momentum
    of normal processes) are conserved by the ODE integrators to round-off.  Each term produces entropy
    sigma = sum_p F ln(A/B) >= 0 (Boltzmann's H theorem; the frozen bath modes included).
  * BathRelaxation: dn/dt = -r (n - n_eq(E, T_bath)), e.g. Gilbert damping r = 2 alpha E (lifetimes.GilbertDamping):
    it relaxes the particle number (magnon chemical potential).
  * Thermalizer: relaxation-time approximation towards the Fermi or Bose distribution with the same energy (and the
    same particle number when conserved), T* and mu* found at every step: the fast electron-electron (or
    phonon-phonon) thermalization of the two-temperature model (B. Y. Mueller and B. Rethfeld, PRB 87, 035139 (2013)).
Conservation laws: particle number of number-conserving processes and crystal momentum of normal processes are exact;
energy is conserved up to the Gaussian width of the energy delta function (the golden-rule processes of the grid are
kept within a few sigma of the energy shell): check the drift (energy()) against the physics of interest.
thermal_fit gives (T, mu) of the equilibrium with a given particle number and energy: the end point of a
number-conserving relaxation (a magnon chemical potential, Demokritov et al., Nature 443, 430 (2006); Cornelissen,
Peters and van Wees, PRB 94, 014412 (2016)).

4. TEMPERATURE MODELS OF PUMP-PROBE EXPERIMENTS
------------------------------------------------
two_temperature (Anisimov, Kapeliovich and Perel'man, Sov. Phys. JETP 39, 375 (1974)):
        C_e dT_e/dt = -P(T_e, T_l) + S(t),     C_l dT_l/dt = P(T_e, T_l),     P = G (T_e - T_l) or a callable.
Electron-phonon coupling (P. B. Allen, PRL 59, 1460 (1987); M. I. Kaganov, I. M. Lifshitz and L. V. Tanatarov,
Sov. Phys. JETP 4, 173 (1957)), for a Fermi surface with constant density of states N_F (per spin channel of the
model), alpha^2 F(Omega) the Eliashberg function:
        P(T_e, T_l) = 2 pi N_F int dOmega alpha^2F(Omega) Omega^2 [n(Omega, T_e) - n(Omega, T_l)],
        G = pi N_F lambda<omega^2> (T >> Omega),   lambda<omega^2> = 2 int dOmega alpha^2F(Omega) Omega,
and with the Sommerfeld C_e = (pi^2/3) N_F T_e Allen's rate dT_e/dt = -(3 lambda<omega^2> / (pi T_e)) (T_e - T_l).
The microscopic version takes the electron-phonon processes of an interspecies.Interspecies: linear coupling
G = sum_p P_p omega_p^2 / T^2 (per cell: / N; the energy flow of the linearized operator with phi = E dT / T^2), the
power interspecies_power(T_e, T_l) of thermal distributions, and the full nonlinear dynamics (NonlinearBoltzmann with
thermalizers).
three_temperature (E. Beaurepaire, J.-C. Merle, A. Daunois and J.-Y. Bigot, PRL 76, 4250 (1996)): electrons, spins,
lattice with couplings G_el, G_es, G_sl.
m3tm (B. Koopmans et al., Nat. Mater. 9, 259 (2010)): two-temperature model plus the magnetization (S = 1/2)
        dm/dt = R m (T_l / T_C) [1 - m coth(m T_C / T_e)],
whose fixed point is the Weiss mean field m = tanh(m T_C / T) (weiss_magnetization) at T_e = T.

5. OPTICAL BLOCH DYNAMICS IN A LIGHT PULSE (optical_bloch)
-----------------------------------------------------------
Independent k points of a tight-binding photogalvanic.BlochTable in the velocity gauge (Peierls substitution, exact
for the tight-binding model with a position operator diagonal in the orbitals, the convention of photogalvanic):
        i d rho_k/dt = [H(k - q A(t)), rho_k] - i gamma (rho_k - sum_N P_N rho_k P_N),     E = -dA/dt,
P_N the projectors on the energy multiplets of H(k - q A(t)) (dephasing of the interband coherences at rate gamma; the
populations are not relaxed), J^a = q int[dk] Tr[rho_k d_a H(k - q A)].  Exponential midpoint (second-order Magnus)
steps.  For a pulse E(t) = E0 e^{-t^2/2tau^2} [e^{-i w t} + c.c.] (the field convention of photogalvanic) the second
order (from runs at +E0 and -E0) gives, by Fermi's golden rule with the pulse spectrum,
        injection : J^a(t -> inf) = eta^{abb}(w) |E0|^2 sqrt(pi) tau,
        shift     : int J^a dt   = 2 sigma^{abb}(w) |E0|^2 sqrt(pi) tau,
with the delta functions of eta and sigma replaced by normalized Gaussians of width 1/(sqrt(2) tau)
(photogalvanic.injection_current / shift_current with broadening = 1/(sqrt 2 tau), kind 'gaussian'): Sipe and
Shkrebtii, PRB 61, 5337 (2000).  The free evolution after the pulse is integrated analytically (Abel limit for
gamma = 0).
"""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp, trapezoid
from scipy.special import erfc, erfcx

from . import linalg as LA

from .statistics import bose, fermi


# ====================================================================== drives
def gaussian_pulse(t, t0=0.0, width=1.0):
    """Unit-area Gaussian exp(-(t - t0)^2 / 2 width^2) / (sqrt(2 pi) width)."""
    x = (np.asarray(t, float) - t0) / width
    return np.exp(-0.5 * x ** 2) / (np.sqrt(2 * np.pi) * width)


def step_drive(t, t0=0.0):
    """theta(t - t0)."""
    return (np.asarray(t, float) >= t0).astype(float)


def _gauss_conv(lam, x, w):
    """int ds e^{-lam (x - s)} theta(x - s) g(s), g the unit Gaussian of width w at 0 (lam >= 0, real)."""
    z = (lam * w ** 2 - x) / (np.sqrt(2) * w)
    with np.errstate(over="ignore", invalid="ignore"):
        a = 0.5 * np.exp(-0.5 * (x / w) ** 2) * erfcx(np.where(z >= 0, z, 0.0))
        b = 0.5 * np.exp(np.minimum(-lam * x + 0.5 * (lam * w) ** 2, 700.0)) * erfc(np.where(z < 0, z, 0.0))
    return np.where(z >= 0, a, b)


def drive_kernel(lam, t, drive="delta", t0=0.0, width=None):
    """[K * F](t) for every rate lam (real, >= 0), shape (len(t), len(lam)):
        'delta'   : F = delta(t - t0)          ->  e^{-lam (t - t0)} theta(t - t0)
        'step'    : F = theta(t - t0)          ->  (1 - e^{-lam (t - t0)}) / lam   (t - t0 for lam = 0)
        'gaussian': F = gaussian_pulse(t, t0, width) (unit area)."""
    lam = np.asarray(lam, float)[None, :]
    x = np.asarray(t, float)[:, None] - t0
    if drive == "delta":
        return np.where(x >= 0, np.exp(-lam * np.maximum(x, 0.0)), 0.0)
    if drive == "step":
        xp = np.maximum(x, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(lam > 0, -np.expm1(-lam * xp) / np.where(lam > 0, lam, 1.0), xp)
        return np.where(x >= 0, k, 0.0)
    if drive == "gaussian":
        if not width:
            raise ValueError("gaussian drive: give the width")
        return _gauss_conv(lam, x, float(width))
    raise ValueError("drive must be 'delta', 'step' or 'gaussian'")


def _etd_coefficients(z, h):
    """a_{n+1} = e a_n + c0 f_n + c1 f_{n+1}: exact for da/dt = -z a + f with f linear on the step h."""
    x = np.asarray(z) * h
    small = np.abs(x) < 1e-2
    xs = np.where(small, 1.0, x)
    e = np.exp(-x)
    phi1 = np.where(small, 1 - x / 2 + x ** 2 / 6 - x ** 3 / 24 + x ** 4 / 120, -np.expm1(-xs) / xs)
    psi = np.where(small, 0.5 - x / 6 + x ** 2 / 24 - x ** 3 / 120 + x ** 4 / 720, (xs - 1 + np.exp(-xs)) / xs ** 2)
    return e, h * (phi1 - psi), h * psi


def fourier(t, x, omegas):
    """X(omega) = int x(t) e^{i omega t} dt (trapezoid; x (nt, ...))."""
    t = np.asarray(t, float)
    ph = np.exp(1j * np.outer(np.atleast_1d(omegas), t))                     # (n_w, nt)
    wts = np.full(len(t), t[1] - t[0]) if len(t) > 1 else np.ones(1)
    wts[0] *= 0.5
    wts[-1] *= 0.5
    x = np.asarray(x)
    return np.tensordot(ph * wts[None, :], x, axes=(1, 0))


# ====================================================================== 1. linearized Boltzmann equation
class LinearBoltzmann:
    """W dphi/dt = -C phi + b F(t) (module text, section 1).
        C : symmetric positive semidefinite operator (P, P) (dense or sparse), W : (P,) the thermal measure.
    Modes with W <= w_floor * max(W) (no thermal weight) are pinned at phi = 0 (active mask).  Vectors given to the
    methods have the full length P.
    mode: 'eigen' (dense eigen-decomposition, the default for small operators), 'krylov' (sparse; module text),
    'matrix_free' (C a LinearOperator with diagonal(), e.g. matrix_free.OperatorForm; module text) or 'auto' (krylov
    from linalg.SPARSE_MIN active modes on; matrix_free when C is a LinearOperator).
    solver_rtol: relative residual of the matrix-free GMRES / CG solves."""

    def __init__(self, C, W, tol=1e-9, w_floor=1e-14, name="linear Boltzmann", mode="auto", solver_rtol=1e-13):
        W = np.asarray(W, float)
        self.P, self.name = len(W), name
        act = W > w_floor * max(float(np.max(W)), 1e-300)
        self.active = np.flatnonzero(act)
        if mode not in ("auto", "eigen", "krylov", "matrix_free"):
            raise ValueError("mode must be 'auto', 'eigen', 'krylov' or 'matrix_free'")
        is_op = isinstance(C, spla.LinearOperator) and not sp.issparse(C)
        if mode == "auto" and is_op:
            mode = "matrix_free"
        self.mode = mode if mode != "auto" else ("krylov" if LA.want_sparse(len(self.active)) else "eigen")
        Wa = W[self.active]
        self.W, self.tol = Wa, tol
        self._sq = np.sqrt(Wa)
        self._eig = None
        self.solver_rtol = float(solver_rtol)
        if self.mode == "matrix_free":
            from . import matrix_free as MF
            if not is_op:
                Cs = sp.csr_matrix(C) if not sp.issparse(C) else C.tocsr()
                Cs = LA.symmetrize(Cs)
                C = MF.OperatorForm(lambda X: Cs @ X, Cs.diagonal())
            self.C = C.submatrix(self.active) if hasattr(C, "submatrix") else \
                MF.OperatorForm(lambda X: C.matmat(X), np.asarray(C.diagonal())).submatrix(self.active)
            self._A = self.C.scaled(1.0 / self._sq, 1.0 / self._sq)
            return
        if is_op:
            C = C.toarray() if hasattr(C, "toarray") else C.matmat(np.eye(self.P))
        if self.mode == "krylov":
            Ca = LA.symmetrize(LA.submatrix(sp.csr_matrix(C), self.active))
            self.C = Ca
            self._A = LA.scale(Ca, 1.0 / self._sq, 1.0 / self._sq)
            return
        C = C.toarray() if sp.issparse(C) else np.asarray(C, float)
        Ca = C[np.ix_(self.active, self.active)]
        self.C = 0.5 * (Ca + Ca.T)
        self._eigen()

    def _eigen(self):
        """Dense eigen-decomposition (the spectrum: rates, V, zero); on demand in mode 'krylov'."""
        if self._eig is None:
            sq = self._sq
            Ca = self.C.toarray() if (sp.issparse(self.C) or self.mode == "matrix_free") else self.C
            if self.mode == "matrix_free":
                Ca = 0.5 * (Ca + Ca.T)
            lam, U = np.linalg.eigh(Ca / sq[:, None] / sq[None, :])
            scale = max(float(np.max(np.abs(lam))), 1e-300)
            rates = np.where(lam > self.tol * scale, lam, 0.0)
            self._eig = (lam, rates, rates == 0.0, U / sq[:, None])            # V: W-orthonormal, V^T W V = 1
        return self._eig

    @property
    def raw_rates(self):
        """Eigenvalues before clipping (PSD check: >= -tol scale)."""
        return self._eigen()[0]

    @property
    def rates(self):
        return self._eigen()[1]

    @property
    def zero(self):
        return self._eigen()[2]

    @property
    def V(self):
        return self._eigen()[3]

    # ---------------------------------------------------------------- construction from the package's operators
    @classmethod
    def from_lifetimes(cls, life, **kw):
        """psi variable of lifetimes.Lifetimes: W = m (-df0/dE) (m without T), C = W C_life."""
        st = life.states
        s = st.m if life.T is None else st.m * st.weights(life.T)
        mode = kw.get("mode", "auto")
        if mode == "matrix_free":                          # (s C + C^T s)/2 applied, never stored
            from . import matrix_free as MF
            F, s = MF.lifetimes_form(life)
            return cls(F, s, **kw)
        if mode == "krylov" or (mode == "auto" and LA.want_sparse(st.P)):
            return cls(LA.scale(life.sparse_operator(), left=s), s, **kw)
        return cls(s[:, None] * np.asarray(life.operator(), float), s, **kw)

    @staticmethod
    def lifetimes_vectors(life, observable="charge", T=None):
        """(b, o) of shape (2, P): source b_a = s X v_a of a force along a, current o_a = s Q v_a (per unit area);
        chi_ab(omega) = ac(o[a], b[b], omega) is the AC Boltzmann tensor, its omega -> 0 limit
        Lifetimes.conductivity(T, observable)."""
        st = life.states
        T = life.T if T is None else T
        s = st.m * st.weights(T)
        Q, X = st.charges(observable, T)
        return (s * X)[None, :] * st.v.T, (s * Q)[None, :] * st.v.T

    @classmethod
    def from_interspecies(cls, coll, T, tau_A=np.inf, tau_B=np.inf, equilibrium_B=False, **kw):
        """delta n = w phi of an interspecies.Interspecies at T: C = coll.operator(T) + diag(w / tau) (intrinsic
        relaxation, np.inf: none); equilibrium_B pins the boson modes (W = 0 there)."""
        w = coll.weights(T)
        nA = coll.nA
        rA = np.broadcast_to(1.0 / np.asarray(tau_A, float), (nA,))
        rB = np.broadcast_to(1.0 / np.asarray(tau_B, float), (coll.nB,))
        C = coll.operator(T) + sp.diags(w * np.r_[rA, rB])
        W = w.copy()
        if equilibrium_B:
            W[nA:] = 0.0
        return cls(C, W, **kw)

    @staticmethod
    def interspecies_vectors(coll, T, charges):
        """{name: (b (2, P), o (2, P))}: source of the force conjugate to the charge (b = w Q v / T) and current
        o = w Q v / (N A_c), as interspecies.coupled_response."""
        w = coll.weights(T)
        v = coll.velocities()
        norm = coll.A.Nk * coll.A.cell_area
        out = {}
        for name, Q in charges.items():
            Q = np.asarray(Q, float)
            out[name] = ((w * Q / T)[None, :] * v.T, (w * Q / norm)[None, :] * v.T)
        return out

    @classmethod
    def from_phonons(cls, states, channels, T, method="full", **kw):
        """Phonons (phonon_scattering): W = m n0 (n0 + 1), C = collision_matrix(states, channels, T, method).
        mode 'matrix_free': 'callaway' and 'rta' as the structured CallawayOperator (O(P) memory); 'full' applies its CSR
        matrix."""
        from .phonon_scattering import collision_matrix
        w = states.m * T * _minus_dn(states.E, T)
        mode = kw.get("mode", "auto")
        if mode == "matrix_free" and method in ("callaway", "rta"):         # diagonal + rank-2, never dense
            return cls(collision_matrix(states, channels, T, method, structured=True).linear_operator(), w, **kw)
        sparse = method != "callaway" and (mode in ("krylov", "matrix_free") or (mode == "auto" and LA.want_sparse(states.P)))
        return cls(collision_matrix(states, channels, T, method, sparse=sparse), w, **kw)

    @staticmethod
    def phonon_heat_vectors(states, T):
        """(b, o) (2, P) of the thermal drive -grad T of phonons in the variable psi of phonon_scattering:
        b = m n0(n0+1) (E/T) v, o = m (n0(n0+1)/T) E v; ac(o, b, 0) = thermal_conductivity(..., 'full')."""
        w = T * _minus_dn(states.E, T)
        return (states.m * w * states.E / T)[None, :] * states.v.T, \
            (states.m * w / T * states.E)[None, :] * states.v.T

    # ---------------------------------------------------------------- helpers
    def _a(self, x):
        x = np.asarray(x, float)
        return x[..., self.active]

    def _full(self, y):
        out = np.zeros(y.shape[:-1] + (self.P,), dtype=y.dtype)
        out[..., self.active] = y
        return out

    # ---------------------------------------------------------------- spectrum
    def zero_modes(self):
        """Conserved quantities: the W-orthonormal zero modes (P, n0) (columns)."""
        return self._full(self.V[:, self.zero].T).T

    def n_zero_modes(self):
        return int(np.sum(self.zero))

    def is_conserved(self, x, rtol=1e-8):
        """|C x| <= rtol |C| |x| W-weighted: x (P,) is a collision invariant."""
        xa = self._a(x)
        r = self.C @ xa
        cmax = float(np.max(np.abs(self.C.diagonal()))) if self.mode == "matrix_free" else LA.abs_max(self.C)
        return float(np.max(np.abs(r))) <= rtol * cmax * float(np.max(np.abs(xa)))

    def relaxation_rate(self, x):
        """Rayleigh quotient <x, C x> / <x, W x>: the decay rate of the pattern x (exact for an eigenmode; first-order
        degenerate perturbation theory for a slow mode, e.g. the chemical potential of a nearly conserved number)."""
        xa = self._a(x)
        return float(xa @ (self.C @ xa) / (xa @ (self.W * xa)))

    def projected_rates(self, X):
        """Rates of the slow subspace spanned by the columns of X (P, n): eigenvalues of <X, C X> y = lambda
        <X, W X> y (first-order degenerate perturbation theory when the patterns X are nearly conserved, e.g. number
        and energy of fast number- and energy-conserving collisions with a weak relaxing channel)."""
        Xa = self._a(np.asarray(X, float).T).T
        return np.sort(sla.eigh(Xa.T @ (self.C @ Xa), Xa.T @ (self.W[:, None] * Xa), eigvals_only=True))

    # ---------------------------------------------------------------- time evolution
    def _krylov_drive(self, b, t, drive, t0):
        """y(t) = W^1/2 phi(t) of a delta or step drive by the action of the exponential (mode 'krylov')."""
        t = np.asarray(t, float)
        bt = self._a(b) / self._sq
        out = np.zeros((len(t), len(bt)))
        after = t >= t0
        if not np.any(after):
            return out
        x = t[after] - t0
        mf = self.mode == "matrix_free"
        if mf:
            from . import matrix_free as MF
        if drive == "delta":
            out[after] = MF.expm_action_operator(self._A, bt, x) if mf else LA.expm_action(self._A, bt, x)
        elif drive == "step":
            n = len(bt)
            e = np.zeros(n + 1)
            e[-1] = 1.0
            if mf:                                       # [[A, -b~], [0, 0]] and its transpose, applied
                A = self._A

                def mm(X):
                    return np.vstack([A @ X[:n] - bt[:, None] * X[n:], np.zeros((1, X.shape[1]))])

                def rmm(X):
                    return np.vstack([A @ X[:n], -(bt @ X[:n])[None, :]])
                aug = MF.OperatorForm(mm, np.r_[A.diagonal(), 0.0], rmm)
                out[after] = MF.expm_action_operator(aug, e, x)[:, :n]
            else:
                aug = sp.bmat([[self._A, sp.csr_matrix(-bt[:, None])], [None, sp.csr_matrix((1, 1))]], format="csr")
                out[after] = LA.expm_action(aug, e, x)[:, :n]
        else:
            raise ValueError("drive must be 'delta' or 'step' in modes 'krylov' and 'matrix_free' (gaussian: 'eigen')")
        return out

    def _mf_solve(self, M_apply, diag, B, method):
        """Matrix-free solve of M y = B (Jacobi-preconditioned; 'cg' block CG, 'gmres' complex GMRES)."""
        from . import matrix_free as MF
        if method == "cg":
            sol = MF.MatrixFreeSolver(M_apply, diag, len(diag), "cg", rtol=self.solver_rtol)
            return sol.solve(B)
        inv = 1.0 / np.where(np.abs(diag) > 0, diag, 1.0)
        n = len(diag)
        A = spla.LinearOperator((n, n), matvec=lambda v: M_apply(v.reshape(n, 1))[:, 0], dtype=complex)
        Mp = spla.LinearOperator((n, n), matvec=lambda v: inv * v.ravel(), dtype=complex)
        try:
            y, info = spla.gmres(A, B, M=Mp, rtol=self.solver_rtol, atol=0.0, restart=200, maxiter=200)
        except TypeError:
            y, info = spla.gmres(A, B, M=Mp, tol=self.solver_rtol, atol=0.0, restart=200, maxiter=200)
        if info != 0:
            import warnings
            warnings.warn(f"LinearBoltzmann (matrix_free): GMRES did not reach rtol {self.solver_rtol:g} (info {info})")
        return y

    def propagate(self, phi0, t):
        """Free relaxation phi(t) (len(t), P) from phi(0) = phi0."""
        if self.mode in ("krylov", "matrix_free"):
            if self.mode == "krylov":
                y = LA.expm_action(self._A, self._sq * self._a(phi0), t)
            else:
                from . import matrix_free as MF
                y = MF.expm_action_operator(self._A, self._sq * self._a(phi0), t)
            return self._full(y / self._sq[None, :])
        c = self.V.T @ (self.W * self._a(phi0))
        return self._full(np.exp(-np.outer(np.asarray(t, float), self.rates)) * c[None, :] @ self.V.T)

    def response(self, b, t, drive="delta", t0=0.0, width=None):
        """phi(t) (len(t), P) driven by b F(t) from equilibrium, F of drive_kernel ('delta', 'step', 'gaussian')."""
        if self.mode in ("krylov", "matrix_free") and drive in ("delta", "step"):
            return self._full(self._krylov_drive(b, t, drive, t0) / self._sq[None, :])
        K = drive_kernel(self.rates, t, drive, t0, width)
        return self._full((K * (self.V.T @ self._a(b))[None, :]) @ self.V.T)

    def signal(self, o, b, t, drive="delta", t0=0.0, width=None):
        """Observable o.phi(t) of the driven response (impulse response for 'delta')."""
        if self.mode in ("krylov", "matrix_free") and drive in ("delta", "step"):
            return self._krylov_drive(b, t, drive, t0) @ (self._a(o) / self._sq)
        K = drive_kernel(self.rates, t, drive, t0, width)
        return K @ ((self.V.T @ self._a(o)) * (self.V.T @ self._a(b)))

    def integrate(self, b, t, F, phi0=None, rtol=1e-10, atol=1e-14, method="DOP853"):
        """Direct time integration of W dphi/dt = -C phi + b F(t) (no eigenmodes; an independent check):
        F callable F(t).  Returns phi (len(t), P)."""
        ba = self._a(b) / self.W
        Cw = LA.scale(self.C, left=1.0 / self.W) if self.mode != "matrix_free" else self.C.scaled(1.0 / self.W)
        y0 = np.zeros(len(self.active)) if phi0 is None else self._a(phi0)
        sol = solve_ivp(lambda tt, y: -Cw @ y + ba * F(tt), (t[0], t[-1]), y0, t_eval=t, method=method,
                        rtol=rtol, atol=atol)
        return self._full(sol.y.T)

    def ac(self, o, b, omegas):
        """chi(omega) = o^T (C - i omega W)^{-1} b = sum_j (o.u_j)(u_j.b) / (lambda_j - i omega)."""
        om = np.atleast_1d(np.asarray(omegas, float))
        if self.mode == "krylov":
            oa, ba = self._a(o), self._a(b)
            out = np.empty(len(om), complex)
            for i, w in enumerate(om):
                if w == 0.0:
                    out[i] = self.dc(o, b)
                    continue
                M = sp.csc_matrix(self.C.astype(complex) - 1j * w * sp.diags(self.W))
                out[i] = oa @ spla.splu(M).solve(ba.astype(complex))
            return out
        if self.mode == "matrix_free":
            oa, ba = self._a(o), self._a(b)
            dC = self.C.diagonal()
            out = np.empty(len(om), complex)
            for i, w in enumerate(om):
                if w == 0.0:
                    out[i] = self.dc(o, b)
                    continue

                def M_apply(X, w=w):                    # (C - i w W) X, C applied to the real and imaginary parts
                    X = np.asarray(X)
                    return (self.C @ X.real) + 1j * (self.C @ X.imag) - 1j * w * self.W[:, None] * X
                out[i] = oa @ self._mf_solve(M_apply, dC - 1j * w * self.W, ba.astype(complex), "gmres")
            return out
        po, pb = self.V.T @ self._a(o), self.V.T @ self._a(b)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sum((po * pb)[None, :] / (self.rates[None, :] - 1j * om[:, None]), axis=1)

    def dc(self, o, b, zero_tol=1e-10):
        """omega -> 0 limit; inf when b and o share a zero mode (a conserved current)."""
        if self.mode == "krylov":
            with np.errstate(invalid="ignore"):
                y = LA.solve_psd(self.C, self._a(b))
            return np.inf if not np.all(np.isfinite(y)) else float(self._a(o) @ y)
        if self.mode == "matrix_free":
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    y = self._mf_solve(lambda X: self.C @ X, self.C.diagonal(), self._a(b), "cg")
                except (RuntimeWarning, UserWarning):
                    return np.inf                          # stalled: the source overlaps an exact zero mode
            return float(self._a(o) @ y)
        po, pb = self.V.T @ self._a(o), self.V.T @ self._a(b)
        prod = po * pb
        nz = ~self.zero
        if np.any(np.abs(prod[self.zero]) > zero_tol * max(float(np.max(np.abs(prod))), 1e-300)):
            return np.inf
        return float(np.sum(prod[nz] / self.rates[nz]))

    # ---------------------------------------------------------------- entropy (H theorem)
    def entropy_production(self, phi):
        """phi^T C phi >= 0 for every row of phi (times 1/T for the phi of interspecies; the psi of Lifetimes is
        already scaled)."""
        pa = np.atleast_2d(self._a(phi))
        if sp.issparse(self.C) or self.mode == "matrix_free":
            return np.sum((self.C @ pa.T).T * pa, axis=1)
        return np.einsum("ti,ij,tj->t", pa, self.C, pa)

    def entropy_deficit(self, phi):
        """(1/2) phi^T W phi >= 0 (the second-order decrease of the entropy, times 1/T as above): non-increasing in
        free relaxation."""
        pa = np.atleast_2d(self._a(phi))
        return 0.5 * np.einsum("ti,i,ti->t", pa, self.W, pa)


def _minus_dn(E, T):
    """n (1 + n) / T of positive energies (0 elsewhere)."""
    E = np.asarray(E, float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        n = np.where(E > 0, bose(np.where(E > 0, E, 1.0), T), 0.0)
    return n * (1 + n) / T


# ====================================================================== 2. coherent linear dynamics (QKTGrid)
class CoherentResponse:
    """Real-time linear response of the density matrix of a kinetic.QKTGrid (module text, section 2): the poles of
    ac_response.poles (same arguments) integrated in time for a sampled field F_b(t).
        current(t, F, b)  ->  J (len(t), 2): J_a(t) in the units of ac_response (per cell)."""

    def __init__(self, g, T, tau, observable="charge", drive="electric", gamma=None, vacuum=None, tol=0.0):
        from .ac_response import poles
        self.poles = poles(g, T, tau, observable, drive, gamma, vacuum, tol)

    def current(self, t, F, b=0):
        t = np.asarray(t, float)
        F = np.asarray(F, float)
        h = t[1] - t[0]
        if not np.allclose(np.diff(t), h, rtol=1e-9, atol=0.0):
            raise ValueError("CoherentResponse.current: uniform time samples")
        P = self.poles
        z = 1j * P.L + P.G
        e, c0, c1 = _etd_coefficients(z, h)
        wts = P.pref * P.num[[b, 2 + b]]                                  # components (x b), (y b)
        y = np.zeros(len(z), complex)
        J = np.zeros((len(t), 2), complex)
        for n in range(len(t) - 1):
            y = e * y + c0 * F[n] + c1 * F[n + 1]
            J[n + 1] = wts @ y
        return J


# ====================================================================== 3. nonlinear Boltzmann equation
def occupation(s, E, T, mu=0.0):
    """Bose (s = +1) or Fermi (s = -1) occupation at temperature T and chemical potential mu."""
    E = np.asarray(E, float)
    x = (E - mu) / T
    if s < 0:
        return 0.5 * (1.0 - np.tanh(0.5 * x))
    with np.errstate(over="ignore", divide="ignore"):
        return 1.0 / np.expm1(x)


def _ds_dn(n, s):
    """d(entropy per mode)/dn = ln((1 + s n) / n)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.maximum(1 + s * n, 1e-300)) - np.log(np.maximum(n, 1e-300))


class Processes:
    """Golden-rule processes in -> out on a common occupation vector (module text, section 3).
        ins, outs : lists of index arrays (one per slot), rate : (n_p,) symmetric rates.
        update    : 'all' (every slot changes: each physical process listed once) or 'first' (only the first
                    incoming slot changes: every ordered tuple listed, as the rows of channels.FourMagnonChannel).
        balance   : None, or (E, T_b): the energies E of all modes and a reference temperature.  The forward and
                    backward fluxes then carry exp(+-dE / 2 T_b), dE = sum_in E - sum_out E the energy mismatch of the
                    process (nonzero within the Gaussian width of the delta function on a grid), so that the Bose /
                    Fermi distribution at T_b (any mu) is exactly stationary.  The mismatch is exchanged with a
                    reservoir at T_b: S - E/T_b never decreases (entropy_production includes -dE/T_b).  Without it a
                    finite delta width makes the nonlinear dynamics drift in energy (towards infinite temperature
                    in the long run); with T_b the expected final temperature the drift is second order."""

    def __init__(self, ins, outs, rate, update="all", name="processes", balance=None):
        self.ins = [np.asarray(i, int) for i in ins]
        self.outs = [np.asarray(o, int) for o in outs]
        self.rate = np.asarray(rate, float)
        if update not in ("all", "first"):
            raise ValueError("update must be 'all' or 'first'")
        self.update, self.name = update, name
        self.set_balance(balance)

    def set_balance(self, balance):
        """(E, T_b) or None (see the class text)."""
        self.balance = balance
        if balance is None:
            self._xf = self._xb = None
            return
        E, Tb = np.asarray(balance[0], float), float(balance[1])
        dE = sum(E[i] for i in self.ins) - sum(E[o] for o in self.outs)
        self.dE, self.Tb = dE, Tb
        self._xf, self._xb = np.exp(0.5 * dE / Tb), np.exp(-0.5 * dE / Tb)

    def _AB(self, n, s):
        A = self.rate.copy() if self._xf is None else self.rate * self._xf
        B = self.rate.copy() if self._xb is None else self.rate * self._xb
        for i in self.ins:
            A *= n[i]
            B *= 1 + s[i] * n[i]
        for o in self.outs:
            A *= 1 + s[o] * n[o]
            B *= n[o]
        return A, B

    def rhs(self, n, s, out, t=None):
        A, B = self._AB(n, s)
        F = A - B
        P = len(out)
        if self.update == "first":
            out -= np.bincount(self.ins[0], F, P)
            return
        for i in self.ins:
            out -= np.bincount(i, F, P)
        for o in self.outs:
            out += np.bincount(o, F, P)

    def entropy_production(self, n, s):
        """sum_p F ln(A / B) >= 0 (per mode count; times the measure per mode for a density); with a balance
        temperature it is d(S - E/T_b)/dt of the system (the mismatch reservoir included)."""
        A, B = self._AB(n, s)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where((A > 0) & (B > 0), (A - B) * (np.log(A) - np.log(B)), 0.0)
        return float(np.sum(x))


class BathRelaxation:
    """dn_l/dt = -r_l (n_l - n_eq(E_l, T_bath, mu)) on the modes idx (Gilbert damping: r = 2 alpha E)."""

    def __init__(self, idx, E, rate, T_bath, s=1.0, mu=0.0, name="bath"):
        self.idx = np.asarray(idx, int)
        self.E = np.asarray(E, float)
        self.r = np.broadcast_to(np.asarray(rate, float), self.idx.shape).copy()
        self.T, self.s, self.mu, self.name = float(T_bath), float(s), float(mu), name
        self.neq = occupation(self.s, self.E, self.T, self.mu)

    def rhs(self, n, s, out, t=None):
        out[self.idx] -= self.r * (n[self.idx] - self.neq)

    def entropy_production(self, n, s):
        """Total (system + bath): sum r (n - n_eq) [(E - mu)/T_bath - ln((1 + s n)/n)] >= 0."""
        x = n[self.idx]
        return float(np.sum(self.r * (x - self.neq) * ((self.E - self.mu) / self.T - _ds_dn(x, self.s))))


def thermal_fit(E, n, s, conserve_number=True, guess=None, mu=0.0, tol=1e-12, maxiter=200):
    """(T, mu) of the equilibrium occupation with the same sum_l n_l (if conserve_number) and sum_l E_l n_l as n
    (equal measure per mode; Bose s = +1 needs mu < min E).  Without number conservation mu is kept fixed.
    Newton on (beta, alpha = beta mu)."""
    n = np.asarray(n, float)
    E = np.asarray(E, float)
    return thermal_from_sums(E, float(np.sum(n)), float(np.sum(E * n)), s, conserve_number, guess, mu, tol, maxiter)


def thermal_from_sums(E, Nt, Et, s, conserve_number=True, guess=None, mu=0.0, tol=1e-12, maxiter=200):
    """(T, mu) of the equilibrium on the modes E with sum_l n_l = Nt (if conserve_number) and sum_l E_l n_l = Et."""
    E = np.asarray(E, float)
    if guess is None:
        if s < 0:
            T0 = max(float(np.std(E)), 1e-3)
        elif conserve_number and Nt > 0:
            T0 = max(Et / Nt / 2, 1e-3)
        else:                                              # Bose, energy only: n = Et / sum E at mu = 0 scale
            nbar = max(Et / max(float(np.sum(E)), 1e-300), 1e-12)
            T0 = max(float(np.mean(E)) / np.log1p(1.0 / nbar), 1e-3)
        b, a = 1.0 / T0, (mu / T0 if not conserve_number else 0.0)
    else:
        b, a = 1.0 / guess[0], guess[1] / guess[0]
    Emin = float(np.min(E))
    for _ in range(maxiter):
        x = b * E - a
        if s < 0:
            f = 0.5 * (1 - np.tanh(0.5 * x))
            d = f * (1 - f)
        else:
            with np.errstate(over="ignore", divide="ignore"):
                f = 1.0 / np.expm1(x)
            d = f * (1 + f)
        rN, rE = np.sum(f) - Nt, np.sum(E * f) - Et
        if conserve_number:
            J = np.array([[-np.sum(E * d), np.sum(d)], [-np.sum(E * E * d), np.sum(E * d)]])
            step = np.linalg.solve(J, -np.array([rN, rE]))
        else:                                              # alpha = beta mu, mu fixed: Newton in beta
            db = -rE / (-np.sum(E * (E - mu) * d))
            step = np.array([db, mu * db])
        lam = 1.0
        while True:                                        # damped step: keep beta > 0 and (Bose) alpha < beta Emin
            bn, an = b + lam * step[0], a + lam * step[1]
            if bn > 0 and (s < 0 or an < bn * Emin):
                break
            lam *= 0.5
            if lam < 1e-12:
                raise RuntimeError("thermal_fit: no admissible step (Bose condensation?)")
        b, a = bn, an
        if abs(rN) <= tol * max(abs(Nt), 1e-300) and abs(rE) <= tol * max(abs(Et), 1e-300) and \
                np.max(np.abs(lam * step)) < 1e-10 * max(abs(b), 1.0):
            break
    return 1.0 / b, a / b


class Thermalizer:
    """Relaxation-time approximation towards the equilibrium with the same energy (and number, if conserved):
    dn/dt = -r (n - n*(T*, mu*)) on the modes idx (module text, section 3)."""

    def __init__(self, idx, E, rate, s, conserve_number=True, mu=0.0, name="thermalizer"):
        self.idx, self.E = np.asarray(idx, int), np.asarray(E, float)
        self.r, self.s, self.cn, self.mu, self.name = float(rate), float(s), bool(conserve_number), float(mu), name
        self.last = None

    def target(self, n):
        x = n[self.idx]
        T, mu = thermal_fit(self.E, x, self.s, self.cn, guess=self.last, mu=self.mu)
        self.last = (T, mu)
        return occupation(self.s, self.E, T, mu), T, mu

    def rhs(self, n, s, out, t=None):
        tgt, _, _ = self.target(n)
        out[self.idx] -= self.r * (n[self.idx] - tgt)

    def entropy_production(self, n, s):
        tgt, T, mu = self.target(n)
        x = n[self.idx]
        return float(np.sum(self.r * (x - tgt) * (_ds_dn(tgt, self.s) - _ds_dn(x, self.s))))


class NonlinearBoltzmann:
    """dn/dt = sum of terms on the occupations n of all modes (module text, section 3).
        E (P,) energies, s (P,) statistics (+1 Bose, -1 Fermi), m (P,) measure per mode (per unit area),
        dynamic (P,) bool: False for bath modes held fixed (their initial value)."""

    def __init__(self, E, s, m, dynamic=None):
        self.E, self.s, self.m = (np.asarray(x, float) for x in (E, s, m))
        self.P = len(self.E)
        self.dynamic = np.ones(self.P, bool) if dynamic is None else np.asarray(dynamic, bool)
        self.terms = []
        self.n_calls = 0

    def add(self, term):
        self.terms.append(term)
        return term

    def derivative(self, n, t=None):
        out = np.zeros(self.P)
        for term in self.terms:
            term.rhs(n, self.s, out, t)
        out[~self.dynamic] = 0.0
        return out

    def evolve(self, n0, t, method="RK45", rtol=1e-8, atol=1e-13, max_step=np.inf, source=None):
        """n(t) (len(t), P) from n0 (all modes; the frozen ones keep their value).  source(t) -> (P,) an optional
        external drive (pumping)."""
        n0 = np.asarray(n0, float).copy()
        dyn = self.dynamic
        full = n0.copy()

        def f(tt, y):
            self.n_calls += 1
            full[dyn] = y
            d = self.derivative(full, tt)
            if source is not None:
                d = d + source(tt)
            return d[dyn]
        sol = solve_ivp(f, (t[0], t[-1]), n0[dyn], t_eval=t, method=method, rtol=rtol, atol=atol,
                        max_step=max_step)
        if not sol.success:
            raise RuntimeError(f"NonlinearBoltzmann.evolve: {sol.message}")
        out = np.repeat(n0[None, :], len(sol.t), axis=0)
        out[:, dyn] = sol.y.T
        return out

    # observables (per unit area, on the mode subset idx)
    def number(self, n, idx=None):
        idx = np.arange(self.P) if idx is None else idx
        return np.atleast_2d(n)[:, idx] @ self.m[idx]

    def energy(self, n, idx=None):
        idx = np.arange(self.P) if idx is None else idx
        return np.atleast_2d(n)[:, idx] @ (self.m[idx] * self.E[idx])

    def entropy(self, n, idx=None):
        """sum m [(1 + s n) ln(1 + s n) / s - n ln n]."""
        idx = np.arange(self.P) if idx is None else idx
        x = np.atleast_2d(n)[:, idx]
        sg = self.s[idx]
        with np.errstate(divide="ignore", invalid="ignore"):
            a = np.where(1 + sg * x > 0, (1 + sg * x) * np.log(np.maximum(1 + sg * x, 1e-300)) / sg, 0.0)
            b = np.where(x > 0, x * np.log(np.maximum(x, 1e-300)), 0.0)
        return (a - b) @ self.m[idx]

    def entropy_production(self, n):
        """Sum over the terms of their entropy production (per mode count, times the common measure)."""
        mm = float(np.mean(self.m))
        return mm * sum(term.entropy_production(np.asarray(n, float), self.s) for term in self.terms)


def interspecies_processes(coll, index_A, index_B, name="interspecies"):
    """Processes of an interspecies.Interspecies on a global occupation vector: index_A (nA,) and index_B (nB,) the
    global position of every carrier and boson mode.  Scattering A_i + B_m -> A_f (rate W) and, for Bogoliubov
    carriers, A_Y + A_Z -> B_m (rate pW per ordered pair, listed as in Interspecies.rates)."""
    iA, iB = np.asarray(index_A, int), np.asarray(index_B, int)
    out = [Processes([iA[coll.ia], iB[coll.mb]], [iA[coll.fa]], coll.W, name=name)]
    if coll.n_pairs:
        out.append(Processes([iA[coll.pa], iA[coll.pz]], [iB[coll.pm]], coll.pW, name=name + " (pairs)"))
    return out


def four_magnon_processes(fm, states, sigma=None, cutoff=5.0, scale=1.0, balance_T=None):
    """Four-magnon Born processes of a magnon_interactions.FerromagnetQuartic on lifetimes.grid_states of
    channels.ferromagnet_model(fm) (all four modes among the states, k_4 = k_1 + k_2 - k_3 on the grid), with the rates
    Gamma = (16 pi / N^2) |V|^2 delta(E_1 + E_2 - E_3 - E_4) (Gaussian of width sigma) of channels.FourMagnonChannel:
    one ordered tuple (l, 2, 3, 4) per row entry of its operator, update 'first'.  Linearized, the dynamics gives
    FourMagnonChannel.operator (diag(1/w) of its process matrix on shell).  balance_T: reference temperature of
    Processes(balance=(states.E, balance_T)) (exact stationarity of the Bose distribution at balance_T)."""
    st = states
    if st.grid is None:
        raise ValueError("four_magnon_processes: grid states (lifetimes.grid_states)")
    N1, N2, ik, _ = st.grid
    P = st.P
    look = np.full(N1 * N2, -1)
    look[ik] = np.arange(P)
    i1, i2 = ik // N2, ik % N2
    sig = float(sigma or st.sigma)
    pre = scale * 16 * np.pi / float(N1 * N2) ** 2
    rows = {k: [] for k in "l234g"}
    for l in range(P):
        j1 = (i1[l] + i1[:, None] - i1[None, :]) % N1
        j2 = (i2[l] + i2[:, None] - i2[None, :]) % N2
        f = look[j1 * N2 + j2]
        ok = f >= 0
        fi = np.where(ok, f, 0)
        dE = st.E[l] + st.E[:, None] - st.E[None, :] - st.E[fi]
        ok &= np.abs(dE) < cutoff * sig
        a2, a3 = np.nonzero(ok)
        if len(a2) == 0:
            continue
        a4 = fi[a2, a3]
        V = fm.vertex(st.k[l][None], st.k[a2], st.k[a3], st.k[a4])
        dl = np.exp(-0.5 * (dE[a2, a3] / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        for key, val in zip("l234g", (np.full(len(a2), l), a2, a3, a4, pre * V ** 2 * dl)):
            rows[key].append(val)
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in rows.items()}
    return Processes([cat["l"], cat["2"]], [cat["3"], cat["4"]], cat["g"], update="first", name="four-magnon",
                     balance=None if balance_T is None else (st.E, balance_T))


# ---------------------------------------------------------------------- generalized Gibbs states
def gibbs_occupation(E, s, T, mu=(), Q=None):
    """Equilibrium occupation 1/(exp((E - sum_c mu_c Q_c)/T) - s) with the conserved charges Q (P, n_c) and their
    chemical potentials mu (n_c,) (s = +1 Bose, -1 Fermi): mu_alpha, mu_beta of the alpha / beta magnon numbers,
    mu of S^z, the drift velocity u of the crystal momentum (Q = k: the drifting Planck distribution)."""
    E = np.asarray(E, float)
    x = E.copy()
    if Q is not None and len(mu):
        x = x - np.asarray(Q, float).reshape(len(E), -1) @ np.asarray(mu, float)
    return occupation(s, x, T)


def gibbs_fit(E, n, s, Q=None, m=None, guess=None, tol=1e-13, maxiter=200):
    """(T, mu) of the generalized Gibbs state gibbs_occupation(E, s, T, mu, Q) with the same energy sum_l m_l E_l n_l
    and charges sum_l m_l Q_lc n_l as the occupations n (m: measure per mode, default 1).  Newton on (beta, a = beta
    mu), damped so that E - Q mu > 0 on every mode (Bose).  Examples: Q = indicator columns of the alpha and beta
    bands (the end state of number-conserving four-magnon scattering), Q = S^z (with 1-3 processes), Q = k (normal
    phonon processes: drifting Planck distribution), Q = ones (magnon number: thermal_fit)."""
    E = np.asarray(E, float)
    n = np.asarray(n, float)
    m = np.ones_like(E) if m is None else np.asarray(m, float)
    Q = np.zeros((len(E), 0)) if Q is None else np.asarray(Q, float).reshape(len(E), -1)
    nc = Q.shape[1]
    Et, Qt = float(np.sum(m * E * n)), Q.T @ (m * n)
    if guess is None:
        T0, _ = thermal_from_sums(E, float(np.sum(m * n) / np.mean(m)), Et / np.mean(m), s, conserve_number=False)
        b, a = 1.0 / T0, np.zeros(nc)
    else:
        b = 1.0 / float(guess[0])
        a = b * np.asarray(guess[1], float).reshape(nc)
    X = np.c_[E, Q]
    for _ in range(maxiter):
        x = b * E - Q @ a
        if s < 0:
            f = 0.5 * (1 - np.tanh(0.5 * x))
            d = f * (1 - f)
        else:
            with np.errstate(over="ignore", divide="ignore"):
                f = 1.0 / np.expm1(x)
            d = f * (1 + f)
        R = np.r_[np.sum(m * E * f) - Et, Q.T @ (m * f) - Qt]
        # d f / d beta = -E d,  d f / d a_c = Q_c d
        Jm = (X * (m * d)[:, None]).T @ np.c_[-E, Q]
        step = np.linalg.solve(Jm, -R)
        lam = 1.0
        while True:
            bn, an = b + lam * step[0], a + lam * step[1:]
            if bn > 0 and (s < 0 or np.all(bn * E - Q @ an > 0)):
                break
            lam *= 0.5
            if lam < 1e-12:
                raise RuntimeError("gibbs_fit: no admissible step (condensation?)")
        b, a = bn, an
        scale = np.r_[abs(Et), np.abs(Q).T @ (m * f)]
        if np.all(np.abs(R) <= tol * np.maximum(scale, 1e-300)) and np.max(np.abs(lam * step)) < 1e-12 * max(b, 1.0):
            break
    return 1.0 / b, a / b


def linearized_operator(processes, n, s):
    """C = sum_p sqrt(A_p B_p) e_p e_p^T (sparse, P x P) of a list of Processes at the occupations n (e_p = +1 on the
    incoming and -1 on the outgoing modes, with multiplicity): at a stationary n (A = B) the linearization of the
    nonlinear dynamics, d(delta n)/dt = -C W^-1 delta n with W = n (1 + s n), i.e. W dphi/dt = -C phi for
    delta n = W phi (the operator of LinearBoltzmann)."""
    n = np.asarray(n, float)
    P = len(n)
    rows, cols, vals = [], [], []
    for pr in processes:
        A, B = pr._AB(n, s)
        g = np.sqrt(np.maximum(A, 0.0) * np.maximum(B, 0.0))
        slots = [(i, 1.0) for i in pr.ins] + [(o, -1.0) for o in pr.outs]
        if pr.update == "first":
            raise ValueError("linearized_operator: processes listed once each (update 'all')")
        for i, si in slots:
            for j, sj in slots:
                rows.append(i); cols.append(j); vals.append(si * sj * g)
    if not rows:
        return sp.csr_matrix((P, P))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(P, P))


def afm_four_magnon_processes(model, states, sigma=None, cutoff=5.0, processes=("2-2", "1-3"), scale=1.0,
                              balance_T=None, workers=None):
    """Four-magnon Born processes of a collinear antiferromagnet (magnon_interactions.AntiferromagnetQuartic, alpha and
    beta Bogoliubov magnons) on lifetimes.grid_states of model.quadratic_model() (shift 0 or 1/2; all four modes
    among the states, the fourth fixed by crystal momentum on the grid), each physical process listed once
    (update 'all'):
        2-2  {1, 2} -> {3, 4}  (alpha alpha <-> alpha alpha, alpha beta <-> alpha beta, beta beta <-> beta beta):
             conserve N_alpha, N_beta (hence S^z = N_beta - N_alpha) and the crystal momentum;
        1-3  {1} -> {2, 3, 4} (alpha <-> alpha alpha beta, beta <-> beta beta alpha; their reverses are the 3-1
             processes of magnon_interactions): conserve only S^z.
    Rate Gamma = 2 pi |M|^2 / N^2 g_sigma(dE) / (n_in! n_out!) (golden rule, M the amplitude of model.amplitude,
    g_sigma the Gaussian energy delta cut at cutoff sigma, n! the multiplicities of identical modes), so that the
    linearization (linearized_operator) equals model.process_matrix(states, T, sigma, cutoff) with the processes
    ('2-2'[, '1-3', '3-1']).  scale multiplies all rates, or {'2-2': s1, '1-3': s2} per kind (separates the time
    scales of the two conservation stages).  balance_T as four_magnon_processes.  Returns a list of Processes, one
    per kind present (name '2-2' or '1-3')."""
    from .. import parallel
    st = states
    want = [p for p in ("2-2", "1-3") if p in processes or (p == "1-3" and "3-1" in processes)]
    D = model._grid_setup(st, 1.0, tuple(want))
    sig = float(sigma or st.sigma)
    N1, N2 = D["N"]
    Ntot = float(N1 * N2)
    j, look, nb, E = D["j"], D["look"], D["nb"], st.E
    byband = [np.flatnonzero(nb == b) for b in range(model.n)]
    from .magnon_interactions import _PROCESSES
    scales = scale if isinstance(scale, dict) else {p: float(scale) for p in want}

    def rows(ls):
        found = {p: [] for p in want}
        for l in ls:
            for proc in want:
                s2, s3, outs, _ = _PROCESSES[proc]
                off = int(round(D["shift"] * (s2 + s3)))
                e = [-1.0 if o else 1.0 for o in outs]
                for b2, b3, b4 in model.combos(proc, int(nb[l])):
                    I2, I3 = byband[b2], byband[b3]
                    if len(I2) == 0 or len(I3) == 0:
                        continue
                    j1 = (j[l, 0] + s2 * j[I2, 0][:, None] + s3 * j[I3, 0][None, :] + off) % N1
                    j2 = (j[l, 1] + s2 * j[I2, 1][:, None] + s3 * j[I3, 1][None, :] + off) % N2
                    f4 = look[b4, j1 * N2 + j2]
                    ok = f4 >= 0
                    fi = np.where(ok, f4, 0)
                    dE = E[l] + e[0] * E[I2][:, None] + e[1] * E[I3][None, :] + e[2] * E[fi]
                    ok &= np.abs(dE) < cutoff * sig
                    a2, a3 = np.nonzero(ok)
                    g2, g3, g4 = I2[a2], I3[a3], fi[a2, a3]
                    if proc == "2-2":       # canonical: l <= 2, 3 <= 4, (l, 2) < (3, 4)
                        keep = (l <= g2) & (g3 <= g4) & ((l < g3) | ((l == g3) & (g2 < g4)))
                        mult = np.where(l == g2, 2.0, 1.0) * np.where(g3 == g4, 2.0, 1.0)
                    else:                   # 1 -> {2, 3, 4} sorted
                        keep = (g2 <= g3) & (g3 <= g4)
                        mult = np.where((g2 == g3) & (g3 == g4), 6.0, np.where((g2 == g3) | (g3 == g4), 2.0, 1.0))
                    if not np.any(keep):
                        continue
                    g2, g3, g4, mult, de = g2[keep], g3[keep], g4[keep], mult[keep], dE[a2, a3][keep]
                    legs = [(D["Fin"][l], nb[l] < model.n_plus)]
                    for idx, o, b in ((g2, outs[0], b2), (g3, outs[1], b3), (g4, outs[2], b4)):
                        legs.append(((D["Fout"] if o else D["Fin"])[idx], (b < model.n_plus) != o))
                    M2 = np.abs(model._amplitude(legs)) ** 2
                    dl = np.exp(-0.5 * (de / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
                    G = scales[proc] * 2 * np.pi * M2 * dl / (Ntot ** 2 * mult)
                    found[proc].append((np.full(len(g2), l), g2, g3, g4, G))
        return found
    nw = parallel.workers(workers) if workers is None else int(workers)
    nparts = 1 if nw <= 1 else min(st.P, 8 * nw)
    parts = parallel.pmap(lambda sl: rows(range(sl.start, sl.stop)),
                          [parallel.split(st.P, nparts, i) for i in range(nparts)], workers=nw)
    out = []
    bal = None if balance_T is None else (st.E, balance_T)
    for proc in want:
        lst = [x for part in parts for x in part[proc]]
        cat = [np.concatenate([x[c] for x in lst]) if lst else np.zeros(0, int if c < 4 else float) for c in range(5)]
        if proc == "2-2":
            out.append(Processes([cat[0], cat[1]], [cat[2], cat[3]], cat[4], name="2-2", balance=bal))
        else:
            out.append(Processes([cat[0]], [cat[1], cat[2], cat[3]], cat[4], name="1-3", balance=bal))
    return out


def three_phonon_processes(triples, processes="all", scale=1.0, balance_T=None, name=None):
    """Three-phonon processes a <-> b + c of a phonon_scattering.ThreePhononTriples ('normal', 'umklapp' or 'all'),
    one Processes entry per ordered decay triple with rate A_abc / 2 (A the triple weight, (pi/4N)|Psi|^2/(w w' w'')
    times the Gaussian delta; the two orderings of b, c share the golden-rule rate (pi/2N)|Psi|^2/(w w' w'')):
        dn_a/dt = -F,  dn_b/dt = dn_c/dt = +F,   F = (A/2) [n_a (1 + n_b)(1 + n_c) - (1 + n_a) n_b n_c].
    Normal processes conserve the crystal momentum sum_l n_l q_l (q folded into the first zone) exactly and the energy
    up to the delta width; umklapp processes conserve only the energy.  With balance_T = T the linearization at the
    Planck distribution of T equals the collision operator of the triples, Omega = W C (C = triples.matrix(T,
    processes), W = n0 (n0 + 1); the geometric mean of the forward and backward fluxes is the 1/(8 sinh sinh sinh)
    weight of Chaput, PRL 110, 265506 (2013))."""
    sel = triples.select(processes)
    a, b, c, A = triples.a[sel], triples.b[sel], triples.c[sel], triples.A[sel]
    bal = None if balance_T is None else (triples.states.E, balance_T)
    return Processes([a], [b, c], 0.5 * float(scale) * A, name=name or f"three-phonon ({processes})", balance=bal)


# ====================================================================== 4. temperature models
def _callable(x):
    return x if callable(x) else (lambda *a: x)


def two_temperature(t, Ce, Cl, G=None, power=None, source=None, T0=(1.0, 1.0), rtol=1e-10, atol=1e-12,
                    method="LSODA"):
    """Two-temperature model (module text, section 4).  Ce(T_e), Cl(T_l): heat capacities (numbers or callables);
    G (number or callable G(T_e, T_l)) with P = G (T_e - T_l), or power(T_e, T_l) the electron-to-lattice power;
    source(t): absorbed power density (default 0).  Returns dict(t, Te, Tl)."""
    Ce, Cl = _callable(Ce), _callable(Cl)
    if power is None:
        Gf = _callable(G)
        power = lambda Te, Tl: Gf(Te, Tl) * (Te - Tl)
    S = source or (lambda tt: 0.0)

    def f(tt, y):
        Te, Tl = y
        p = power(Te, Tl)
        return [(-p + S(tt)) / Ce(Te), p / Cl(Tl)]
    sol = solve_ivp(f, (t[0], t[-1]), list(T0), t_eval=t, method=method, rtol=rtol, atol=atol)
    return dict(t=sol.t, Te=sol.y[0], Tl=sol.y[1])


def three_temperature(t, Ce, Cs, Cl, G_el, G_es, G_sl, source=None, T0=(1.0, 1.0, 1.0), rtol=1e-10, atol=1e-12,
                      method="LSODA"):
    """Three-temperature model of Beaurepaire et al. (1996): electrons e, spins s, lattice l,
        Ce dTe/dt = -G_el (Te - Tl) - G_es (Te - Ts) + S(t)
        Cs dTs/dt = -G_es (Ts - Te) - G_sl (Ts - Tl)
        Cl dTl/dt = -G_el (Tl - Te) - G_sl (Tl - Ts).
    Heat capacities numbers or callables of their own temperature.  Returns dict(t, Te, Ts, Tl)."""
    Ce, Cs, Cl = _callable(Ce), _callable(Cs), _callable(Cl)
    S = source or (lambda tt: 0.0)

    def f(tt, y):
        Te, Ts, Tl = y
        return [(-G_el * (Te - Tl) - G_es * (Te - Ts) + S(tt)) / Ce(Te),
                (-G_es * (Ts - Te) - G_sl * (Ts - Tl)) / Cs(Ts),
                (-G_el * (Tl - Te) - G_sl * (Tl - Ts)) / Cl(Tl)]
    sol = solve_ivp(f, (t[0], t[-1]), list(T0), t_eval=t, method=method, rtol=rtol, atol=atol)
    return dict(t=sol.t, Te=sol.y[0], Ts=sol.y[1], Tl=sol.y[2])


def weiss_magnetization(T, Tc):
    """S = 1/2 mean-field magnetization m(T): m = tanh(m Tc / T) (0 above Tc)."""
    T = np.atleast_1d(np.asarray(T, float))
    out = np.zeros_like(T)
    for i, x in enumerate(T):
        if x >= Tc:
            continue
        m = 1.0
        for _ in range(200):
            g = m - np.tanh(m * Tc / x)
            dg = 1 - (Tc / x) / np.cosh(m * Tc / x) ** 2
            m_new = m - g / dg
            if abs(m_new - m) < 1e-15:
                m = m_new
                break
            m = min(max(m_new, 1e-12), 1.0)
        out[i] = m
    return out


def m3tm_rate(m, Te, Tl, R, Tc):
    """Koopmans et al. (2010): dm/dt = R m (Tl / Tc) [1 - m coth(m Tc / Te)]."""
    x = m * Tc / Te
    return R * m * (Tl / Tc) * (1.0 - m / np.tanh(x))


def m3tm(t, Ce, Cl, G, R, Tc, source=None, T0=(1.0, 1.0), m0=None, rtol=1e-10, atol=1e-12, method="LSODA"):
    """Microscopic three-temperature model (Koopmans et al. 2010): the two-temperature model for (Te, Tl) and the
    magnetization rate m3tm_rate (the energy of the spin system neglected, as in the simplest form of the paper).
    m0 default: weiss_magnetization(Tl0, Tc).  Returns dict(t, Te, Tl, m)."""
    Ce, Cl = _callable(Ce), _callable(Cl)
    Gf = _callable(G)
    S = source or (lambda tt: 0.0)
    m0 = float(weiss_magnetization(T0[1], Tc)[0]) if m0 is None else float(m0)

    def f(tt, y):
        Te, Tl, m = y
        p = Gf(Te, Tl) * (Te - Tl)
        return [(-p + S(tt)) / Ce(Te), p / Cl(Tl), m3tm_rate(m, Te, Tl, R, Tc)]
    sol = solve_ivp(f, (t[0], t[-1]), [T0[0], T0[1], m0], t_eval=t, method=method, rtol=rtol, atol=atol)
    return dict(t=sol.t, Te=sol.y[0], Tl=sol.y[1], m=sol.y[2])


def lambda_omega2(Omega, a2F):
    """lambda<omega^2> = 2 int dOmega alpha^2F(Omega) Omega (trapezoid on the given grid)."""
    return 2.0 * trapezoid(np.asarray(a2F) * np.asarray(Omega), Omega)


def allen_coupling(N_F, lam_w2):
    """High-temperature electron-phonon coupling G = pi N_F lambda<omega^2> (Allen 1987)."""
    return np.pi * N_F * lam_w2


def allen_rate(lam_w2, Te):
    """Allen's electron-temperature relaxation rate 3 lambda<omega^2> / (pi T_e) (Sommerfeld C_e)."""
    return 3.0 * lam_w2 / (np.pi * Te)


def klt_power(Omega, a2F, N_F, Te, Tl):
    """Electron-to-lattice power 2 pi N_F int dOmega alpha^2F Omega^2 [n(Omega, Te) - n(Omega, Tl)]
    (Kaganov, Lifshitz and Tanatarov 1957; Allen 1987)."""
    Om = np.asarray(Omega, float)
    return 2 * np.pi * N_F * trapezoid(np.asarray(a2F) * Om ** 2 * (bose(Om, Te) - bose(Om, Tl)), Om)


def holstein_vertex(g):
    """Holstein coupling H = g sum_i n_i (b_i + b_i^dag) of one electron orbital and one Einstein mode per cell, as an
    interspecies.Interspecies vertex (P, nf, m, ni): g(k, q) = g (times the unit amplitudes)."""
    def vertex(k, Ui, q, Tq, Uf):
        return g * np.einsum("pf,pi,pm->pfmi", np.conj(Uf[:, 0, :]), Ui[:, 0, :], Tq[:, 0, :])
    return vertex


def square_lattice_dos(E, t=1.0):
    """Density of states per cell (one orbital, one spin) of E = -2t (cos kx + cos ky):
    K(1 - (E/4t)^2) / (2 pi^2 t), K the complete elliptic integral of parameter m (scipy.special.ellipk)."""
    from scipy.special import ellipk
    E = np.asarray(E, float)
    inside = np.abs(E) < 4 * t
    return np.where(inside, ellipk(np.where(inside, 1 - (E / (4 * t)) ** 2, 0.5)) / (2 * np.pi ** 2 * t), 0.0)


def holstein_coupling(T, g, omega0, mu, t=1.0, n_E=20001, span=14.0):
    """Linear electron-phonon energy coupling per cell of the square-lattice Holstein model (Einstein phonons omega0,
    fixed chemical potential mu), the Kaganov-Lifshitz-Tanatarov / Allen form with the exact density of states:
        G(T) = (2 pi g^2 omega0^2 n(omega0) / T^2) int dE N(mu + E) N(mu + E + omega0) f(E) [1 - f(E + omega0)]."""
    E = np.linspace(-span * T, span * T, n_E)
    f = fermi(E, T)
    ff = fermi(E + omega0, T)
    integ = square_lattice_dos(mu + E, t) * square_lattice_dos(mu + E + omega0, t) * f * (1 - ff)
    return 2 * np.pi * g ** 2 * omega0 ** 2 * bose(omega0, T) / T ** 2 * trapezoid(integ, E)


def interspecies_coupling(coll, T):
    """Linear energy-exchange coefficient of the processes of an interspecies.Interspecies per cell:
    G = (1/N) sum_p P_p w_p^2 / T^2 (P the on-shell equilibrium flux, w the boson energy): the energy flow per cell
    between the two species, dE_B/dt = G (T_A - T_B), from the linearized operator with phi = E dT / T^2."""
    w = coll.B.E.ravel()[coll.mb]
    G = np.sum(coll.flux(T) * w ** 2) / T ** 2
    if coll.n_pairs:
        wp = coll.B.E.ravel()[coll.pm]
        G += np.sum(coll.pair_flux(T) * wp ** 2) / T ** 2
    return G / coll.A.Nk


def interspecies_power(coll, TA, TB, muA=0.0, side="boson", balance_T=None):
    """Power per cell from species A (thermal at TA, Fermi or Bose with chemical potential muA relative to the
    model's) to the bosons B (thermal at TB) of the scattering processes, with the grid energies:
        (1/N) sum_p w_p F_p,   F = W [f_i N (1 + s f_f) - f_f (1 + s f_i)(1 + N)];
    side='carrier': the energy lost by A, (1/N) sum_p (E_f - E_i) F_p (equal up to the energy mismatch of the grid);
    side='both': (boson gain, carrier loss).  balance_T: the detailed-balance factors exp(+-dE / 2 T_b) of
    Processes(balance=...) (dE = E_i + w - E_f), as in the nonlinear dynamics with the same option."""
    A, B = coll.A, coll.B
    s = A.s
    Ei, Ef = A.E.ravel()[coll.ia], A.E.ravel()[coll.fa]
    w = B.E.ravel()[coll.mb]
    fi, ff = occupation(s, Ei, TA, muA), occupation(s, Ef, TA, muA)
    Nb = bose(w, TB)
    xf = xb = 1.0
    if balance_T is not None:
        xf = np.exp(0.5 * (Ei + w - Ef) / balance_T)
        xb = 1.0 / xf
    F = coll.W * (xf * fi * Nb * (1 + s * ff) - xb * ff * (1 + s * fi) * (1 + Nb))
    if side == "carrier":                       # energy lost by the carriers (differs by the grid mismatch)
        return -np.sum((Ef - Ei) * F) / A.Nk
    if side == "both":
        return -np.sum(w * F) / A.Nk, -np.sum((Ef - Ei) * F) / A.Nk
    return -np.sum(w * F) / A.Nk


def heat_capacity(E, m, s, T, mu=0.0, fixed="mu"):
    """Heat capacity sum_l m_l dE/dT of the modes E at (T, mu): fixed 'mu' (sum m (E - mu)^2 (-dn/dE) / T) or
    'number' (C_mu - (dN/dT)_mu^2 / (dN/dmu)_T, fermions or bosons)."""
    E, m = np.asarray(E, float), np.asarray(m, float)
    n = occupation(s, E, T, mu)
    d = n * (1 + s * n) / T                                          # -dn/dE
    dEdT = float(np.sum(m * E * (E - mu) * d) / T)
    if fixed == "mu":
        return dEdT
    if fixed != "number":
        raise ValueError("fixed must be 'mu' or 'number'")
    dNdT = np.sum(m * (E - mu) * d) / T
    dNdmu, dEdmu = np.sum(m * d), np.sum(m * E * d)
    return float(dEdT - dEdmu * dNdT / dNdmu)


# ====================================================================== 5. optical Bloch dynamics (velocity gauge)
def _h_and_v(table, k):
    """H(k) and d_a H(k) (a = 0..d-1) of a photogalvanic.BlochTable."""
    P = table._phases(k) * table.mats
    H = P.sum(-3)
    dH = [np.sum(P * (1j * table.dvec[..., a]), -3) for a in range(table.dim)]
    return H, dH


def _multiplet_mask(e, tol):
    """mask[k, n, m] = True when bands n and m are in the same energy multiplet (|e_n - e_m| < tol)."""
    return np.abs(e[:, :, None] - e[:, None, :]) < tol


def vector_potential(field, t, refine=16):
    """A(t) = -int_{t[0]}^t E(t') dt' on the samples t (field callable E(t) -> (d,)), trapezoid on a grid refined
    `refine` times."""
    t = np.asarray(t, float)
    tf = np.linspace(t[0], t[-1], (len(t) - 1) * refine + 1)
    Ef = np.array([np.atleast_1d(field(x)) for x in tf])
    A = -np.concatenate([np.zeros((1, Ef.shape[1])),
                         np.cumsum(0.5 * (Ef[1:] + Ef[:-1]) * (tf[1] - tf[0]), axis=0)])
    return A[::refine]


def optical_bloch(table, t, field=None, potential=None, k=None, weights=None, N=60, shift=0.0, box=None, mu=0.0,
                  T=0.0, gamma=0.0, tol=1e-8):
    """Density-matrix dynamics of the BlochTable in the field E(t) (module text, section 5).
        t           : uniform times (the field is negligible before t[0]); exponential-midpoint steps t[i] -> t[i+1]
        field       : callable E(t) -> (d,), or potential: callable A(t) -> (d,) (E = -dA/dt), or an array A (2 len(t)
                      - 1, d) on the half steps
        k, weights  : explicit k points (P, d) and weights d^dk/(2pi)^d, else table.grid(N, shift, box)
        mu, T       : equilibrium occupation of the bands at t[0];  gamma: dephasing rate of the coherences
    Returns dict(t, J (len(t), d) current density, populations current 'injection' (d,) at t[-1] (the current of the
    band-diagonal part, which persists), 'tail' (d,) int_{t[-1]}^inf J dt of the free evolution (Abel limit for
    gamma = 0), 'charge' = int J dt (trapezoid) + tail, rho at t[-1])."""
    t = np.asarray(t, float)
    h = t[1] - t[0]
    if k is None:
        k, weights = table.grid(N, shift, box)
    k = np.asarray(k, float).reshape(-1, table.dim)
    wk = np.broadcast_to(np.asarray(weights, float), (len(k),))
    q = table.charge
    th = np.linspace(t[0], t[-1], 2 * len(t) - 1)                   # half steps
    if potential is not None and not callable(potential):
        A = np.asarray(potential, float).reshape(len(th), table.dim)
    elif potential is not None:
        A = np.array([np.atleast_1d(potential(x)) for x in th])
    else:
        A = vector_potential(field, th)
    H0, _ = _h_and_v(table, k - q * A[0])
    e0, U0 = np.linalg.eigh(H0)
    f0 = fermi(e0 - mu, T) if T > 0 else np.where(e0 < mu, 1.0, np.where(e0 > mu, 0.0, 0.5))
    rho = np.einsum("kin,kn,kjn->kij", U0, f0, np.conj(U0))
    J = np.zeros((len(t), table.dim))
    _, dH = _h_and_v(table, k - q * A[0])
    J[0] = [q * np.real(np.einsum("k,kij,kji->", wk, rho, dH[a])) for a in range(table.dim)]
    for i in range(len(t) - 1):
        Hm, _ = _h_and_v(table, k - q * A[2 * i + 1])                 # midpoint Hamiltonian
        e, U = np.linalg.eigh(Hm)
        rb = np.conj(np.swapaxes(U, -1, -2)) @ rho @ U                # band basis at the midpoint
        ph = np.exp(-1j * (e[:, :, None] - e[:, None, :]) * h)
        if gamma:
            ph = np.where(_multiplet_mask(e, tol), ph, ph * np.exp(-gamma * h))
        rho = U @ (rb * ph) @ np.conj(np.swapaxes(U, -1, -2))
        _, dH = _h_and_v(table, k - q * A[2 * i + 2])
        J[i + 1] = [q * np.real(np.einsum("k,kij,kji->", wk, rho, dH[a])) for a in range(table.dim)]
    # after the pulse: band basis at the final vector potential
    Hf, dHf = _h_and_v(table, k - q * A[-1])
    e, U = np.linalg.eigh(Hf)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    rb = Ud @ rho @ U
    same = _multiplet_mask(e, tol)
    inj, tail = np.zeros(table.dim), np.zeros(table.dim)
    for a in range(table.dim):
        vb = Ud @ dHf[a] @ U                                          # v_nm
        X = rb * np.swapaxes(vb, -1, -2)                              # rho_nm v_mn
        inj[a] = q * np.real(np.einsum("k,knm->", wk, np.where(same, X, 0.0)))
        # rho_nm(t) = rho_nm e^{-(i (e_n - e_m) + gamma) t'}: int_0^inf = rho_nm / (i (e_n - e_m) + gamma)
        den = 1j * (e[:, :, None] - e[:, None, :]) + gamma
        tail[a] = q * np.real(np.einsum("k,knm->", wk, np.where(same, 0.0, X / np.where(same, 1.0, den))))
    wts = np.full(len(t), h)
    wts[0] *= 0.5
    wts[-1] *= 0.5
    charge = wts @ J + tail
    return dict(t=t, J=J, injection=inj, tail=tail, charge=charge, rho=rho, A=A[::2])


def pulse_field(E0, omega, tau, direction=(1.0, 0.0), t0=0.0):
    """E(t) = 2 E0 e^{-(t - t0)^2 / 2 tau^2} cos(omega (t - t0)) along `direction`: the field E e^{-i w t} + c.c. of
    photogalvanic with the envelope E = E0 e^{-(t - t0)^2 / 2 tau^2}."""
    d = np.asarray(direction, float)
    return lambda x: 2 * E0 * np.exp(-0.5 * ((x - t0) / tau) ** 2) * np.cos(omega * (x - t0)) * d


def second_order_pulse(table, t, E0, omega, tau, direction=(1.0, 0.0), **kw):
    """The second-order part of optical_bloch for the pulse_field: (run(+E0) + run(-E0)) / 2 - equilibrium for J,
    injection, tail and charge (odd orders cancel exactly).  The equilibrium current sum_k f_n v_n vanishes in the
    continuum but not exactly on a finite grid when E(k) != E(-k) (broken time reversal, e.g. a PT antiferromagnet):
    it is subtracted.  Returns the same dict (without rho) and the linear part 'J_linear'."""
    runs = [optical_bloch(table, t, field=pulse_field(s * E0, omega, tau, direction), **kw) for s in (1.0, -1.0)]
    J0 = equilibrium_current(table, **{x: kw[x] for x in ("k", "weights", "N", "shift", "box", "mu", "T", "tol")
                                       if x in kw})
    out = {key: 0.5 * (runs[0][key] + runs[1][key]) for key in ("J", "injection", "tail", "charge")}
    out["J"] = out["J"] - J0[None, :]
    out["injection"] = out["injection"] - J0
    out["charge"] = out["charge"] - J0 * (t[-1] - t[0])
    out["t"] = runs[0]["t"]
    out["J_linear"] = 0.5 * (runs[0]["J"] - runs[1]["J"])
    out["equilibrium"] = J0
    return out


def equilibrium_current(table, k=None, weights=None, N=60, shift=0.0, box=None, mu=0.0, T=0.0, tol=1e-8):
    """q int[dk] sum_n f_n v_n on the k points (zero in the continuum; a grid remainder when E(k) != E(-k))."""
    if k is None:
        k, weights = table.grid(N, shift, box)
    k = np.asarray(k, float).reshape(-1, table.dim)
    wk = np.broadcast_to(np.asarray(weights, float), (len(k),))
    H, dH = _h_and_v(table, k)
    e, U = np.linalg.eigh(H)
    f = fermi(e - mu, T) if T > 0 else np.where(e < mu, 1.0, np.where(e > mu, 0.0, 0.5))
    Ud = np.conj(np.swapaxes(U, -1, -2))
    return np.array([table.charge * np.real(np.einsum("k,kn,knn->", wk, f, Ud @ dH[a] @ U))
                     for a in range(table.dim)])


def pulse_references(table, omega, tau, E0, components, mu=0.0, T=0.0, N=60, shift=0.0, box=None, k=None,
                     weights=None):
    """Golden-rule references of second_order_pulse from photogalvanic (Gaussian delta of width 1/(sqrt 2 tau)):
    {key 'abb': (injection current eta^{abb} E0^2 sqrt(pi) tau, shift charge 2 sigma^{abb} E0^2 sqrt(pi) tau)}."""
    from . import photogalvanic as PG
    s = 1.0 / (np.sqrt(2.0) * tau)
    kw = dict(mu=mu, T=T, N=N, shift=shift, box=box, broadening=s, kind="gaussian", k=k, weights=weights)
    inj = PG.injection_current(table, [omega], **kw)["eta"][0]
    sh = PG.shift_tensor(table, [omega], **kw)["chi"][0]
    fac = E0 ** 2 * np.sqrt(np.pi) * tau
    out = {}
    for c in components:
        a, b, cc = ("xyz".index(x) for x in c)
        out[c] = (float(np.real(inj[a, b, cc])) * fac, float(np.real(sh[a, b, cc])) * fac)
    return out
