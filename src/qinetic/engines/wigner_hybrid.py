"""
Matrix Wigner equation for hybridized bosonic bands with component-resolved damping (magnon polarons and any other
hybrid of species that scatter differently), linear response, exact in the wave vector q of the perturbation.
The continuum, point-by-point counterpart of engines/wigner.py (whose WignerGrid is two-dimensional and lattice
based): here every k point carries a small d x d Bloch matrix in a FIXED component basis (e.g. magnon, u_x, u_y, u_z),
supplied by the caller at k + q/2 and k - q/2, and the collision operator acts inside each Wigner pair.

EQUATION (number basis, Hermitian H(k) in rad/s; N_q(k) = <psi_{k+q/2} psi^dag_{k-q/2}>)
        -i omega N_q + i (H_+ N_q - N_q H_-) + (1/2) (G_+ * N_q + N_q * G_-) = (1/2) (G_+ * N_loc + N_loc * G_-) + S_q
with H_+- = H(k +- q/2).  In the mixed eigenbasis Nt = T_+^dag N T_- (H_+- = T_+- diag(L_+-) T_+-^dag):
        (-i omega + i (L_+m - L_-n)) Nt_mn + (1/2) sum_b Gc_+[m, b] Nt_bn + (1/2) sum_a Nt_ma Gc_-[n, a]^* = Rt_mn,
the collision kernel being the out-scattering (Redfield) part of the Born-Markov collision integral of
D. Culcer, A. Sekine and A. H. MacDonald, PRB 96, 035106 (2017), Eq. (9) (engines/wigner.py FullCollision):
        J[N]_mn = -pi sum <W_ma W_ab N_bn d(L_a - L_b) + N_ma W_ab W_bn d(L_a - L_b)> + in-scattering,
for scatterers that act on one component l at a time (magnetic disorder on the magnon, elastic disorder on the
phonon polarizations, or any bath coupled to one component).  Averaged over the disorder it gives the Hermitian
operator valued rate
        G(omega)_mb = sum_l r_l(omega) (T^dag P_l T)_mb,      Gc[m, b] = G(L_b)_mb   (the energy of the state N acts on),
r_l(omega) the golden-rule rate of component l at frequency omega (2 pi X_l rho_l(omega), Flebus et al. Eq. (31)) and
P_l the projector on that component.  Its diagonal Gc[n, n] = sum_l |<l|n>|^2 r_l(L_n) is the polaron rate of the
golden rule (B. Flebus et al., PRB 95, 144420 (2017), Eq. (31)); its off-diagonal part couples populations and
coherences (non-secular).  The in-scattering of s-wave (isotropic) disorder does not contribute to responses odd in k
(currents driven by a gradient: the angular average of the in-scattered distribution vanishes), which is why the
Boltzmann lifetimes of Flebus et al. carry no vertex correction; it is dropped here (Known limitation for even drives).

Three levels of the same equation (mode):
  'full'         the whole d^2 x d^2 Liouvillian of each pair: coherences, populations and their coupling through the
                 off-diagonal damping;
  'secular'      coherences with the relaxation-time rates (Gamma_+m + Gamma_-n) / 2 and no population-coherence
                 coupling: the Wigner transport equation of M. Simoncelli, N. Marzari and F. Mauri, Nat. Phys. 15, 809
                 (2019), PRX 12, 041011 (2022);
  'populations'  coherences dropped: the Boltzmann equation of the hybrid bands (Flebus et al.), rates Gamma_n.
For well separated bands (|L_m - L_n| >> Gamma) the three coincide up to O(Gamma / Delta)^2; when the hybridization
gap Delta is comparable to the broadening the band picture fails and only 'full' recovers the decoupled limit
(Gamma >> Delta: the uncoupled species, whatever the rates of the components; tests).

Drives (q -> 0): a gradient of a statistical parameter, S = -(1/2) {V_a, X} with X = diag(x_n) the derivative of the
equilibrium occupation (x_n = -df/de for a chemical potential, (hbar L_n / T)(-df/de) for the temperature): solve_gradient.
Finite q: a bath (temperature) profile, relaxation to the local equilibrium N_loc = X at the midpoint k (Weyl), no
source: solve_pair with R = (1/2)(Gc_+ Xt + Xt Gc_-^dag).

Parallel: every point is independent; solve() cuts the points into blocks (parallel.pmap, identical numbers for any
number of workers: each block is solved exactly as in one call).
"""
import numpy as np

from .. import parallel

__all__ = ["eigh_sorted", "component_rates", "liouvillian", "solve", "gradient_source", "trace_observable",
           "mixed", "MODES"]

MODES = ("full", "secular", "populations")
_BLOCK = 4096


def eigh_sorted(H):
    """Eigenvalues (ascending) and unitary eigenvectors (columns) of Hermitian H (..., d, d)."""
    return np.linalg.eigh(H)


def mixed(Tp, X, Tm):
    """T_+^dag X T_- (the mixed basis of a Wigner pair)."""
    return np.conj(np.swapaxes(Tp, -1, -2)) @ X @ Tm


def component_rates(T, projectors, rates):
    """Gc[m, b] = sum_l rates[..., l, b] (T^dag P_l T)_mb: the damping operator in the eigenbasis, evaluated at the
    energy of the column state.  T (..., d, d), projectors (..., n_l, d, d), rates (..., n_l, d) = r_l(L_b)."""
    Pt = np.einsum("...im,...lij,...jb->...lmb", np.conj(T), projectors, T, optimize=True)
    return np.einsum("...lmb,...lb->...mb", Pt, rates)


def liouvillian(Lp, Lm, Gp, Gm, omega=0.0, mode="full"):
    """d^2 x d^2 matrix A of each point (row-major vec index m d + n) with
        (A Nt)_mn = (-i omega + i (Lp_m - Lm_n)) Nt_mn + (1/2) sum_b Gp[m, b] Nt_bn + (1/2) sum_a Nt_ma conj(Gm[n, a]).
    Lp, Lm (..., d); Gp, Gm (..., d, d) = component_rates at k + q/2 and k - q/2.  mode as in the module text."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    d = Lp.shape[-1]
    shape = Lp.shape[:-1]
    shift = -1j * omega + 1j * (Lp[..., :, None] - Lm[..., None, :])
    eye = np.eye(d)
    if mode == "full":
        GR, GLt = Gp, np.conj(Gm)                          # (N Gc_-^dag)_mn = sum_a N_ma conj(Gm[n, a])
    else:
        GR = np.diagonal(Gp, axis1=-2, axis2=-1)[..., :, None] * eye
        GLt = np.conj(np.diagonal(Gm, axis1=-2, axis2=-1))[..., :, None] * eye
    A = 0.5 * (np.einsum("...ab,cd->...acbd", GR, eye) + np.einsum("ab,...cd->...acbd", eye, GLt))
    A = A.reshape(shape + (d * d, d * d)).astype(complex)
    idx = np.arange(d * d)
    A[..., idx, idx] += shift.reshape(shape + (d * d,))
    if mode == "populations":                              # keep only the population rows and columns
        keep = np.eye(d, dtype=bool).ravel()
        A[..., ~keep, :] = 0.0
        A[..., :, ~keep] = 0.0
        A[..., ~keep, ~keep] = 1.0
    return A


def _solve_block(Lp, Lm, Gp, Gm, R, omega, mode):
    d = Lp.shape[-1]
    A = liouvillian(Lp, Lm, Gp, Gm, omega, mode)
    nr = R.shape[1]                                        # R (P, n_rhs, d, d)
    rhs = np.moveaxis(R.reshape(R.shape[0], nr, d * d), 1, 2)
    if mode == "populations":
        keep = np.eye(d, dtype=bool).ravel()
        rhs = np.where(keep[None, :, None], rhs, 0.0)
    x = np.linalg.solve(A, rhs)
    return np.moveaxis(x, 2, 1).reshape(R.shape)


def solve(Lp, Lm, Gp, Gm, R, omega=0.0, mode="full", workers=None, block=_BLOCK):
    """Nt (P, n_rhs, d, d) of A Nt = R at every point; R (P, n_rhs, d, d) in the mixed basis.  Blocks of points on
    parallel.pmap (each block solved as in one call: the numbers do not depend on the workers)."""
    P = Lp.shape[0]
    nb = max(1, int(np.ceil(P / block)))
    sl = [parallel.split(P, nb, i) for i in range(nb)]
    f = lambda s: _solve_block(Lp[s], Lm[s], Gp[s], Gm[s], R[s], omega, mode)
    parts = [f(s) for s in sl] if nb == 1 else parallel.pmap(f, sl, workers=workers)
    return np.concatenate(parts)


def gradient_source(Vt, x):
    """S = -(1/2) {V, diag(x)} in the eigenbasis: -(1/2) Vt_mn (x_m + x_n); Vt (..., d, d), x (..., d)."""
    return -0.5 * Vt * (x[..., :, None] + x[..., None, :])


def trace_observable(Ot, Nt):
    """Tr[O N] = sum_mn Ot_nm Nt_mn with Ot = T_-^dag O T_+ (for q = 0: the eigenbasis matrix of O)."""
    return np.einsum("...nm,...mn->...", Ot, Nt)
