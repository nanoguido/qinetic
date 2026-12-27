"""
Single-q spirals in the rotating frame (incommensurate orders without a magnetic supercell).

Order.  The spin of basis site i in cell R is

    S_i(R) = S R_n(Q . (R + r_i)) d_i ,

with R_n(phi) the rotation by phi about the unit axis n, Q the ordering wave vector and d_i the direction of site i in
the rotating frame (perpendicular to n for a flat spiral, tilted towards n for a cone).

Rotating frame.  Writing S_i(R) = R_n(theta_i(R)) S~_i(R), the bond term becomes

    S_i^T J S_j = S~_i^T  R_n(theta_i)^T J R_n(theta_i)  R_n(Q . d_ij)  S~_j ,     d_ij = r_j + R - r_i .

For a Hamiltonian invariant under rotations about n (Heisenberg exchange, DMI along n, field and easy axis along n)
R_n^T J R_n = J and the rotated problem is translation invariant on the chemical cell: a bosonic BdG model with one
boson per chemical site, built by noncollinear.build_model with the tensors J R_n(Q . d) (exact).  Otherwise the
position-dependent part couples k to k +- Q, +-2Q, ... and is dropped: J is replaced by its average over the
rotation angle, <R_n^T J R_n>, the single-ion term by its axial average and the field by its component along n.
This is the treatment of S. Toth and B. Lake, J. Phys.: Condens. Matter 27, 166002 (2015), Sec. 4 (SpinW), which
also shows that the laboratory-frame correlation function contains the rotating-frame modes at k and k +- Q
(their Eq. (40)): see lab_branches.

Classical conditions: the rotating-frame directions d_i must be a stationary point at fixed Q (checked by
build_model) and Q must be stationary, dE/dQ = 0 (checked here); optimal_q minimizes E(Q).

Closed form for a Bravais lattice with exchange J_delta and DMI D_delta n (bond i -> i + delta), flat spiral in the
plane perpendicular to n (Rastelli, Reatto, Lindgard, J. Phys. C 12, 1483 (1979) for the Heisenberg helix; Toth and
Lake Eq. (44)):

    omega_k = S sqrt( (J_k - L_Q) ( (L_{Q+k} + L_{Q-k})/2 - L_Q ) ),
    J_k = sum_delta J_delta cos(k.delta),   L_q = sum_delta [J_delta cos(q.delta) + D_delta sin(q.delta)],

with the sum over all neighbours delta (both directions) and Q the minimum of L_q (see helix_dispersion).
"""
import numpy as np

from . import noncollinear as NC


# ------------------------------------------------------------------ rotations
def rotation(axis, phi):
    """Rotation matrix by the angle phi about the unit axis (Rodrigues)."""
    n = np.asarray(axis, float); n = n / np.linalg.norm(n)
    nx = np.array([[0.0, -n[2], n[1]], [n[2], 0.0, -n[0]], [-n[1], n[0], 0.0]])
    return np.cos(phi) * np.eye(3) + np.sin(phi) * nx + (1.0 - np.cos(phi)) * np.outer(n, n)


def axial_average(X, axis, m=8):
    """<R_n(t)^T X R_n(t)> over the angle t: the part of the tensor X invariant under rotations about n.
    The integrand has harmonics up to 2t, so m >= 5 equally spaced angles give the exact average."""
    return sum(rotation(axis, t).T @ X @ rotation(axis, t) for t in 2 * np.pi * np.arange(m) / m) / m


def is_axially_invariant(X, axis, tol=1e-12):
    return np.max(np.abs(axial_average(X, axis) - X)) <= tol * max(1.0, np.max(np.abs(X)))


# ------------------------------------------------------------------ the rotating frame
def rotating_frame_bonds(lat, bonds, Q, axis):
    """Bonds of the rotating frame: tensor <R^T J R> R_n(Q . d_ij) for every ordered bond (exact for invariant J)."""
    Q = np.asarray(Q, float)
    out = []
    for b in bonds:
        d = lat.bond_vector(b.i, b.j, *b.R)
        out.append(NC.Bond(b.i, b.j, b.R, axial_average(b.Jt, axis) @ rotation(axis, Q @ d)))
    return out


def rotating_frame_onsite(lat, S, K, axes, B, axis):
    """Single-ion terms and field of the rotating frame (axial averages): K (S.u)^2 -> K (u_par^2 - u_perp^2/2) (S.n)^2
    + const, B -> (B.n) n.  Returns (K_eff (n,) or None, B_eff (n, 3) or None)."""
    n = np.asarray(axis, float); n = n / np.linalg.norm(n)
    Keff = None
    terms = NC.anisotropy_terms(K, axes, lat.n)
    if terms:
        Keff = np.zeros(lat.n)
        for Kt, ut in terms:
            up = ut @ n
            Keff += Kt * (up ** 2 - 0.5 * (1.0 - up ** 2))
    Beff = None
    if B is not None:
        Bv = np.broadcast_to(np.asarray(B, float), (lat.n, 3))
        Beff = np.outer(Bv @ n, n)
    return Keff, Beff


def spiral_energy(lat, dirs, bonds, S, Q, axis, K=None, axes=None, B=None):
    """Classical energy per chemical cell of the spiral (rotating-frame directions dirs, wave vector Q)."""
    Ke, Be = rotating_frame_onsite(lat, S, K, axes, B, axis)
    return NC.classical_energy(lat, np.asarray(dirs, float), rotating_frame_bonds(lat, bonds, Q, axis), S,
                               Ke, None if Ke is None else np.tile(axis, (lat.n, 1)), Be)


def q_gradient(lat, dirs, bonds, S, Q, axis, K=None, axes=None, B=None, h=1e-5):
    """dE/dQ (Cartesian, per chemical cell) at fixed rotating-frame directions (central differences)."""
    Q = np.asarray(Q, float)
    e = lambda q: spiral_energy(lat, dirs, bonds, S, q, axis, K, axes, B)
    return np.array([(e(Q + h * u) - e(Q - h * u)) / (2 * h) for u in np.eye(2)])


def relax_spiral(lat, dirs, bonds, S, Q, axis, K=None, axes=None, B=None, tol=1e-11):
    """Minimize the rotating-frame directions at fixed Q.  Returns (dirs, E per cell)."""
    Ke, Be = rotating_frame_onsite(lat, S, K, axes, B, axis)
    rb = rotating_frame_bonds(lat, bonds, Q, axis)
    ax = None if Ke is None else np.tile(axis, (lat.n, 1))
    field = lambda d: NC.classical_field(lat, d, rb, S, Ke, ax, Be)
    energy = lambda d: NC.classical_energy(lat, d, rb, S, Ke, ax, Be)
    d, E, _ = NC.minimize_spins(field, energy, dirs, tol=tol, kick=0.0)
    return d, E


def optimal_q(lat, bonds, S, axis, dirs=None, K=None, axes=None, B=None, ngrid=24, relax=False):
    """Wave vector of the lowest spiral, E(Q) minimized over the zone: coarse grid of ngrid x ngrid points, then
    Nelder-Mead from the best one.  dirs: rotating-frame directions (default: every site along e1, perpendicular
    to n); relax = True relaxes them at every Q (cells with several sites).  Returns (Q, dirs, E per cell)."""
    from scipy.optimize import minimize
    n = np.asarray(axis, float); n = n / np.linalg.norm(n)
    if dirs is None:
        e1 = NC.local_frame(n)[0]
        dirs = np.tile(e1, (lat.n, 1))
    dirs = np.asarray(dirs, float)

    def E(q):
        if relax:
            return relax_spiral(lat, dirs, bonds, S, q, n, K, axes, B)[1]
        return spiral_energy(lat, dirs, bonds, S, q, n, K, axes, B)
    u = (np.arange(ngrid) + 0.5) / ngrid
    grid = [a * lat.b1 + b * lat.b2 for a in u for b in u]
    q0 = min(grid, key=E)
    res = minimize(lambda q: E(q), q0, method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-15, maxiter=20000))
    Q = res.x
    if not relax:                                   # polish: Newton on dE/dQ = 0 (the minimum of a flat E(Q) is
        for _ in range(6):                          # located to ~1e-8 only; the root of the gradient to ~1e-11)
            gq = q_gradient(lat, dirs, bonds, S, Q, n, K, axes, B)
            h = 1e-4
            Hs = np.column_stack([(q_gradient(lat, dirs, bonds, S, Q + h * u, n, K, axes, B)
                                   - q_gradient(lat, dirs, bonds, S, Q - h * u, n, K, axes, B)) / (2 * h)
                                  for u in np.eye(2)])
            step = np.linalg.lstsq(Hs, gq, rcond=1e-8)[0]
            if E(Q - step) > E(Q) + 1e-14 * max(1.0, abs(E(Q))):
                break
            Q = Q - step
            if np.linalg.norm(step) < 1e-13:
                break
    if relax:
        dirs, Emin = relax_spiral(lat, dirs, bonds, S, Q, n, K, axes, B)
    else:
        Emin = E(Q)
    return Q, dirs, float(Emin)


# ------------------------------------------------------------------ model
def build_spiral_model(lat, dirs, Q, axis, S, bonds, K=None, axes=None, B=None, quantum_anisotropy=True,
                       name="spiral", tol=1e-6, check_q=True, qtol=1e-5):
    """
    Bosonic BdG model of the single-q spiral in the rotating frame, on the chemical cell (one boson per site).

    dirs  : rotating-frame directions d_i (n x 3); the laboratory direction of site i in cell R is R_n(Q.(R+r_i)) d_i
    Q     : ordering wave vector (Cartesian, 2-vector);   axis: rotation axis n
    bonds, K, axes, B : as in noncollinear.build_model (laboratory frame)
    Raises ValueError if the directions are not stationary at fixed Q (relative torque > tol), or (check_q) if
    |dE/dQ| |b| / (S^2 max|J| n) > qtol.
    The model carries extra['spiral'] = dict(Q, axis, exact): exact is False when parts of the Hamiltonian that are
    not invariant about n were averaged (Toth and Lake's approximation).  Light vertices are not defined (None).
    """
    n = np.asarray(axis, float); n = n / np.linalg.norm(n)
    Q = np.asarray(Q, float)
    exact = all(is_axially_invariant(b.Jt, n) for b in bonds)
    for Kt, ut in NC.anisotropy_terms(K, axes, lat.n):
        exact &= bool(np.all((np.abs(Kt) < 1e-15) | (np.abs(np.abs(ut @ n) - 1.0) < 1e-12)))
    if B is not None:
        Bv = np.broadcast_to(np.asarray(B, float), (lat.n, 3))
        exact &= bool(np.allclose(Bv - np.outer(Bv @ n, n), 0.0))
    if check_q:
        gQ = q_gradient(lat, dirs, bonds, S, Q, n, K, axes, B)
        scale = S ** 2 * max(max(np.max(np.abs(b.Jt)) for b in bonds), 1e-300) * lat.n
        grad = np.linalg.norm(gQ) * max(np.linalg.norm(lat.b1), np.linalg.norm(lat.b2)) / scale
        if grad > qtol:
            raise ValueError(f"Q is not a stationary point of the spiral energy (|dE/dQ| |b| / S^2 J = {grad:.3g}); "
                             "use optimal_q")
    Ke, Be = rotating_frame_onsite(lat, S, K, axes, B, n)
    model = NC.build_model(lat, dirs, S, rotating_frame_bonds(lat, bonds, Q, n), K=Ke,
                           axes=None if Ke is None else np.tile(n, (lat.n, 1)), B=Be,
                           quantum_anisotropy=quantum_anisotropy, name=name, spin_axis=n, tol=tol)
    model.light = None
    model.extra["spiral"] = dict(Q=Q, axis=n, exact=bool(exact))
    return model


def bdg_energies(model, k):
    """Positive para-unitary eigenvalues (ascending) of the BdG model at the points k (..., 2), from eig(eta H);
    works at Goldstone points where Colpa's Cholesky step fails."""
    H = model["H"](np.asarray(k, float))
    ev = np.linalg.eigvals(np.einsum("ij,...jk->...ik", model["metric"], H))
    ev = np.sort(ev.real, -1)
    return ev[..., ev.shape[-1] // 2:]


def lab_branches(model, k):
    """The three rotating-frame branches omega(k), omega(k + Q), omega(k - Q) that appear in the laboratory-frame
    spin correlation function (Toth and Lake, Eq. (40)): (..., 3 n) sorted, with n the number of chemical sites."""
    Q = model.extra["spiral"]["Q"]
    k = np.asarray(k, float)
    return np.sort(np.concatenate([bdg_energies(model, k), bdg_energies(model, k + Q), bdg_energies(model, k - Q)],
                                  -1), -1)


# ------------------------------------------------------------------ closed forms (Bravais lattice, one site)
def helix_lambda(q, deltas, J, D=None):
    """L_q = sum_delta [J_delta cos(q.delta) + D_delta sin(q.delta)] over all neighbour vectors (both directions);
    D_delta: DMI component along the rotation axis for the bond i -> i + delta (odd in delta)."""
    q = np.asarray(q, float); deltas = np.asarray(deltas, float)
    ph = np.einsum("...i,di->...d", q, deltas)
    out = np.einsum("...d,d->...", np.cos(ph), np.asarray(J, float))
    if D is not None:
        out = out + np.einsum("...d,d->...", np.sin(ph), np.asarray(D, float))
    return out


def helix_dispersion(k, Q, S, deltas, J, D=None):
    """omega_k = S sqrt((J_k - L_Q)((L_{Q+k} + L_{Q-k})/2 - L_Q)) of the flat spiral (rotating frame)."""
    k = np.asarray(k, float)
    Jk = helix_lambda(k, deltas, J)
    LQ = helix_lambda(Q, deltas, J, D)
    Lp = 0.5 * (helix_lambda(np.asarray(Q) + k, deltas, J, D) + helix_lambda(np.asarray(Q) - k, deltas, J, D))
    return S * np.sqrt(np.clip((Jk - LQ) * (Lp - LQ), 0.0, None))
