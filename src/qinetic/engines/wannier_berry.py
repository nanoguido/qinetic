"""
Intrinsic anomalous Hall conductivity of a Wannier-interpolated model with its full position matrix
(inputs.fleur.WannierModel), by the Wannier interpolation of Wang, Yates, Souza and Vanderbilt, PRB 74, 195118 (2006).

In the Wannier gauge (O(k) = sum_R e^{ik.R} O(R)) the Hamiltonian H(k), its derivatives H_a = dH/dk_a, the Berry
connection of the Wannier basis A_a(k) = sum_R e^{ik.R} <m0|r_a|nR> and its curl
Omega_bar_ab(k) = sum_R e^{ik.R} i (R_a A_b(R) - R_b A_a(R)) are rotated by the eigenvectors U(k) of H(k) (the
Hamiltonian gauge, an overbar for W quantities rotated by U).  With D_a,nm = (U^+ H_a U)_nm / (E_m - E_n)
(WYSV Eq. (24)), the Berry curvature of band n is (WYSV Eq. (27))

    Omega_ab,n = Omega_bar_ab,nn - [D_a, A_b]_nn + [D_b, A_a]_nn - i [D_a, D_b]_nn,

and summed over the occupied bands (f_n = theta(E_F - E_n), T = 0) only occupied-empty pairs survive:

    sum_n f_n Omega_ab,n = sum_n f_n Omega_bar_ab,nn                                     (J0)
                         - sum_nm (f_n - f_m) (D_a,nm A_b,mn - D_b,nm A_a,mn)            (J1)
                         - i sum_nm (f_n - f_m) D_a,nm D_b,mn                              (J2)

(the three terms of Wannier90's berry.F90, Lopez et al. PRB 85, 014435 (2012) Eq. (51)).  The conductivity is

    sigma_ab = -(e^2 / hbar) (1 / (N_k V)) sum_k sum_n f_n Omega_ab,n,     S/cm for Omega in A^2 and V in A^3,

the convention of Wannier90 (components returned as sigma_yz, sigma_zx, sigma_xy, i.e. sigma_x, sigma_y, sigma_z).
The k mesh is k = (i, j, l) / n in reduced coordinates (no shift); a sweep of Fermi energies (rigid band) costs
little more than one, because the Fourier sums and the diagonalisation do not depend on E_F.
"""
import numpy as np

from .. import parallel

E_CHARGE = 1.602176634e-19
HBAR = 1.054571817e-34
_PAIRS = ((1, 2), (2, 0), (0, 1))                                # (a, b) of Omega_x, Omega_y, Omega_z


def _mesh_points(mesh, start, stop):
    n1, n2, n3 = mesh
    idx = np.arange(start, stop)
    i, rem = np.divmod(idx, n2 * n3)
    j, l = np.divmod(rem, n3)
    return np.stack([i / n1, j / n2, l / n3], axis=1)


def _kernel(k, data, efs, per_k=False):
    """J0, J1, J2 for every Fermi energy: (nef, 3 terms, 3 components) summed over k (or per k: (nk, nef, 3, 3))."""
    irvec, Rc, Hf, Af = data["irvec"], data["Rc"], data["Hf"], data.get("Af")
    nw = int(round(np.sqrt(Hf.shape[1])))
    nk = len(k)
    ph = np.exp(2j * np.pi * k @ irvec.T)                       # (nk, nR)
    H = (ph @ Hf).reshape(nk, nw, nw)
    E, U = np.linalg.eigh(H)
    Ud = np.conj(np.swapaxes(U, 1, 2))
    rot = lambda X: Ud @ X.reshape(nk, nw, nw) @ U              # noqa: E731
    V = [rot((ph * (1j * Rc[:, a])) @ Hf) for a in range(3)]
    dE = E[:, None, :] - E[:, :, None]                          # E_m - E_n at [n, m]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.abs(dE) > 1e-12, 1.0 / dE, 0.0)
    D = [v * inv for v in V]
    if Af is not None:
        A = [rot(ph @ Af[a]) for a in range(3)]
        Ob = []
        for a, b in _PAIRS:
            X = 1j * ((ph * Rc[:, a]) @ Af[b] - (ph * Rc[:, b]) @ Af[a])
            Ob.append(np.real(np.einsum("kin,kij,kjn->kn", np.conj(U), X.reshape(nk, nw, nw), U)))
    P, Q = [], []
    for c, (a, b) in enumerate(_PAIRS):
        if Af is not None:
            P.append(D[a] * np.swapaxes(A[b], 1, 2) - D[b] * np.swapaxes(A[a], 1, 2))
        Q.append(D[a] * np.swapaxes(D[b], 1, 2))
    out = np.zeros((nk, len(efs), 3, 3)) if per_k else np.zeros((len(efs), 3, 3))
    for ie, ef in enumerate(efs):
        f = (E < ef).astype(float)                               # (nk, nw)
        w = f[:, :, None] - f[:, None, :]                        # f_n - f_m
        for c in range(3):
            j2 = np.real(-1j * np.sum(w * Q[c], axis=(1, 2)))
            if Af is not None:
                j0 = np.sum(f * Ob[c], axis=1)
                j1 = np.real(-np.sum(w * P[c], axis=(1, 2)))
            else:
                j0 = j1 = np.zeros(nk)
            if per_k:
                out[:, ie, 0, c], out[:, ie, 1, c], out[:, ie, 2, c] = j0, j1, j2
            else:
                out[ie, 0, c], out[ie, 1, c], out[ie, 2, c] = j0.sum(), j1.sum(), j2.sum()
    return out


def _data(model):
    nR, nw = len(model.irvec), model.nw
    d = {"irvec": model.irvec.astype(float), "Rc": model.Rcart, "Hf": np.ascontiguousarray(model.H_R.reshape(nR, nw * nw))}
    if model.A_R is not None and np.any(model.A_R):
        d["Af"] = np.ascontiguousarray(np.moveaxis(model.A_R, 1, 0).reshape(3, nR, nw * nw))
    return d


def berry_curvature(model, k, fermi_energy):
    """Berry curvature summed over the bands below fermi_energy at the reduced k points (nk, 3), Angstrom^2:
    components (Omega_x, Omega_y, Omega_z) = (Omega_yz, Omega_zx, Omega_xy)."""
    k = np.atleast_2d(np.asarray(k, float))
    return _kernel(k, _data(model), [float(fermi_energy)], per_k=True)[:, 0].sum(axis=1)


def anomalous_hall(model, mesh, fermi_energies, workers=None, chunk=500):
    """
    sigma (S/cm) of the WannierModel on the mesh n (int) or (n1, n2, n3), for every Fermi energy (eV).
    Returns {'fermi_energy', 'sigma' (nef, 3): sigma_yz, sigma_zx, sigma_xy, 'terms' (nef, 3, 3): sigma of J0, J1,
    J2, 'imf' (nef, 3): the k-averaged curvature sum (Angstrom^2), 'mesh', 'volume'}.
    The k mesh is cut in chunks of `chunk` points run by parallel.pmap (workers: parallel.workers()); the chunk sums
    are added in mesh order, so the result does not depend on the number of workers.
    """
    mesh = (int(mesh),) * 3 if np.ndim(mesh) == 0 else tuple(int(x) for x in mesh)
    efs = np.atleast_1d(np.asarray(fermi_energies, float))
    nk = int(np.prod(mesh))
    bounds = [(a, min(a + chunk, nk)) for a in range(0, nk, chunk)]
    shared = _data(model)

    def run(b, data):
        return _kernel(_mesh_points(mesh, *b), data, efs)

    parts = parallel.pmap(run, bounds, workers=workers, shared=shared, chunksize=1)
    tot = np.zeros((len(efs), 3, 3))
    for p in parts:
        tot += p
    tot /= nk
    fac = -1e8 * E_CHARGE ** 2 / (HBAR * model.volume)
    return {"fermi_energy": efs, "sigma": tot.sum(axis=1) * fac, "terms": tot * fac, "imf": tot.sum(axis=1),
            "mesh": mesh, "volume": model.volume}
