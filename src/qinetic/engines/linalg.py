"""
Shared linear algebra of the linearized collision operators: sparse assembly, automatic dense/sparse switch,
conservation-law blocks, factorizations and preconditioned Krylov solvers, and the action of the matrix exponential
for the time evolution.

WHY SPARSE
----------
Every collision operator of the package couples a state only to the states its processes reach: the Gaussian energy
delta (kept within `cutoff` widths) and momentum conservation leave most entries zero.  A dense (P, P) matrix costs
8 P^2 bytes (1.2 GB at P = 12 000) and the dense factorization P^3 / 3 flops; the CSR form costs 12 bytes per
nonzero.  Small problems stay dense (exact LAPACK, the historical path); from P >= SPARSE_MIN (environment variable
QKT_SPARSE_MIN, default 2000) the builders return scipy.sparse CSR matrices.  `sparse=True / False` forces a path.

SOLVERS
-------
* SymmetricSolver: a symmetric positive (semi)definite operator S (the symmetric forms s C of Lifetimes, Omega~ of
  phonon_scattering, the drag operator).  Dense: Cholesky (LU fallback).  Sparse: conjugate gradients with a Jacobi
  (diagonal) preconditioner (M. R. Hestenes and E. Stiefel, J. Res. Natl. Bur. Stand. 49, 409 (1952); Y. Saad,
  "Iterative Methods for Sparse Linear Systems", 2nd ed. (SIAM, 2003), Ch. 6 and 10), relative residual rtol
  (default 1e-13, so that quadratic forms B.x agree with the dense solve to ~1e-12), with a sparse LU (SuperLU) as
  fallback when CG stalls.  Known zero modes (conservation laws: particle number on a connected block, crystal
  momentum of normal processes) are handled by projection: the right-hand side is projected onto the range, and the
  solution onto the complement of the null space.
* GeneralSolver: a non-symmetric operator (C of the Lifetimes without its measure, NormalProcesses).  Dense LU,
  sparse LU (SuperLU) or GMRES with a Jacobi preconditioner (Y. Saad and M. H. Schultz, SIAM J. Sci. Stat. Comput. 7,
  856 (1986)).
* expm_action: e^{-t A} v on a time grid without the eigenvectors (A. H. Al-Mohy and N. J. Higham, SIAM J. Sci.
  Comput. 33, 488 (2011): scipy.sparse.linalg.expm_multiply).

PARALLEL MAPS
-------------
pmap(func, items, ...) forwards to qinetic.parallel.pmap when it exists (process pool, results identical to the
serial loop) and runs the serial loop otherwise.
"""
import os
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SPARSE_MIN = int(os.environ.get("QKT_SPARSE_MIN", "2000"))


# ====================================================================== switch and assembly
def want_sparse(n, sparse=None):
    """Sparse path for an operator of size n: `sparse` when given, else n >= SPARSE_MIN."""
    return bool(sparse) if sparse is not None else n >= SPARSE_MIN


def issparse(A):
    return sp.issparse(A)


def assemble(rows, cols, vals, shape, sparse):
    """Sum of the entries (rows, cols, vals) (duplicates added): CSR when sparse, a dense array otherwise."""
    if np.isscalar(shape):
        shape = (int(shape), int(shape))
    if sparse:
        return sp.csr_matrix((vals, (rows, cols)), shape=shape)
    M = np.zeros(shape)
    np.add.at(M, (rows, cols), vals)
    return M


def accumulate(chunks, shape, sparse):
    """Sum of the matrices of an iterable of (rows, cols, vals) chunks: bounded memory for long process lists."""
    if np.isscalar(shape):
        shape = (int(shape), int(shape))
    out = None
    for r, c, v in chunks:
        part = assemble(r, c, v, shape, sparse)
        out = part if out is None else out + part
    if out is None:
        out = sp.csr_matrix(shape) if sparse else np.zeros(shape)
    return out.tocsr() if sparse else out


def as_format(A, sparse):
    """A converted to CSR (sparse True) or dense (False); unchanged for None."""
    if sparse is None:
        return A
    if sparse:
        return A.tocsr() if sp.issparse(A) else sp.csr_matrix(np.asarray(A))
    return A.toarray() if sp.issparse(A) else np.asarray(A)


def add(A, B):
    """A + B for any mix of dense and sparse (sparse + sparse stays sparse, a dense term makes it dense)."""
    if sp.issparse(A) and sp.issparse(B):
        return (A + B).tocsr()
    if sp.issparse(A):
        A, B = B, A
    return np.asarray(A) + (B.toarray() if sp.issparse(B) else B)


def diag_matrix(d, sparse):
    return sp.diags(np.asarray(d, float), format="csr") if sparse else np.diag(np.asarray(d, float))


def diagonal(A):
    return A.diagonal() if sp.issparse(A) else np.diag(A).copy()


def scale(A, left=None, right=None):
    """diag(left) A diag(right) (either may be None)."""
    if sp.issparse(A):
        out = A.tocsr()
        if left is not None:
            out = sp.diags(left) @ out
        if right is not None:
            out = out @ sp.diags(right)
        return out.tocsr()
    out = np.asarray(A)
    if left is not None:
        out = left[:, None] * out
    if right is not None:
        out = out * right[None, :]
    return out


def symmetrize(A):
    """(A + A^T) / 2."""
    if sp.issparse(A):
        return (0.5 * (A + A.T)).tocsr()
    return 0.5 * (A + A.T)


def submatrix(A, idx, jdx=None):
    jdx = idx if jdx is None else jdx
    if sp.issparse(A):
        return A.tocsr()[idx][:, jdx]
    return A[np.ix_(idx, jdx)]


def row_sums(A):
    return np.asarray(A.sum(axis=1)).ravel()


def abs_max(A):
    if sp.issparse(A):
        return float(abs(A).max()) if A.nnz else 0.0
    return float(np.max(np.abs(A))) if A.size else 0.0


def nbytes(A):
    """Memory of a dense or CSR matrix (bytes)."""
    if sp.issparse(A):
        A = A.tocsr()
        return A.data.nbytes + A.indices.nbytes + A.indptr.nbytes
    return np.asarray(A).nbytes


# ====================================================================== conservation-law blocks
def components(A):
    """Connected components of the coupling graph of A (A != 0): (n_components, labels).  The collision operator is
    block diagonal over them (no process connects two blocks), each block carries its own conservation laws."""
    from scipy.sparse.csgraph import connected_components
    G = (A != 0) if sp.issparse(A) else sp.csr_matrix(A != 0)
    return connected_components(G, directed=False)


def number_conserving_blocks(S, rtol=1e-10):
    """The connected blocks of a symmetric S on which every row sums to zero (the constant vector is a zero mode:
    number conservation).  Returns a list of index arrays."""
    _, label = components(S)
    rs = np.abs(row_sums(S))
    dg = np.abs(diagonal(S))
    order = np.argsort(label, kind="stable")
    bounds = np.flatnonzero(np.diff(label[order])) + 1
    out = []
    for idx in np.split(order, bounds):
        if len(idx) == 0:
            continue
        idx = np.sort(idx)
        if np.max(rs[idx]) <= rtol * max(float(np.max(dg[idx])), 1e-300):
            out.append(idx)
    return out


# ====================================================================== solvers
def _gmres(A, b, M, rtol, maxiter, restart=200):
    try:
        return spla.gmres(A, b, M=M, rtol=rtol, atol=0.0, restart=restart, maxiter=maxiter)
    except TypeError:
        return spla.gmres(A, b, M=M, tol=rtol, atol=0.0, restart=restart, maxiter=maxiter)


def jacobi(A):
    """Diagonal (Jacobi) preconditioner of A as a LinearOperator (zero diagonal entries left alone)."""
    d = diagonal(A)
    inv = np.where(np.abs(d) > 0, 1.0 / np.where(np.abs(d) > 0, d, 1.0), 1.0)
    return spla.LinearOperator(A.shape, matvec=lambda x: inv * x.ravel(), dtype=float)


def _orthonormal(N, weight=None):
    """Columns of N orthonormal in the plain inner product (QR)."""
    if N is None or np.size(N) == 0:
        return None
    N = np.asarray(N, float).reshape(len(N), -1)
    Q, R = np.linalg.qr(N)
    keep = np.abs(np.diag(R)) > 1e-12 * max(float(np.max(np.abs(np.diag(R)))), 1e-300)
    return Q[:, keep]


class SymmetricSolver:
    """Solve S x = b for a symmetric positive (semi)definite S (dense or sparse; module text).
    method  'auto' (dense: Cholesky/LU; sparse: CG with Jacobi, sparse LU fallback), 'cholesky', 'lu', 'cg',
            'minres', 'splu'
    null    optional (n, k) basis of known zero modes of S: right-hand sides are projected onto their orthogonal
            complement and the solution is returned orthogonal to them (plain inner product)
    rtol    relative residual of the Krylov solvers."""

    def __init__(self, S, method="auto", null=None, rtol=1e-13, maxiter=None):
        self.n = S.shape[0]
        self.sparse = sp.issparse(S)
        self.Q = _orthonormal(null)
        self.rtol = float(rtol)
        self.maxiter = maxiter or min(max(10 * self.n, 1000), 5000)
        if method == "auto":
            method = "cg" if self.sparse else "cholesky"
        self.method = method
        self.S = S.tocsr() if self.sparse else np.asarray(S)
        self._fac = None
        if method == "cholesky":
            if self.sparse:
                self.S = self.S.toarray()
            try:
                self._fac = ("cho", sla.cho_factor(self.S))
            except np.linalg.LinAlgError:
                self._fac = ("lu", sla.lu_factor(self.S))
        elif method == "lu":
            self._fac = ("lu", sla.lu_factor(self.S.toarray() if self.sparse else self.S))
        elif method == "splu":
            self._fac = ("splu", spla.splu(sp.csc_matrix(self.S), permc_spec="MMD_AT_PLUS_A"))
        elif method in ("cg", "minres"):
            self.M = jacobi(self.S)
        else:
            raise ValueError("method must be 'auto', 'cholesky', 'lu', 'splu', 'cg' or 'minres'")
        self.iterations = []

    def _project(self, x):
        if self.Q is None:
            return x
        return x - self.Q @ (self.Q.T @ x)

    def _krylov(self, b):
        if not np.any(b):
            return np.zeros_like(b)
        count = [0]

        def cb(_):
            count[0] += 1
        if self.method == "cg":
            try:
                x, info = spla.cg(self.S, b, M=self.M, rtol=self.rtol, atol=0.0, maxiter=self.maxiter, callback=cb)
            except TypeError:
                x, info = spla.cg(self.S, b, M=self.M, tol=self.rtol, atol=0.0, maxiter=self.maxiter, callback=cb)
        else:
            try:
                x, info = spla.minres(self.S, b, M=self.M, rtol=self.rtol, maxiter=self.maxiter, callback=cb)
            except TypeError:
                x, info = spla.minres(self.S, b, M=self.M, tol=self.rtol, maxiter=self.maxiter, callback=cb)
        self.iterations.append(count[0])
        if info != 0:                                                  # stalled: sparse direct solve instead
            warnings.warn(f"SymmetricSolver: {self.method} did not reach rtol {self.rtol:g} (info {info}); "
                          "sparse LU instead")
            if not hasattr(self, "_lu"):
                self._lu = spla.splu(sp.csc_matrix(self.S), permc_spec="MMD_AT_PLUS_A")
            x = self._lu.solve(b)
        return x

    def solve(self, B):
        B = np.asarray(B, float)
        one = B.ndim == 1
        Bm = self._project(B.reshape(self.n, -1))
        if self._fac is not None:
            kind, f = self._fac
            X = sla.cho_solve(f, Bm) if kind == "cho" else sla.lu_solve(f, Bm) if kind == "lu" else \
                f.solve(np.ascontiguousarray(Bm))
        else:
            X = np.column_stack([self._krylov(Bm[:, j]) for j in range(Bm.shape[1])])
        X = self._project(X)
        return X[:, 0] if one else X


class GeneralSolver:
    """Solve A x = b for a general square A.  method 'auto' (dense LU; sparse: SuperLU), 'lu', 'splu', 'gmres'."""

    def __init__(self, A, method="auto", rtol=1e-13, maxiter=None):
        self.n = A.shape[0]
        self.sparse = sp.issparse(A)
        if method == "auto":
            method = "splu" if self.sparse else "lu"
        self.method, self.rtol = method, float(rtol)
        self.maxiter = maxiter or 50
        if method == "lu":
            self._lu = sla.lu_factor(A.toarray() if self.sparse else np.asarray(A))
        elif method == "splu":
            self._slu = spla.splu(sp.csc_matrix(A))
        elif method == "gmres":
            self.A = A.tocsr() if self.sparse else np.asarray(A)
            self.M = jacobi(self.A)
        else:
            raise ValueError("method must be 'auto', 'lu', 'splu' or 'gmres'")

    def solve(self, B):
        B = np.asarray(B, float)
        one = B.ndim == 1
        Bm = B.reshape(self.n, -1)
        if self.method == "lu":
            X = sla.lu_solve(self._lu, Bm)
        elif self.method == "splu":
            X = self._slu.solve(np.ascontiguousarray(Bm))
        else:
            cols = []
            for j in range(Bm.shape[1]):
                x, info = _gmres(self.A, Bm[:, j], self.M, self.rtol, self.maxiter)
                if info != 0:
                    raise RuntimeError(f"GeneralSolver: GMRES did not converge (info {info})")
                cols.append(x)
            X = np.column_stack(cols)
        return X[:, 0] if one else X


def solve_psd(S, B, rtol=1e-12, method="auto", krylov_rtol=1e-13):
    """y with S y = B for a symmetric positive semi-definite S; columns of B that overlap an exact zero mode are
    returned as inf (a conserved current: infinite conductivity).  Dense: Cholesky, else the eigen-decomposition
    (pseudo-inverse with cut rtol).  Sparse: Jacobi-CG when S is (numerically) regular; when CG stalls or the
    operator has zero modes, the dense path (the operator is converted, with a warning)."""
    B = np.asarray(B, float)
    if not sp.issparse(S):
        return _solve_psd_dense(np.asarray(S), B, rtol)
    dg = S.diagonal()
    if np.all(dg > 0):                         # Jacobi-scaled CG; a stall (zero modes, inconsistent B): dense path
        d = 1.0 / np.sqrt(dg)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                y = SymmetricSolver(scale(S, d, d), "cg" if method == "auto" else method, rtol=krylov_rtol,
                                    maxiter=3000).solve((B.T * d).T)
            y = (y.T * d).T
            if np.all(np.isfinite(y)):
                return y
        except (RuntimeWarning, UserWarning, RuntimeError):
            pass
    warnings.warn("solve_psd: sparse operator with (near) zero modes: dense eigen-decomposition")
    return _solve_psd_dense(S.toarray(), B, rtol)


def _solve_psd_dense(Om, B, rtol=1e-12):
    try:
        fac = sla.cho_factor(Om)
        piv = np.diag(fac[0]) ** 2
        if piv.min() > 1e-9 * max(float(np.max(np.diag(Om))), 1e-300):     # no (numerically) exact zero mode
            return sla.cho_solve(fac, B)
    except np.linalg.LinAlgError:
        pass
    lam, V = np.linalg.eigh(Om)
    lmax = max(float(np.max(np.abs(lam))), 1e-300)
    keep = lam > rtol * lmax
    B2 = B.reshape(len(B), -1)
    proj = V.T @ B2
    y = V[:, keep] @ (proj[keep] / lam[keep, None])
    zero = np.linalg.norm(proj[~keep], axis=0) > 1e-8 * np.maximum(np.linalg.norm(B2, axis=0), 1e-300)
    if np.any(zero):
        warnings.warn("collision operator with conserved currents (e.g. normal processes only): kappa is infinite")
        y[:, zero] = np.inf
    return y.reshape(B.shape)


# ====================================================================== time evolution
def expm_action(A, V, t):
    """e^{-t A} V for every t of an increasing grid t (t[0] >= 0), A (n, n) dense or sparse, V (n,) or (n, k):
    array (len(t), n[, k]).  Uniform grids use one expm_multiply sweep (Al-Mohy and Higham 2011)."""
    t = np.asarray(t, float)
    A = sp.csr_matrix(A) if not sp.issparse(A) else A.tocsr()
    V = np.asarray(V, float)
    if len(t) > 2 and np.allclose(np.diff(t), t[1] - t[0], rtol=1e-12, atol=0.0):
        return spla.expm_multiply(-A, V, start=t[0], stop=t[-1], num=len(t), endpoint=True)
    return np.stack([spla.expm_multiply(-tt * A, V) for tt in t])


# ====================================================================== parallel map (qinetic.parallel when present)
def pmap(func, items, workers=None, chunksize=None, shared=None, ordered=True):
    """qinetic.parallel.pmap if available, else the serial list(map(func, items))."""
    try:
        from ..parallel import pmap as _pmap
    except ImportError:
        return [func(x) for x in items]
    return _pmap(func, items, workers=workers, chunksize=chunksize, shared=shared, ordered=ordered)


def workers(default=None):
    try:
        from ..parallel import workers as _w
    except ImportError:
        return 1 if default is None else int(default)
    return _w(default)
