"""
Matrix-free linearized collision operators: C x computed on the fly, never stored, for grids whose sparse operator no
longer fits in memory (a Neel honeycomb antiferromagnet with impurities on a 160 x 160 grid has ~5 x 10^8 pairs
inside the Gaussian energy window: 6 GB in CSR form before any factorization or Krylov work space).

WHAT IS STORED
--------------
Only O(P) data per state.  An elastic pair-rate channel has
        W_ll' = K(E_l - E_l') sum_q L_lq R_l'q,
K the energy delta of the grid (normalized Gaussian of width sigma cut at cutoff sigma; 1 for shell states) and L, R
real (P, Q) factors: the Born rate of an impurity of profile U, 2 pi n V0^2 |Gamma_ll'|^2 with Gamma_ll' =
sum_j a_lj b_l'j (a = U^T u~^*, b = u~, plus the hole parts of Bogoliubov states), expands as
        |sum_j a_j b'_j|^2 = sum_j |a_j|^2 |b'_j|^2 + sum_{i<j} 2 Re(a_i a_j^*) Re(b'_i b'_j^*) - 2 Im(a_i a_j^*) Im(b'_i b'_j^*),
Q = r^2 real columns for r components (channel.factors(states): impurity.ImpurityChannel and
phonon_scattering.TamuraChannel give them).  Then
        (W V)_l = sum_q L_lq [K (R_q * V)]_l
needs the kernel K only, recomputed block by block over the energy-sorted states (a row block meets only the columns
within cutoff sigma of its energies) and contracted with one dense product (BLAS) per block.  Channels without factors
but with pair_rates_rows(states, idx) are applied by recomputing their rows on the columns of the energy window.
Diagonal channels (GilbertDamping, ConstantRate, BoundaryScattering) are diag(rates); NormalProcesses is
diag(gamma) (1 - P) with a rank-2 projector; three-phonon channels are applied from their triples (the six entries of
every triple recomputed per product, phonon_scattering.ThreePhononTriples).  The row blocks run on parallel.pmap.

THE SOLVE
---------
Lifetimes.solve factorizes the symmetric form S = (s C + C^T s)/2 (s = m, or m (-df0/dE) at a temperature): with
symmetric pair rates
        S x = s r x - (s W(m x) + m W(s x)) / 2 + (the other channels),   r = W m the out-scattering rates,
and solves S x = b by Jacobi-preconditioned conjugate gradients on all right-hand sides at once (one block product per
iteration for every column; Hestenes and Stiefel, J. Res. Natl. Bur. Stand. 49, 409 (1952); Saad, "Iterative Methods
for Sparse Linear Systems" (2003), Ch. 9), relative residual 1e-13 as the sparse path.  The conservation blocks are
the connected components of the coupling graph (W != 0, built once in the first pass over the blocks by union-find of
the labels) and of the low-rank channels; a block whose rows of S sum to zero is number conserving and handled by the
projection of Lifetimes.solve.  Non-symmetric operators (NormalProcesses without a temperature) use GMRES.
The results equal the sparse path to ~1e-12 (tests/test_matrix_free.py).

Memory: O(P (Q + k)) plus one kernel block per worker (block_entries, default 4 x 10^6 doubles = 32 MB).
Time: every product evaluates the kernel on all pairs of the window (one exponential per pair).
"""
import os
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import linalg as LA

BLOCK_ENTRIES = int(float(os.environ.get("QKT_MF_BLOCK", "4e6")))      # kernel entries per row block
MATRIX_FREE_BYTES = float(os.environ.get("QKT_MATRIX_FREE_GB", "6")) * 2 ** 30


# ====================================================================== factor expansion
def hermitian_factors(a, b):
    """Real (P, r^2) factors L, R with |sum_j a_lj b_l'j|^2 = sum_q L_lq R_l'q (a, b complex (P, r))."""
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    r = a.shape[1]
    L, R = [], []
    for i in range(r):
        L.append(np.abs(a[:, i]) ** 2)
        R.append(np.abs(b[:, i]) ** 2)
    for i in range(r):
        for j in range(i + 1, r):
            al, be = a[:, i] * np.conj(a[:, j]), b[:, i] * np.conj(b[:, j])
            L += [2.0 * al.real, -2.0 * al.imag]
            R += [be.real, be.imag]
    return np.stack(L, axis=1), np.stack(R, axis=1)


def _drop_zero_columns(L, R):
    keep = np.any(L != 0, axis=0) & np.any(R != 0, axis=0)
    return L[:, keep], R[:, keep]


# ====================================================================== the energy kernel and its blocks
def _kernel_block(E_rows, E_cols, sigma, cutoff):
    """K(E_l - E_l') of the grid states (lifetimes.States.kernel_rows), rows E_rows, columns E_cols."""
    x = E_rows[:, None] - E_cols[None, :]
    return np.where(np.abs(x) < cutoff * sigma, np.exp(-0.5 * (x / sigma) ** 2) / (np.sqrt(2 * np.pi) * sigma), 0.0)


class EnergyBlocks:
    """Row blocks of the energy-sorted states and the column window [lo, hi) each one meets (|E - E'| < cutoff
    sigma).  order: the sorting permutation; blocks: list of (a, b, lo, hi) in sorted positions."""

    def __init__(self, states, block_entries=None):
        self.P = states.P
        self.shell = states.mode == "shell"
        self.E = np.asarray(states.E, float)
        self.order = np.argsort(self.E, kind="stable")
        self.Es = self.E[self.order]
        be = int(block_entries or BLOCK_ENTRIES)
        P = self.P
        if self.shell:
            self.sigma = self.cutoff = None
            bs = max(1, be // max(P, 1))
            self.blocks = [(a, min(a + bs, P), 0, P) for a in range(0, P, bs)]
            self.pairs = P * P
            return
        self.sigma, self.cutoff = float(states.sigma), float(states.cutoff)
        w = self.cutoff * self.sigma
        lo_all = np.searchsorted(self.Es, self.Es - w, "left")
        hi_all = np.searchsorted(self.Es, self.Es + w, "right")
        self.pairs = int(np.sum(hi_all - lo_all))                          # upper bound of the stored pairs
        blocks, a = [], 0
        while a < P:
            b = a + 1
            while b < P and (b + 1 - a) * (hi_all[b] - lo_all[a]) <= be:     # grow while the block fits
                b += 1
            blocks.append((a, b, int(lo_all[a]), int(hi_all[b - 1])))
            a = b
        self.blocks = blocks

    def kernel(self, a, b, lo, hi):
        if self.shell:
            return np.ones((b - a, hi - lo))
        return _kernel_block(self.Es[a:b], self.Es[lo:hi], self.sigma, self.cutoff)

    def csr_bytes(self):
        """Memory of the CSR operator with all pairs of the window (12 bytes per entry): the auto switch."""
        return 12.0 * self.pairs


class _WindowStates:
    """The states restricted to the columns cols (a lifetimes.States look-alike for pair_rates_rows): every array
    sliced, the kernel rows of the block given by the cached block kernel."""

    _ARRAYS = ("k", "band", "E", "v", "u", "w", "R", "r", "m", "hole", "col")

    def __init__(self, states, cols):
        for name in self._ARRAYS:
            val = getattr(states, name, None)
            setattr(self, name, None if val is None else val[cols])
        for name in ("stats", "mode", "sigma", "cutoff", "energy", "amp", "recip", "dyn"):
            setattr(self, name, getattr(states, name, None))
        self.P = len(cols)
        self.d = states.d
        self.grid = self.partner = None
        self._K = None

    def kernel_rows(self, idx):
        idx = np.asarray(idx, int)
        if self.mode == "shell":
            return np.ones((len(idx), self.P))
        x = self.E[idx, None] - self.E[None, :]
        s = self.sigma
        return np.where(np.abs(x) < self.cutoff * s, np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2 * np.pi) * s), 0.0)

    @property
    def bogoliubov(self):
        return self.hole is not None


# ====================================================================== pair-rate channels
class PairRates:
    """The summed pair rates W = sum_c W^c of the elastic channels of a Lifetimes, applied without storing them.
    Channels with factors(states) -> (L, R) (W^c_ll' = K_ll' sum_q L_lq R_l'q) are contracted with one kernel block;
    the others by pair_rates_rows on the block's column window."""

    def __init__(self, states, channels, workers=None, block_entries=None):
        self.states = states
        self.blocks = EnergyBlocks(states, block_entries)
        self.workers = workers
        Ls, Rs, self.rows_channels = [], [], []
        for ch in channels:
            f = ch.factors(states) if hasattr(ch, "factors") else None
            if f is None:
                self.rows_channels.append(ch)
            else:
                Ls.append(f[0]); Rs.append(f[1])
        if Ls:
            L, R = _drop_zero_columns(np.concatenate(Ls, axis=1), np.concatenate(Rs, axis=1))
        else:
            L = R = np.zeros((states.P, 0))
        o = self.blocks.order
        self.Ls, self.Rs = np.ascontiguousarray(L[o]), np.ascontiguousarray(R[o])      # sorted order
        self.Q = L.shape[1]
        self.rates, self.diag = self._rates_and_diagonal()

    # ---------------------------------------------------------------- one block
    def _block_W(self, a, b, lo, hi, K=None):
        """The dense block W[sorted a:b, sorted lo:hi] (setup pass and the row channels)."""
        bl = self.blocks
        K = bl.kernel(a, b, lo, hi) if K is None else K
        W = K * (self.Ls[a:b] @ self.Rs[lo:hi].T) if self.Q else np.zeros_like(K)
        if self.rows_channels:
            cols = bl.order[lo:hi]
            sub = _WindowStates(self.states, cols)
            loc = np.arange(a - lo, b - lo)                                    # rows a:b inside the window
            for ch in self.rows_channels:
                W = W + ch.pair_rates_rows(sub, loc)
        return W

    def _apply_block(self, blk, Vs):
        """(W V)[sorted a:b] for V (P, k) in sorted order."""
        a, b, lo, hi = blk
        bl = self.blocks
        K = bl.kernel(a, b, lo, hi)
        k = Vs.shape[1]
        out = np.zeros((b - a, k))
        if self.Q:
            Z = (self.Rs[lo:hi, :, None] * Vs[lo:hi, None, :]).reshape(hi - lo, self.Q * k)
            Y = (K @ Z).reshape(b - a, self.Q, k)
            out += np.einsum("lq,lqk->lk", self.Ls[a:b], Y)
        if self.rows_channels:
            Wr = np.zeros_like(K)
            cols = bl.order[lo:hi]
            sub = _WindowStates(self.states, cols)
            loc = np.arange(a - lo, b - lo)
            for ch in self.rows_channels:
                Wr = Wr + ch.pair_rates_rows(sub, loc)
            out += Wr @ Vs[lo:hi]
        return out

    def apply(self, V):
        """W V for V (P,) or (P, k), in the original order of the states."""
        V = np.asarray(V, float)
        one = V.ndim == 1
        V2 = V.reshape(len(V), -1)
        o = self.blocks.order
        if self.blocks.shell and not self.rows_channels:              # K = 1: W V = L (R^T V)
            Vs = V2[o]
            Y = np.einsum("lq,qk->lk", self.Ls, np.einsum("lq,lk->qk", self.Rs, Vs))
        else:
            Vs = np.ascontiguousarray(V2[o])
            parts = LA.pmap(lambda blk: self._apply_block(blk, Vs), self.blocks.blocks, workers=self.workers)
            Y = np.concatenate(parts, axis=0) if parts else np.zeros_like(Vs)
        out = np.empty_like(Y)
        out[o] = Y
        return out[:, 0] if one else out

    # ---------------------------------------------------------------- setup: rates, diagonal, coupling graph
    def _rates_and_diagonal(self):
        """One pass over the blocks: out-scattering rates W m, the diagonal W_ll and the coupling graph (every block
        reduced to a spanning forest of its components, unioned group by group: bounded memory)."""
        from scipy.sparse.csgraph import connected_components
        m = np.asarray(self.states.m, float)
        ms = m[self.blocks.order]

        def one(blk):
            a, b, lo, hi = blk
            W = self._block_W(a, b, lo, hi)
            r = W @ ms[lo:hi]
            dg = W[np.arange(b - a), np.arange(a - lo, b - lo)]
            i, j = np.nonzero(W)
            n = hi - lo
            G = sp.csr_matrix((np.ones(len(i)), (i + (a - lo), j)), shape=(n, n))
            nc, lab = connected_components(G, directed=False)
            first = np.full(nc, n)
            np.minimum.at(first, lab, np.arange(n))
            size = np.bincount(lab, minlength=nc)
            sel = (size[lab] > 1) & (np.arange(n) != first[lab])
            nodes = np.flatnonzero(sel)
            return r, dg, (nodes + lo).astype(np.int64), (first[lab[nodes]] + lo).astype(np.int64)
        o = self.blocks.order
        P = self.states.P
        rates, diag = np.empty(P), np.empty(P)
        uf = _UnionFind(P)
        bl = self.blocks.blocks
        group = 4 * max(1, LA.workers(self.workers) if self.workers is None else int(self.workers))
        for g0 in range(0, len(bl), group):
            blks = bl[g0:g0 + group]
            parts = LA.pmap(one, blks, workers=self.workers)
            for (a, b, lo, hi), (r, dg, i, j) in zip(blks, parts):
                rates[o[a:b]] = r
                diag[o[a:b]] = dg
                uf.union(o[i], o[j])
        self.labels = uf.labels()
        return rates, diag


class _UnionFind:
    """Union-find over P nodes, edges added in vectorized blocks (each block reduced to the distinct pairs of current
    roots and merged with scipy's connected components)."""

    def __init__(self, P):
        self.parent = np.arange(P)

    def union(self, i, j):
        from scipy.sparse.csgraph import connected_components
        if len(i) == 0:
            return
        ri, rj = _find(self.parent, np.asarray(i)), _find(self.parent, np.asarray(j))
        sel = ri != rj
        if not np.any(sel):
            return
        pairs = np.unique(np.stack([ri[sel], rj[sel]], axis=1), axis=0)
        nodes, inv = np.unique(pairs.ravel(), return_inverse=True)
        n = len(nodes)
        inv = inv.reshape(-1, 2)
        G = sp.csr_matrix((np.ones(len(inv)), (inv[:, 0], inv[:, 1])), shape=(n, n))
        nc, lab = connected_components(G, directed=False)
        rep = np.full(nc, np.iinfo(np.int64).max)
        np.minimum.at(rep, lab, nodes)
        self.parent[nodes] = rep[lab]

    def labels(self):
        roots = _find(self.parent, np.arange(len(self.parent)))
        return np.unique(roots, return_inverse=True)[1]


def _find(parent, x):
    """Roots of x in a union-find forest (vectorized path halving)."""
    while True:
        px = parent[x]
        if np.array_equal(px, x):
            return x
        parent[x] = parent[px]
        x = parent[x]


def _union_labels(P, edge_blocks):
    """Component label of every node from blocks of edges (i, j)."""
    uf = _UnionFind(P)
    for i, j in edge_blocks:
        uf.union(i, j)
    return uf.labels()


# ====================================================================== the other channels
def _diagonal_rates(ch, states):
    """rates of a channel whose operator is diagonal (GilbertDamping, ConstantRate, BoundaryScattering), else None."""
    from .lifetimes import ConstantRate, GilbertDamping
    names = {"BoundaryScattering"}
    if isinstance(ch, (ConstantRate, GilbertDamping)) or type(ch).__name__ in names:
        return np.asarray(ch.rates(states), float)
    return None


class LowRank:
    """C = diag(g) (1 - e G^-1 (h e)^T): NormalProcesses (lifetimes) with h = m (-df0/dE) gamma."""

    def __init__(self, ch, states):
        g = np.asarray(ch.rates(states), float)
        e = states.momentum()
        h = states.m * states.weights(ch.T) * g
        G = e.T @ (h[:, None] * e)
        self.g, self.left, self.right = g, e @ np.linalg.inv(G), h[:, None] * e      # P = left right^T

    def apply(self, X, transpose=False):
        if not transpose:
            return self.g[:, None] * (X - self.left @ (self.right.T @ X))
        Y = self.g[:, None] * X
        return Y - self.right @ (self.left.T @ Y)

    def diagonal(self):
        return self.g * (1.0 - np.sum(self.left * self.right, axis=1))

    def coupled(self):
        """States coupled by the projector (rows with g != 0 and a nonzero left factor, columns with a right one)."""
        return np.flatnonzero(((self.g != 0) & np.any(self.left != 0, axis=1)) | np.any(self.right != 0, axis=1))


class Entries:
    """A channel given by chunks of (rows, columns, values) (three-phonon triples): C X = sum of the chunks, the
    entries recomputed at every product (chunks in parallel, summed in order)."""

    def __init__(self, P, chunks_func, n_chunks, workers=None):
        self.P, self.chunks_func, self.n_chunks, self.workers = P, chunks_func, n_chunks, workers

    def apply(self, X, transpose=False):
        def one(i):
            r, c, v = self.chunks_func(i)
            if transpose:
                r, c = c, r
            out = np.zeros((self.P, X.shape[1]))
            for j in range(X.shape[1]):
                out[:, j] = np.bincount(r, weights=v * X[c, j], minlength=self.P)
            return out
        parts = LA.pmap(one, list(range(self.n_chunks)), workers=self.workers)
        out = np.zeros((self.P, X.shape[1]))
        for p in parts:
            out += p
        return out

    def diagonal(self):
        d = np.zeros(self.P)
        for i in range(self.n_chunks):
            r, c, v = self.chunks_func(i)
            on = r == c
            d += np.bincount(r[on], weights=v[on], minlength=self.P)
        return d

    def edges(self):
        for i in range(self.n_chunks):
            r, c, v = self.chunks_func(i)
            nz = v != 0
            yield r[nz].astype(np.int64), c[nz].astype(np.int64)


def triples_entries(channel, symmetric=False, chunk=2_000_000, workers=None):
    """Entries of a phonon_scattering.ThreePhononChannel (C, or Omega~ with symmetric=True) in chunks of triples."""
    tr = channel.triples
    sel = np.flatnonzero(tr.select(channel.processes))
    n = max(1, int(np.ceil(len(sel) / chunk)))
    scale = channel.scale

    def chunks(i):
        part = sel[i * chunk:(i + 1) * chunk]
        r, c, v = _triple_part(tr, channel.T, part, symmetric)
        return r, c, scale * v
    return Entries(tr.states.P, chunks, n, workers)


def _triple_part(tr, T, sl, symmetric):
    """(rows, cols, vals) of the triples sl: the six entries of ThreePhononTriples._entries."""
    from .phonon_scattering import _log2sinh
    ls = _log2sinh(tr.states.E / T)
    a, b, c, A = tr.a[sl], tr.b[sl], tr.c[sl], tr.A[sl]
    base = -(ls[a] + ls[b] + ls[c])
    rows, cols, vals = [], [], []
    for r, cc, coef in ((a, a, 0.5), (a, b, -0.5), (a, c, -0.5), (b, b, 1.0), (b, c, 1.0), (b, a, -1.0)):
        ex = base + (ls[r] + ls[cc] if symmetric else 2 * ls[r])
        rows.append(r); cols.append(cc); vals.append(coef * A * np.exp(ex))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)


# ====================================================================== the operator of a Lifetimes
class CollisionOperator:
    """C = sum of the channels of a Lifetimes, applied matrix-free (module text): apply(X), apply_T(X), diagonal(),
    and the symmetric form S = (s C + C^T s)/2 (+ the regularization) as a scipy LinearOperator (symmetric_form)."""

    def __init__(self, states, channels, workers=None, block_entries=None):
        self.states, self.P = states, states.P
        pair, self.diag_rates, self.low, self.entries, self.csr = [], np.zeros(states.P), [], [], []
        from .lifetimes import NormalProcesses
        for ch in channels:
            d = _diagonal_rates(ch, states)
            if d is not None:
                self.diag_rates = self.diag_rates + d
            elif isinstance(ch, NormalProcesses):
                self.low.append(LowRank(ch, states))
            elif hasattr(ch, "triples"):
                ch._check(states)
                self.entries.append(triples_entries(ch, workers=workers))
            elif hasattr(ch, "factors") or hasattr(ch, "pair_rates_rows"):
                pair.append(ch)
            else:                                            # anything else: its sparse operator (stored)
                warnings.warn(f"matrix-free operator: channel {getattr(ch, 'name', ch)!r} has no factors, "
                              "pair_rates_rows or triples; its sparse operator is stored")
                op = ch.sparse_operator(states, workers=workers) if hasattr(ch, "sparse_operator") \
                    else sp.csr_matrix(ch.operator(states))
                self.csr.append(op.tocsr())
        self.pairs = PairRates(states, pair, workers, block_entries) if pair else None

    # ---------------------------------------------------------------- C, C^T
    def apply(self, X, transpose=False):
        X = np.asarray(X, float)
        one = X.ndim == 1
        X = X.reshape(self.P, -1)
        out = self.diag_rates[:, None] * X
        if self.pairs is not None:
            m = self.states.m[:, None]
            r = self.pairs.rates[:, None]
            out += r * X - (m * self.pairs.apply(X) if transpose else self.pairs.apply(m * X))
        for lr in self.low:
            out += lr.apply(X, transpose)
        for en in self.entries:
            out += en.apply(X, transpose)
        for A in self.csr:
            out += (A.T @ X) if transpose else (A @ X)
        return out[:, 0] if one else out

    def diagonal(self):
        d = self.diag_rates.copy()
        if self.pairs is not None:
            d += self.pairs.rates - self.pairs.diag * self.states.m
        for lr in self.low:
            d += lr.diagonal()
        for en in self.entries:
            d += en.diagonal()
        for A in self.csr:
            d += A.diagonal()
        return d

    def symmetric_apply(self, X, s, symmetric=True):
        """(s C + C^T s) X / 2 (symmetric) or s C X."""
        X = np.asarray(X, float).reshape(self.P, -1)
        if not symmetric:
            return s[:, None] * self.apply(X)
        out = np.zeros_like(X)
        sc = s[:, None]
        if self.pairs is not None:                          # s r x - (s W(m x) + m W(s x)) / 2, one block product
            m = self.states.m[:, None]
            WY = self.pairs.apply(np.concatenate([m * X, sc * X], axis=1))
            k = X.shape[1]
            out += sc * self.pairs.rates[:, None] * X - 0.5 * (sc * WY[:, :k] + m * WY[:, k:])
        out += sc * self.diag_rates[:, None] * X
        for lr in self.low:
            out += 0.5 * (sc * lr.apply(X) + lr.apply(sc * X, transpose=True))
        for en in self.entries:
            out += 0.5 * (sc * en.apply(X) + en.apply(sc * X, transpose=True))
        for A in self.csr:
            out += 0.5 * (sc * (A @ X) + A.T @ (sc * X))
        return out

    def components(self):
        """Connected components of the coupling graph (labels (P,)): the pair-rate graph of the setup pass, joined with
        the states coupled by the low-rank channels, the triples and the stored operators."""
        labels = self.pairs.labels if self.pairs is not None else np.arange(self.P)
        extra = []
        for lr in self.low:
            idx = lr.coupled()
            if len(idx) > 1:
                extra.append((idx[:-1], idx[1:]))
        for en in self.entries:
            extra.extend(en.edges())
        for A in self.csr:
            Ac = A.tocoo()
            extra.append((Ac.row.astype(np.int64), Ac.col.astype(np.int64)))
        if not extra:
            return labels
        lab_edges = [(np.arange(self.P), labels + self.P)]          # tie every state to its pair-rate component
        edges = lab_edges + extra
        both = _union_labels(2 * self.P, edges)
        _, lab = np.unique(both[:self.P], return_inverse=True)
        return lab


# ====================================================================== solvers
class MatrixFreeSolver:
    """Solve S X = B for a LinearOperator S (matmat) with a known diagonal: 'cg' (block Jacobi-PCG, all columns in
    lockstep, one product per iteration), 'minres' (scipy, column by column) or 'gmres' (non-symmetric).  The relative
    residual of every column reaches rtol (||r|| <= rtol ||b||, the criterion of scipy.sparse.linalg.cg)."""

    def __init__(self, matmat, diagonal, n, method="cg", rtol=1e-13, maxiter=None):
        self.matmat, self.n = matmat, int(n)
        d = np.asarray(diagonal, float)
        self.inv = np.where(np.abs(d) > 0, 1.0 / np.where(np.abs(d) > 0, d, 1.0), 1.0)
        self.method = "cg" if method == "auto" else method
        if self.method not in ("cg", "minres", "gmres"):
            raise ValueError("matrix-free solver: method 'cg', 'minres' or 'gmres'")
        self.rtol = float(rtol)
        self.maxiter = maxiter or min(max(10 * self.n, 1000), 5000)
        self.iterations = []
        self.products = 0

    def _op(self):
        def mv(x):
            self.products += 1
            return self.matmat(x.reshape(self.n, 1))[:, 0]
        return spla.LinearOperator((self.n, self.n), matvec=mv, dtype=float)

    def _jacobi(self):
        return spla.LinearOperator((self.n, self.n), matvec=lambda x: self.inv * x.ravel(), dtype=float)

    def _block_cg(self, B):
        n, k = B.shape
        X = np.zeros_like(B)
        R = B.copy()
        bn = np.linalg.norm(B, axis=0)
        active = np.flatnonzero(bn > 0)
        its = np.zeros(k, int)
        if len(active) == 0:
            return X
        Z = self.inv[:, None] * R
        Pd = Z.copy()
        rz = np.sum(R * Z, axis=0)
        for it in range(1, self.maxiter + 1):
            AP = self.matmat(Pd[:, active])
            self.products += 1
            pAp = np.sum(Pd[:, active] * AP, axis=0)
            alpha = rz[active] / pAp
            X[:, active] += alpha * Pd[:, active]
            R[:, active] -= alpha * AP
            res = np.linalg.norm(R[:, active], axis=0)
            its[active] = it
            done = res <= self.rtol * bn[active]
            Z[:, active] = self.inv[:, None] * R[:, active]
            rz_new = np.sum(R[:, active] * Z[:, active], axis=0)
            beta = rz_new / rz[active]
            Pd[:, active] = Z[:, active] + beta * Pd[:, active]
            rz[active] = rz_new
            active = active[~done]
            if len(active) == 0:
                break
        self.iterations.append(int(its.max()))
        if len(active):
            warnings.warn(f"matrix-free CG: {len(active)} column(s) did not reach rtol {self.rtol:g} in "
                          f"{self.maxiter} iterations; MINRES instead")
            for j in active:
                X[:, j] = self._scipy(B[:, j], "minres")
        return X

    def _scipy(self, b, method):
        A, M = self._op(), self._jacobi()
        count = [0]

        def cb(_):
            count[0] += 1
        if method == "minres":
            try:
                x, info = spla.minres(A, b, M=M, rtol=self.rtol, maxiter=self.maxiter, callback=cb)
            except TypeError:
                x, info = spla.minres(A, b, M=M, tol=self.rtol, maxiter=self.maxiter, callback=cb)
        else:
            x, info = LA._gmres(A, b, M, self.rtol, self.maxiter)
        self.iterations.append(count[0])
        if info != 0:
            warnings.warn(f"matrix-free {method}: no convergence to rtol {self.rtol:g} (info {info})")
        return x

    def solve(self, B):
        B = np.asarray(B, float)
        one = B.ndim == 1
        Bm = B.reshape(self.n, -1)
        if self.method == "cg":
            X = self._block_cg(Bm)
        else:
            X = np.column_stack([self._scipy(Bm[:, j], self.method) if np.any(Bm[:, j]) else np.zeros(self.n)
                                 for j in range(Bm.shape[1])])
        return X[:, 0] if one else X


def lifetimes_solver(life):
    """The matrix-free counterpart of Lifetimes._factorize_sparse: same symmetric form, same blocks and
    regularization; returns the solver and sets life._blocks."""
    st = life.states
    s = life._s()
    op = CollisionOperator(st, list(life.channels.values()), workers=life.workers,
                           block_entries=getattr(life, "block_entries", None))
    life._mf_operator = op
    symmetric = life.T is not None or all(getattr(ch, "symmetric", True) for ch in life.channels.values())
    dC = op.diagonal()
    diag = np.abs(s * dC)
    # number-conserving blocks: components of the coupling graph whose rows of S sum to zero
    labels = op.components()
    rs = np.abs(op.symmetric_apply(np.ones(st.P), s, symmetric)[:, 0])
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    blocks = []
    for idx in np.split(order, bounds):
        if len(idx) == 0:
            continue
        idx = np.sort(idx)
        if np.max(rs[idx]) <= 1e-10 * max(float(np.max(diag[idx])), 1e-300):
            blocks.append(idx)
    life._blocks = blocks
    reg = life.eta * max(float(np.mean(diag)), 1e-300) * s / max(float(np.mean(s)), 1e-300)

    def matmat(X):
        return op.symmetric_apply(X, s, symmetric) + reg[:, None] * X
    method = life.solver if life.solver in ("cg", "minres", "gmres") else ("cg" if symmetric else "gmres")
    return MatrixFreeSolver(matmat, s * dC + reg, st.P, method, rtol=life.solver_rtol)


def estimate_csr_bytes(states):
    """Memory of the CSR operator of the elastic pair-rate channels on these states (all pairs of the energy window,
    12 bytes each): the automatic switch of Lifetimes(..., matrix_free=None)."""
    return EnergyBlocks(states).csr_bytes()


# ====================================================================== phonons: Omega~ of thermal_conductivity
def phonon_symmetric_solve(states, channels, T, B, rtol=1e-13, workers=None, block_entries=None):
    """y with Omega~ y = B (phonon_scattering.symmetric_operator) without storing Omega~: the three-phonon channels
    from their triples (symmetric entries), the others as (S C S^-1 + its transpose)/2 matrix-free.  Jacobi-scaled
    block CG; a stall (zero modes: normal processes alone) raises RuntimeError (use the dense path for that case)."""
    from .phonon_scattering import _similarity
    S = _similarity(states, T)
    sym_entries, others = [], []
    for ch in channels.values():
        if hasattr(ch, "triples"):
            ch._check(states)
            sym_entries.append(triples_entries(ch, symmetric=True, workers=workers))
        else:
            others.append(ch)
    op = CollisionOperator(states, others, workers, block_entries) if others else None

    def matmat(X):
        out = np.zeros_like(X)
        for en in sym_entries:
            out += en.apply(X)
        if op is not None:                                   # (S C S^-1 + S^-1 C^T S) / 2
            Si = (1.0 / S)[:, None]
            out += 0.5 * (S[:, None] * op.apply(Si * X) + Si * op.apply(S[:, None] * X, transpose=True))
        return out
    d = sum(en.diagonal() for en in sym_entries) if sym_entries else np.zeros(states.P)
    if op is not None:
        d = d + op.diagonal()
    if np.any(d <= 0):
        raise RuntimeError("matrix-free phonon solve: modes without scattering (zero diagonal); use sparse/dense")
    sol = MatrixFreeSolver(matmat, d, states.P, "cg", rtol=rtol)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        try:
            y = sol.solve(B)
        except (RuntimeWarning, UserWarning) as exc:
            raise RuntimeError(f"matrix-free phonon solve did not converge ({exc}); zero modes (conserved "
                               "currents) need the dense path") from exc
    return y


# ====================================================================== operators for the real-time kinetics
class OperatorForm(spla.LinearOperator):
    """A real symmetric (or general, with rmatmat) operator given by its product X -> C X and its diagonal, as a scipy
    LinearOperator (time_dependent.LinearBoltzmann(..., mode='matrix_free')): matmat(X) for X (n,) or (n, k),
    diagonal() the stored diagonal, rmatmat (default: the same product, a symmetric operator)."""

    def __init__(self, matmat, diag, rmatmat=None, dtype=float):
        d = np.asarray(diag)
        super().__init__(dtype=np.dtype(dtype), shape=(len(d), len(d)))
        self._mm, self._rmm, self._diag = matmat, (rmatmat or matmat), d

    def _matmat(self, X):
        return np.asarray(self._mm(np.asarray(X).reshape(self.shape[1], -1)))

    def _matvec(self, x):
        return self._matmat(np.asarray(x).reshape(-1, 1))[:, 0]

    def _rmatmat(self, X):
        return np.asarray(self._rmm(np.asarray(X).reshape(self.shape[0], -1)))

    def _rmatvec(self, x):
        return self._rmatmat(np.asarray(x).reshape(-1, 1))[:, 0]

    def _adjoint(self):
        return OperatorForm(self._rmm, self._diag, self._mm, self.dtype)

    def diagonal(self):
        return self._diag.copy()

    def trace(self):
        return float(np.sum(self._diag))

    def toarray(self):
        """Dense matrix by products with the identity (small operators, tests and the on-demand spectrum)."""
        return self._matmat(np.eye(self.shape[1]))

    def submatrix(self, idx):
        """The operator restricted to the states idx (zero outside on input, rows idx on output)."""
        idx = np.asarray(idx)
        n = self.shape[0]
        if len(idx) == n:
            return self

        def mm(X, f=self._mm):
            Y = np.zeros((n, X.shape[1]), dtype=np.result_type(X, self.dtype))
            Y[idx] = X
            return f(Y)[idx]

        def rmm(X, f=self._rmm):
            Y = np.zeros((n, X.shape[1]), dtype=np.result_type(X, self.dtype))
            Y[idx] = X
            return f(Y)[idx]
        return OperatorForm(mm, self._diag[idx], rmm, self.dtype)

    def scaled(self, left=None, right=None):
        """diag(left) C diag(right) (vectors; None = 1)."""
        lv = None if left is None else np.asarray(left, float)[:, None]
        rv = None if right is None else np.asarray(right, float)[:, None]

        def mm(X):
            Y = self._mm(X if rv is None else rv * X)
            return Y if lv is None else lv * Y

        def rmm(X):
            Y = self._rmm(X if lv is None else lv * X)
            return Y if rv is None else rv * Y
        d = self._diag * (1.0 if left is None else np.asarray(left, float)) * \
            (1.0 if right is None else np.asarray(right, float))
        return OperatorForm(mm, d, rmm, self.dtype)


def lifetimes_form(life, workers=None, block_entries=None):
    """The symmetric form s C of a lifetimes.Lifetimes (s = m, or m (-df0/dE) with T), (s C + C^T s)/2, applied
    matrix-free (CollisionOperator.symmetric_apply): the operator LinearBoltzmann.from_lifetimes builds as a
    symmetrized sparse matrix, without storing it.  Returns (OperatorForm, s)."""
    st = life.states
    s = st.m if life.T is None else st.m * st.weights(life.T)
    op = CollisionOperator(st, list(life.channels.values()), workers=workers or life.workers,
                           block_entries=block_entries or getattr(life, "block_entries", None))
    return OperatorForm(lambda X: op.symmetric_apply(X, s, True), s * op.diagonal()), s


def expm_action_operator(A, V, t, traceA=None):
    """e^{-t A} V for every t of an increasing grid (t[0] >= 0) for a LinearOperator A (OperatorForm: its trace is
    used): the matrix-free counterpart of linalg.expm_action, the same Al-Mohy and Higham algorithm (scipy
    expm_multiply on the operator; uniform grids in one sweep).  Returns (len(t), n[, k])."""
    t = np.asarray(t, float)
    V = np.asarray(V, float)
    tr = A.trace() if traceA is None and hasattr(A, "trace") else traceA
    mA = -A
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)          # 'trace not available' when tr is None
        if len(t) > 2 and np.allclose(np.diff(t), t[1] - t[0], rtol=1e-12, atol=0.0):
            return spla.expm_multiply(mA, V, start=t[0], stop=t[-1], num=len(t), endpoint=True,
                                      traceA=None if tr is None else -tr)
        return np.stack([spla.expm_multiply(-tt * A, V, traceA=None if tr is None else -tt * tr) for tt in t])
