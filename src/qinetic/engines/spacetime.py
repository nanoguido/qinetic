"""
Space-time Boltzmann equation of the band (diagonal) distribution: the linearized Boltzmann equation with a drift
term, in an infinite medium, solved in Fourier space for every wave vector q and frequency omega, with the full
collision operators of the package.  It turns the homogeneous kinetics (engines.time_dependent.LinearBoltzmann,
engines.lifetimes) into lengths: diffusion constants, relaxation lengths, the diffusive -> ballistic crossover and
real-space profiles of a point or line source.

Units: hbar = k_B = 1 in the engine (energies in the model unit, times in its inverse, lengths in the lattice unit),
or any consistent set (the YIG example of tutorial 64 uses ps and nm).

EQUATION
--------
Every linearized collision operator of the package has the symmetric form W d(phi)/dt = -C phi + b F (module text of
time_dependent, section 1): C = C^T >= 0, W = diag(w) > 0 the thermal measure (Lifetimes: w = m (-df0/dE) and phi
the variable psi).  With a drift term and a source density b S(r, t),
        W (d_t + v . grad) phi = -C phi + b S(r, t),
and with fields proportional to exp(i q.r - i omega t) (the e^{-i omega t} convention of ac_response),
        (C - i omega W + i W (q . v)) phi = b S(q, omega).                                                (1)
A density (or current) of a quantity with weights o, rho = o . phi, responds as
        chi(q, omega) = o^T (C - i omega W + i W (q.v))^{-1} b.                                           (2)
At q = 0 this is LinearBoltzmann.ac(o, b, omega) (and its DC limit the bulk solutions of lifetimes and
interspecies); the drift term is exact in q (no gradient expansion), so chi covers the diffusive (q l << 1) and the
ballistic (q l >> 1) regimes.  Real-space profiles: rho(r, omega) = int d^dq/(2 pi)^d e^{i q.r} chi(q, omega) for a
point source (2D), and the 1D transform for a line (or plane) source.

RELAXONS (Cepellotti and Marzari, PRX 6, 041013 (2016))
-------------------------------------------------------
With y = W^{1/2} phi the operator A = W^{-1/2} C W^{-1/2} is real symmetric: A = Theta Lambda Theta^T, the relaxons
Theta_j (W-orthonormal in phi) with rates Lambda_j >= 0; zero rates are the conserved quantities (particle number,
energy, crystal momentum of normal processes).  In the relaxon basis z = Theta^T y, (1) reads
        (Lambda - i omega + i q . V) z = beta,      V_a = Theta^T diag(v_a) Theta,    beta = Theta^T W^{-1/2} b,  (3)
V_a the relaxon velocity matrices of Cepellotti and Marzari.  The decomposition is done once; then:
  * 'relaxon': (3) solved per (q, omega) in the relaxon basis (optionally truncated to the n_relaxons slowest ones:
    a Galerkin reduction, exact when all are kept);
  * 'pencil': for q = s n (fixed direction n, any s) and a fixed omega, with L = Lambda - i omega (diagonal),
        Lambda - i omega + i s V_n = L^{1/2} (1 + i s K) L^{1/2},     K = L^{-1/2} V_n L^{-1/2} = X diag(kappa) X^-1,
        chi(s n, omega) = sum_j a_j c_j / (1 + i s kappa_j),   a = X^T L^{-1/2} (Theta^T W^{-1/2} o),  c = X^-1 L^{-1/2} beta.
    One eigen-decomposition per omega, then every s at O(n) cost: the Green's function of the Boltzmann equation
    with the full scattering matrix (V. Chiloyan, S. Huberman, Z. Ding, J. Mendoza, A. A. Maznev, K. A. Nelson and
    G. Chen, PRB 104, 245424 (2021)).  At omega = 0, K is real symmetric and kappa_j are real lengths: the
    exact static Green's function of a plane source along n is a sum of exponentials,
        rho(x) = sum_j a_j c_j g_j(x),   g_j(x) = (1/|kappa_j|) e^{-|x|/|kappa_j|} on the side x kappa_j > 0,     (4)
    (kappa_j = 0: a local term delta(x)), so the relaxation lengths of the medium are the |kappa_j| and the longest
    one is the decay length of every nonlocal signal far from the source.  This needs Lambda_j - i omega != 0: at
    omega = 0 every relaxon must decay (a number-relaxing channel such as Gilbert damping for magnons); a conserved
    quantity has no static decay length (raised as an error).
  * 'direct': a sparse LU solve of (1) per (q, omega) in the original basis, without the decomposition: the
    fallback for large operators and an independent cross-check.
Hydrodynamic modes: the eigenvalues mu_j(q) of Lambda + i q.V (modes).  The slowest one is the diffusion pole,
mu_0(q) = Gamma_0 + D q^2 + O(q^4), with (second-order perturbation theory in the relaxon basis, non-degenerate
slowest relaxon j0, V_n the velocity matrix along n)
        D = sum_{j != j0} (V_n)_{j0 j}^2 / (Lambda_j - Gamma_0)                                           (5)
(relaxon_diffusion; for an exactly conserved number it equals the Einstein relation D = sigma / chi with the
bulk conductivity sigma of lifetimes), and the diffusive estimate of the relaxation length is
lambda = sqrt(D / Gamma_0).  The crossover function D(q) = (Re mu_0(q) - Gamma_0) / q^2 goes from D (q -> 0) to
the ballistic ~ v / q; the pole merges with the continuum of the ballistic modes at q l ~ 1 (slowest_mode).
The static effective diffusivity D_eff(q) = (chi_s / chi(q, 0) - Gamma) / q^2 (effective_diffusion) is defined at
every q and is the quasi-static suppression function of transient-grating experiments.

CONSERVING RELAXATION-TIME OPERATORS
------------------------------------
conserving_relaxation(w, rates, patterns): every mode relaxes at rate Gamma_l towards the distribution that carries
the same conserved quantities (the columns X of `patterns`), C = W Gamma (1 - P), P the projector on span(X) in the
inner product <a, b> = sum_l w_l Gamma_l a_l b_l; symmetric form
        C = diag(w Gamma) - (w Gamma X) G^-1 (w Gamma X)^T,   G = X^T diag(w Gamma) X.
patterns = ones: number conservation (the relaxation-time approximation of P. L. Bhatnagar, E. P. Gross and
M. Krook, Phys. Rev. 94, 511 (1954), and of the phonon Boltzmann equation with energy conservation of the transient
grating: C. Hua and A. J. Minnich, PRB 89, 094302 (2014)); one indicator column per energy shell: elastic
scattering (the number on every shell is conserved).  isotropic_states gives the states of an isotropic band
(radial grid x angles) in 1, 2 or 3 dimensions with the velocity component along the transport direction.

PARALLEL
--------
The (q, omega) points are independent: they run on parallel.pmap (process pool; workers=None: parallel.workers()).
Each point runs with single-threaded BLAS, in the pool as in the serial loop, so the results are bitwise identical
for any number of workers.  Across nodes: give each Slurm array task a slice of the q list (parallel.split).
"""
import warnings

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import linalg as LA

__all__ = ["SpaceTimeBoltzmann", "conserving_relaxation", "isotropic_states", "lifetimes_vectors"]


# ====================================================================== helpers
def _map(func, items, workers):
    """[func(x) for x in items] with single-threaded BLAS in every item (serial and pool alike: identical results)."""
    from .. import parallel
    items = list(items)
    nw = parallel.workers() if workers is None else max(1, int(workers))
    if nw <= 1 or len(items) < 2:
        with parallel.blas_threads(1):
            return [func(x) for x in items]
    return parallel.pmap(func, items, workers=nw)


def conserving_relaxation(w, rates, patterns=None):
    """Symmetric form C = diag(w Gamma) - (w Gamma X) G^-1 (w Gamma X)^T of the relaxation towards the distribution
    with the same conserved quantities X (module text).  w (P,) thermal measure, rates Gamma (P,) or a number,
    patterns X (P, k) (None: no conservation, C = diag(w Gamma); 'number': X = 1).  Dense (P, P)."""
    w = np.asarray(w, float)
    g = np.broadcast_to(np.asarray(rates, float), w.shape)
    wg = w * g
    C = np.diag(wg)
    if patterns is None:
        return C
    X = np.ones((len(w), 1)) if isinstance(patterns, str) and patterns == "number" else \
        np.asarray(patterns, float).reshape(len(w), -1)
    Y = wg[:, None] * X
    G = X.T @ Y
    keep = np.abs(np.diag(G)) > 0                     # patterns that the rates never touch drop out
    Y, G = Y[:, keep], G[np.ix_(keep, keep)]
    return C - Y @ np.linalg.solve(G, Y.T)


def isotropic_states(k, wk, energy, velocity, n_angles=16, dim=3):
    """States of an isotropic band on a radial grid k (weights wk, int dk f ~ sum wk f) times angles, for transport
    along one axis.  Returns dict(k, E, v (P, 1) the velocity component along the axis, cos, measure (P,) with
    sum measure F = int d^dk/(2 pi)^d F, shell (P,) the index of the radial point, X_shell (P, n_k) indicators):
        dim 3: cos = Gauss-Legendre nodes, measure = k^2 wk / (2 pi^2) * w_cos / 2
        dim 2: angles 2 pi (j + 1/2) / n,   measure = k wk / (2 pi) / n
        dim 1: cos = +-1,                   measure = wk / (2 pi)   (k > 0 grid, both directions).
    energy(k), velocity(k): callables (group velocity |v|)."""
    k = np.asarray(k, float)
    wk = np.asarray(wk, float)
    if dim == 3:
        c, wc = np.polynomial.legendre.leggauss(int(n_angles))
        wc = wc / 2.0
        rad = k ** 2 * wk / (2 * np.pi ** 2)
    elif dim == 2:
        th = 2 * np.pi * (np.arange(int(n_angles)) + 0.5) / int(n_angles)
        c, wc = np.cos(th), np.full(int(n_angles), 1.0 / int(n_angles))
        rad = k * wk / (2 * np.pi)
    elif dim == 1:
        c, wc = np.array([-1.0, 1.0]), np.array([1.0, 1.0])
        rad = wk / (2 * np.pi)
    else:
        raise ValueError("dim must be 1, 2 or 3")
    nk, na = len(k), len(c)
    shell = np.repeat(np.arange(nk), na)
    kk = k[shell]
    cos = np.tile(c, nk)
    meas = (rad[:, None] * wc[None, :]).ravel()
    E = np.asarray(energy(kk), float)
    v = np.asarray(velocity(kk), float) * cos
    X = np.zeros((nk * na, nk))
    X[np.arange(nk * na), shell] = 1.0
    return dict(k=kk, E=E, v=v[:, None], cos=cos, measure=meas, shell=shell, X_shell=X)


def lifetimes_vectors(life, T=None):
    """Densities and sources of a lifetimes.Lifetimes in the variable psi (g = (-df0/dE) psi), s = m (-df0/dE):
    {'number': (b, o) = (s, s), 'energy': (s E / T, s E), 'number_current': (b_a, o_a) = (s v_a, s v_a),
     'energy_current': (s E v_a / T, s E v_a)} (vectors of length P; currents (dim, P)).  b = s X is the source of
    a chemical-potential-like (X = 1) or temperature-like (X = E/T) injection, o the density of the charge."""
    st = life.states
    T = life.T if T is None else T
    if T is None:
        raise ValueError("lifetimes_vectors: give the temperature")
    s = st.m * st.weights(T)
    E = st.E
    return {"number": (s, s), "energy": (s * E / T, s * E),
            "number_current": ((s[:, None] * st.v).T, (s[:, None] * st.v).T),
            "energy_current": (((s * E / T)[:, None] * st.v).T, ((s * E)[:, None] * st.v).T)}


# ====================================================================== the solver
class SpaceTimeBoltzmann:
    """(C - i omega W + i W q.v) phi = b S(q, omega) (module text).
        C (P, P) symmetric positive semidefinite (dense or sparse), W (P,) thermal measure, v (P, dim) velocities.
    Modes with W <= w_floor max(W) are pinned at phi = 0 (as LinearBoltzmann).  Vectors o, b given to the methods
    have the full length P.
    tol         relative cut of the zero rates (conserved quantities): Lambda <= tol * max(Lambda) -> 0
    n_relaxons  None (all, exact) or the number of slowest relaxons kept by 'relaxon' and 'pencil'
    workers     processes for the (q, omega) points (None: parallel.workers())."""

    def __init__(self, C, W, v, tol=1e-12, w_floor=1e-14, n_relaxons=None, workers=None, name="space-time Boltzmann",
                 active=None, P=None):
        W = np.asarray(W, float)
        v = np.asarray(v, float)
        v = v[:, None] if v.ndim == 1 else v
        if active is None:                       # mask from the measure
            act = np.flatnonzero(W > w_floor * max(float(np.max(W)), 1e-300))
            self.P = len(W)
        else:                                    # C, W, v already restricted to `active` of a longer vector
            act = np.asarray(active, int)
            self.P = int(P)
        self.active, self.name, self.tol = act, name, float(tol)
        sub = act if active is None else np.arange(len(act))
        self.W = W[sub]
        self.v = v[sub]
        self.dim = self.v.shape[1]
        if sp.issparse(C):
            self.C = LA.symmetrize(LA.submatrix(C.tocsr(), sub))
        else:
            C = np.asarray(C, float)[np.ix_(sub, sub)]
            self.C = 0.5 * (C + C.T)
        self._sq = np.sqrt(self.W)
        self.n_relaxons, self.workers = n_relaxons, workers
        self._rel = None
        self._pencils = {}

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_linear_boltzmann(cls, lb, v, **kw):
        """From a time_dependent.LinearBoltzmann (any mode with a stored C) and the velocities v (P, dim) of its
        states: same C, W and active modes."""
        C = lb.C
        if isinstance(C, spla.LinearOperator) and not sp.issparse(C):
            C = C.matmat(np.eye(len(lb.W)))
        v = np.asarray(v, float)
        v = v[:, None] if v.ndim == 1 else v
        return cls(C, lb.W, v[lb.active], active=lb.active, P=lb.P, **kw)

    @classmethod
    def from_lifetimes(cls, life, **kw):
        """psi variable of a lifetimes.Lifetimes (W = m (-df0/dE), C = W C_life symmetrized, as
        LinearBoltzmann.from_lifetimes), velocities of its states."""
        from .time_dependent import LinearBoltzmann
        lb = LinearBoltzmann.from_lifetimes(life, mode="krylov")
        return cls.from_linear_boltzmann(lb, life.states.v, **kw)

    # ---------------------------------------------------------------- relaxons
    def _a(self, x):
        return np.asarray(x, float)[..., self.active]

    def relaxons(self):
        """dict(rates Lambda (n,), raw (n,) eigenvalues before the cut, Theta (n_act, n) in y = W^1/2 phi, V (dim, n,
        n) velocity matrices, zero (n,) bool): the n slowest relaxons (all unless n_relaxons)."""
        if self._rel is None:
            Cd = self.C.toarray() if sp.issparse(self.C) else self.C
            A = Cd / self._sq[:, None] / self._sq[None, :]
            lam, Th = np.linalg.eigh(0.5 * (A + A.T))
            scale = max(float(np.max(np.abs(lam))), 1e-300)
            rates = np.where(lam > self.tol * scale, lam, 0.0)
            n = len(lam) if self.n_relaxons is None else min(int(self.n_relaxons), len(lam))
            lam, rates, Th = lam[:n], rates[:n], Th[:, :n]
            V = np.stack([Th.T @ (self.v[:, a, None] * Th) for a in range(self.dim)])
            self._rel = dict(rates=rates, raw=lam, Theta=Th, V=V, zero=rates == 0.0)
        return self._rel

    @property
    def rates(self):
        return self.relaxons()["rates"]

    def project(self, x):
        """Relaxon components Theta^T W^-1/2 x of a full-length vector x."""
        return self.relaxons()["Theta"].T @ (self._a(x) / self._sq)

    def relaxon_vectors(self):
        """The relaxons as distributions phi_j = W^-1/2 Theta_j (full length P, columns), W-orthonormal."""
        th = self.relaxons()["Theta"] / self._sq[:, None]
        out = np.zeros((self.P, th.shape[1]))
        out[self.active] = th
        return out

    # ---------------------------------------------------------------- q points
    def _qvec(self, q, direction=None):
        """q as an array (nq, dim): scalars along `direction` (default the first axis) or vectors."""
        q = np.asarray(q, float)
        if q.ndim == 0:
            q = q[None]
        if q.ndim == 1:
            n = np.zeros(self.dim)
            n[0] = 1.0
            if direction is not None:
                n = np.asarray(direction, float)
                n = n / np.linalg.norm(n)
            return q[:, None] * n[None, :]
        if q.shape[1] != self.dim:
            raise ValueError(f"q vectors need {self.dim} components")
        return q

    def _vq(self, qv):
        rel = self.relaxons()
        return np.tensordot(qv, rel["V"], axes=(0, 0))

    # ---------------------------------------------------------------- responses
    def response(self, o, b, q, omegas=0.0, method="auto", direction=None, workers=None):
        """chi(q, omega) = o^T (C - i omega W + i W q.v)^{-1} b, array (nq, n_omega) (module text, Eq. 2).
        q: scalars along `direction` (default the first axis) or vectors (nq, dim).  method 'auto' ('pencil' for
        collinear q when every relaxon decays at each omega, else 'relaxon'), 'relaxon', 'pencil', 'direct'.
        A conserved quantity at q = 0, omega = 0 that overlaps the source gives inf."""
        qv = self._qvec(q, direction)
        om = np.atleast_1d(np.asarray(omegas, float))
        workers = self.workers if workers is None else workers
        if method != "direct":
            self.relaxons()                       # decomposed once, in this process, before the (q, omega) map
        if method == "auto":
            norms = np.linalg.norm(qv, axis=1)
            nz = norms > 0
            collinear = True
            if np.any(nz):
                n0 = qv[np.argmax(norms)] / norms.max()
                collinear = np.allclose(qv - np.outer(qv @ n0, n0), 0.0, atol=1e-12 * norms.max())
            ok = not (np.any(self.relaxons()["zero"]) and np.any(om == 0.0))
            method = "pencil" if (collinear and ok and len(qv) > 2 * max(len(om), 1)) else "relaxon"
        if method == "relaxon":
            return np.array(_map(lambda x: self._relaxon_point(o, b, x, om), list(qv), workers))
        if method == "pencil":
            norms = np.linalg.norm(qv, axis=1)
            n = qv[np.argmax(norms)] / max(norms.max(), 1e-300) if norms.max() > 0 else np.eye(self.dim)[0]
            s = qv @ n
            if not np.allclose(qv, np.outer(s, n), atol=1e-12 * max(norms.max(), 1e-300)):
                raise ValueError("method 'pencil': all q along one direction")
            if len(om) == 1:                          # one decomposition, full BLAS threads
                return self._pencil_eval(o, b, s, n, om[0])[:, None]
            cols = _map(lambda w: self._pencil_eval(o, b, s, n, w), list(om), workers)
            return np.stack(cols, axis=1)
        if method == "direct":
            pts = [(i, j) for i in range(len(qv)) for j in range(len(om))]
            vals = _map(lambda p: self._direct_point(o, b, qv[p[0]], om[p[1]]), pts, workers)
            return np.array(vals).reshape(len(qv), len(om))
        raise ValueError("method must be 'auto', 'relaxon', 'pencil' or 'direct'")

    def _relaxon_point(self, o, b, qv, om):
        rel = self.relaxons()
        oo, bb, lam = self.project(o), self.project(b), rel["rates"]
        out = np.empty(len(om), complex)
        if not np.any(qv):                                        # q = 0: diagonal in the relaxon basis
            for i, w in enumerate(om):
                den = lam - 1j * w
                zero = den == 0
                if np.any(zero & (np.abs(oo * bb) > 1e-10 * max(float(np.max(np.abs(oo * bb))), 1e-300))):
                    out[i] = np.inf
                else:
                    out[i] = np.sum(np.where(zero, 0.0, oo * bb / np.where(zero, 1.0, den)))
            return out
        M = np.diag(lam.astype(complex)) + 1j * self._vq(qv)
        if len(om) > 8:                                           # many frequencies: modes of M once
            mu, R = sla.eig(M)
            c = sla.solve(R, bb.astype(complex))
            a = R.T @ oo
            return np.sum((a * c)[None, :] / (mu[None, :] - 1j * om[:, None]), axis=1)
        for i, w in enumerate(om):
            out[i] = oo @ sla.solve(M - 1j * w * np.eye(len(lam)), bb.astype(complex))
        return out

    def _direct_point(self, o, b, qv, w):
        Cs = sp.csc_matrix(self.C) if not sp.issparse(self.C) else self.C.tocsc()
        M = Cs.astype(complex) + sp.diags(self.W * (-1j * w + 1j * (self.v @ qv)))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                y = spla.splu(sp.csc_matrix(M)).solve(self._a(b).astype(complex))
        except (RuntimeError, RuntimeWarning, sla.LinAlgError):
            return complex(np.inf)
        if not np.all(np.isfinite(y)):
            return complex(np.inf)
        return complex(self._a(o) @ y)

    # ---------------------------------------------------------------- pencil (fixed direction, fixed omega)
    def pencil(self, omega=0.0, direction=None):
        """Eigen-decomposition of K = L^-1/2 V_n L^-1/2, L = Lambda - i omega (module text): dict(kappa (n,),
        X, Xinv (or None when X is orthogonal), Lm12 = L^-1/2, n).  kappa are the (complex) lengths."""
        n = np.zeros(self.dim)
        n[0] = 1.0
        if direction is not None:
            n = np.asarray(direction, float) / np.linalg.norm(direction)
        key = (float(omega), tuple(np.round(n, 14)))
        if key in self._pencils:
            return self._pencils[key]
        rel = self.relaxons()
        L = rel["rates"] - 1j * omega
        if np.any(L == 0):
            raise ValueError("pencil: a conserved quantity (zero rate) at omega = 0 has no static decay length; "
                             "add a relaxing channel (e.g. Gilbert damping) or use omega != 0 / method 'relaxon'")
        Vn = np.tensordot(n, rel["V"], axes=(0, 0))
        if omega == 0.0:
            Lm = 1.0 / np.sqrt(rel["rates"])
            K = Lm[:, None] * Vn * Lm[None, :]
            kap, X = np.linalg.eigh(0.5 * (K + K.T))
            out = dict(kappa=kap.astype(float), X=X, Xinv=None, Lm12=Lm, n=n)
        else:
            Lm = 1.0 / np.sqrt(L)
            K = Lm[:, None] * Vn * Lm[None, :]
            kap, X = sla.eig(K)
            out = dict(kappa=kap, X=X, Xinv=sla.inv(X), Lm12=Lm, n=n)
        self._pencils[key] = out
        return out

    def _pencil_weights(self, o, b, pen):
        oo, bb = self.project(o) * pen["Lm12"], self.project(b) * pen["Lm12"]
        a = pen["X"].T @ oo
        c = pen["X"].T @ bb if pen["Xinv"] is None else pen["Xinv"] @ bb
        return a * c

    def _pencil_eval(self, o, b, s, n, w):
        pen = self.pencil(w, n)
        ac = self._pencil_weights(o, b, pen)
        return np.sum(ac[None, :] / (1.0 + 1j * np.asarray(s)[:, None] * pen["kappa"][None, :]), axis=1)

    def relaxation_lengths(self, o=None, b=None, direction=None, omega=0.0):
        """Static relaxation lengths along `direction` (module text, Eq. 4): dict(lengths |kappa_j| sorted
        descending, kappa (signed), weight a_j c_j of the pair (o, b) when given, longest = the decay length of
        the far profile: the largest |kappa_j| with a nonzero weight (all when o, b are not given))."""
        pen = self.pencil(omega, direction)
        kap = pen["kappa"]
        order = np.argsort(-np.abs(kap))
        out = dict(lengths=np.abs(kap)[order], kappa=kap[order])
        if o is not None and b is not None:
            wgt = self._pencil_weights(o, b, pen)[order]
            out["weight"] = wgt
            big = np.abs(wgt) > 1e-10 * max(float(np.max(np.abs(wgt))), 1e-300)
            out["longest"] = float(out["lengths"][np.argmax(big)]) if np.any(big) else 0.0
        else:
            out["longest"] = float(out["lengths"][0])
        return out

    # ---------------------------------------------------------------- hydrodynamic modes, D(q)
    def modes(self, q, direction=None, workers=None):
        """Eigenvalues mu_j(q) of Lambda + i q.V (the decay rates of the patterns e^{i q.r}), sorted by real part,
        array (nq, n)."""
        qv = self._qvec(q, direction)
        lam = self.relaxons()["rates"]

        def one(x):
            mu = sla.eigvals(np.diag(lam.astype(complex)) + 1j * self._vq(x))
            return mu[np.lexsort((mu.imag, mu.real))]
        return np.array(_map(one, list(qv), self.workers if workers is None else workers))

    def relaxon_diffusion(self, direction=None, mode=0):
        """Diffusion of the slowest relaxon (module text, Eq. 5): dict(Gamma (its rate), D, drift (V_n)_{00},
        length sqrt(D / Gamma) (inf for a conserved mode)).  The slowest relaxon must be non-degenerate."""
        rel = self.relaxons()
        n = np.zeros(self.dim)
        n[0] = 1.0
        if direction is not None:
            n = np.asarray(direction, float) / np.linalg.norm(direction)
        Vn = np.tensordot(n, rel["V"], axes=(0, 0))
        lam = rel["rates"]
        j0 = int(np.argsort(lam, kind="stable")[mode])
        G0 = float(lam[j0])
        others = np.arange(len(lam)) != j0
        gap = lam[others] - G0
        if np.any(gap <= 0):
            raise ValueError("relaxon_diffusion: the slowest relaxon is degenerate (several conserved quantities); "
                             "combine them by hand or add relaxing channels")
        D = float(np.sum(Vn[j0, others] ** 2 / gap))
        return dict(Gamma=G0, D=D, drift=float(Vn[j0, j0]), length=np.sqrt(D / G0) if G0 > 0 else np.inf,
                    gap=float(gap.min()))

    def slowest_mode(self, q, direction=None, workers=None):
        """The diffusion pole along `direction`: dict(q, mu (complex, the mode with the smallest real part),
        Gamma0 (its q = 0 rate), D (Re mu - Gamma0) / q^2) (crossover function, module text)."""
        s = np.asarray(q, float)
        mu = self.modes(s, direction, workers)[:, 0]
        G0 = float(np.min(self.relaxons()["rates"]))
        with np.errstate(divide="ignore", invalid="ignore"):
            D = (mu.real - G0) / s ** 2
        return dict(q=s, mu=mu, Gamma0=G0, D=D)

    def effective_diffusion(self, o, b, q, direction=None, method="relaxon", workers=None):
        """Effective diffusivity of the static response along `direction`:
            chi(q, 0) = chi_s / (Gamma + D_eff(q) q^2),   chi_s = o^T W^-1 b (static susceptibility),
            Gamma = chi_s / chi(0, 0) (0 for a conserved quantity),
        D_eff(q) = (chi_s / chi(q, 0) - Gamma) / q^2: D at q -> 0, suppressed in the ballistic regime (the
        quasi-static suppression of transient-grating experiments; Hua and Minnich 2014).  Defined at every q,
        unlike the diffusion pole, which merges with faster modes.  Returns dict(q, D_eff, Gamma, chi_s)."""
        s = np.asarray(q, float)
        chi_s = float(self._a(o) @ (self._a(b) / self.W))
        c0 = self.response(o, b, [0.0], [0.0], method="relaxon")[0, 0]
        G = 0.0 if not np.isfinite(c0) else float(chi_s / c0.real)
        chi = self.response(o, b, s, [0.0], method=method, direction=direction, workers=workers)[:, 0].real
        with np.errstate(divide="ignore", invalid="ignore"):
            D = (chi_s / chi - G) / s ** 2
        return dict(q=s, D_eff=D, Gamma=G, chi_s=chi_s)

    # ---------------------------------------------------------------- real-space profiles
    def profile_1d(self, o, b, x, omega=0.0, direction=None):
        """Exact profile of a plane (line) source along `direction` (module text, Eq. 4):
        rho(x) = int dq/2pi e^{iqx} chi(q n, omega) as a sum over the pencil lengths; returns (rho(x), local) with
        `local` the weight of delta(x) (states with kappa = 0)."""
        pen = self.pencil(omega, direction)
        ac = self._pencil_weights(o, b, pen)
        kap = pen["kappa"]
        x = np.asarray(x, float)
        scale = max(float(np.max(np.abs(kap))), 1e-300)
        loc = np.abs(kap) <= 1e-13 * scale
        kr = np.where(loc, 1.0, kap)
        side = np.sign(np.real(kr))
        with np.errstate(over="ignore", invalid="ignore"):
            arg = -x[:, None] / kr[None, :]
            g = np.where((x[:, None] * side[None, :] > 0) & ~loc[None, :],
                         side[None, :] / kr[None, :] * np.exp(np.minimum(np.real(arg), 0.0) + 1j * np.imag(arg)), 0.0)
            g0 = np.where((x[:, None] == 0) & ~loc[None, :], 0.5 * side[None, :] / kr[None, :], 0.0)   # x = 0: mean of sides
        rho = (g + g0) @ ac
        local = complex(np.sum(ac[loc]))
        if omega == 0.0:
            return np.real(rho), float(np.real(local))
        return rho, local

    def profile_1d_fft(self, o, b, L, N, omega=0.0, direction=None, method="auto", workers=None):
        """Profile of a plane source on a periodic box of length L (N points) by FFT of chi(q_m n, omega),
        q_m = 2 pi m / L: (x, rho(x)) with x centred on the source.  Periodic images of the infinite-medium profile
        are included (L >> the longest relaxation length for the infinite medium)."""
        qm = 2 * np.pi * np.fft.fftfreq(int(N), d=L / N)
        chi = self.response(o, b, qm, omega, method=method, direction=direction, workers=workers)[:, 0]
        if not np.all(np.isfinite(chi)):
            raise ValueError("profile_1d_fft: chi(q = 0) is infinite (a conserved quantity at omega = 0)")
        rho = np.fft.fftshift(np.fft.ifft(chi)) * N / L
        x = (np.arange(int(N)) - int(N) // 2) * (L / N)
        return x, (np.real(rho) if omega == 0.0 else rho)

    def profile_2d_fft(self, o, b, L, N, omega=0.0, method="relaxon", workers=None):
        """Profile of a point source in the plane (dim 2): chi on the N x N grid q = 2 pi (m1, m2) / L, inverse
        FFT: (x (N,), y (N,), rho (N, N) [x, y]) centred on the source.  At omega = 0, chi(-q) = conj chi(q) is
        used (half of the points)."""
        if self.dim != 2:
            raise ValueError("profile_2d_fft: velocities with two components")
        N = int(N)
        f = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
        Q1, Q2 = np.meshgrid(f, f, indexing="ij")
        qv = np.stack([Q1.ravel(), Q2.ravel()], axis=1)
        idx = np.arange(N * N)
        if omega == 0.0:                                   # one of every (q, -q) pair
            i1, i2 = np.divmod(idx, N)
            partner = ((-i1) % N) * N + ((-i2) % N)
            todo = idx[idx <= partner]
        else:
            partner, todo = None, idx
        vals = self.response(o, b, qv[todo], omega, method=method, workers=workers)[:, 0]
        chi = np.empty(N * N, complex)
        chi[todo] = vals
        if partner is not None:
            rest = idx[idx > partner]
            chi[rest] = np.conj(chi[partner[rest]])
        if not np.all(np.isfinite(chi)):
            raise ValueError("profile_2d_fft: chi(q = 0) is infinite (a conserved quantity at omega = 0)")
        rho = np.fft.fftshift(np.fft.ifft2(chi.reshape(N, N))) * N * N / L ** 2
        x = (np.arange(N) - N // 2) * (L / N)
        return x, x.copy(), (np.real(rho) if omega == 0.0 else rho)
