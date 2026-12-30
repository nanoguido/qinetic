"""
On-shell quadrature of the four-magnon Born rate of collinear antiferromagnets (magnon_interactions.AntiferromagnetQuartic)
at low temperature, where the thermal magnons are soft and nearly linear (c k ~ T).

WHY A SECOND QUADRATURE
-----------------------
AntiferromagnetQuartic.relaxation_rate integrates the energy delta over k3 with the linear triangle (tetrahedron)
method: the weight |M|^2 x (Bose factors) is interpolated linearly between the grid corners, which lie off the energy
shell.  Off shell the Bogoliubov amplitude of soft magnons is not small (each leg carries w^{-1/2}; the Goldstone
cancellation that keeps the on-shell M finite, HKHH Sec. II, holds only on shell), and close to collinear kinematics
(s -> 0) the energy shell is a thin ellipse (ellipsoid) whose minor axes are much smaller than the k3 cells.  The
interpolated weight then converges slowly and irregularly with the grid (square lattice, c k/T = 0.2 ... 0.4: up to a
factor two at n_kp = 200).  Here the delta function is integrated on the shell itself, where M is exact.

METHOD  (shown for 2-2 processes 1 + 2 -> 3 + 4; the formulas of magnon_interactions, section 4)
------
        1/tau_1 = (pi / A_BZ^2) int d^dk2 int d^dk3 |M|^2 delta(f) n2 (1 + n3)(1 + n4) (1 - e^{-E1/T}),
        f(k3) = E1 + E2 - E_b3(k3) - E_b4(P - k3),   P = k1 + k2,
summed over the band triples allowed by S^z (model.combos('2-2', band)).
* Inner integral (k3): the shell f = 0 is star-shaped about its centre C = P/2 (exactly an ellipse / spheroid with
  foci 0 and P for a linear dispersion: semi-axes E_t/2c and sqrt(s)/2c, s = E_t^2 - c^2 P^2 the Mandelstam
  invariant).  With semi-axes a (along P) and b (b1, b2) found by root finding along the axes, the generalized polar
  coordinates
        2D: k3 = C + rho (a cos theta e + b sin theta e_perp),              d^2k3 = a b rho drho dtheta
        3D: k3 = C + rho (a cos theta e + sin theta (b1 cos psi e1 + b2 sin psi e2)),
                                                                         d^3k3 = a b1 b2 rho^2 sin theta drho dtheta dpsi
  turn the delta function into a root rho_0(theta[, psi]) of f along every ray (safeguarded secant/bisection, to
  1e-13 relative), int d^dk3 delta(f) g = int dtheta [dpsi] J rho_0^{d-1} g / |df/drho|.  For a linear dispersion the
  angle theta is the centre-of-mass scattering angle theta* of the sigma-model formula (E3 = (E_t + c P cos theta*)/2).
  Near collinearity the integrand peaks at the tips of the shell (one final magnon soft, 1 + n ~ T/E), within an
  angle ~ b/a of theta = 0, pi: theta is mapped as theta = tau - (1 - eps) sin(2 tau)/2, eps = max(b/a, eps_min),
  which concentrates the nodes at the tips (trapezoid in tau, spectrally accurate for the periodic 2D integrand;
  Gauss-Legendre in tau on [0, pi] in 3D).
* Outer integral (k2): polar (2D) or spherical (3D) coordinates about Gamma aligned with k1 (polar_q_grid,
  spherical_q_grid): Gauss-Legendre in |k2| on panels [0, k1], [k1, 4T/c], [4T/c, r_max], and in the angle chi to k1
  on panels refined geometrically towards chi = 0 (collinear processes, where s -> 0 and the shell degenerates);
  in 3D the azimuth of k2 about k1 by the trapezoid rule.
The vertex and the energies are those of the model (Bogoliubov amplitudes of the Holstein-Primakoff or Dyson-Maleev
quartic terms), so the result is the same Born rate as relaxation_rate, with a quadrature that converges at low T.
1-3 and 3-1 processes (ShellRate.rate(processes=...)): outer variable k2 (1 -> 2 + 3 + 4, P = k1 - k2, E_t = E1 - E2)
or k4 (1 + 2 + 3 -> 4, shell over k2 with k3 = P - k2, P = k4 - k1, E_t = E4 - E1; same sum, unit Jacobian); the
shell {E_a(w) + E_b(P - w) = E_t} is taken about the minimum C of E_a(w) + E_b(P - w) (Newton from P/2; exactly P/2
for equal inversion-symmetric bands), which also serves non-reciprocal or unequal band pairs of 2-2.  Every ray is
tested for star shape about C (f(rho0/2) > 0 > f(3 rho0/2)); failures are counted (ShellRate.nonstar) and the rate
warns.  The region {g < E_t} is periodic in w and may have several components (around P/2 + G/2 and around a soft
final magnon at w = 0 or P): for 1-3 / 3-1 (and 2-2 with components='all') every stationary point reached by Newton
from these starts is a candidate centre, kept if E_t > g there.  Connectivity (connectivity='grid', default): g on a
grid of the reciprocal cell (ShellRate.grid per side), connected components of {g < E_t} by flood fill with the
opposite faces identified; one centre per component.  On every ray from that centre, inside the fundamental cell
centred on it, all the crossings of the shell are found (scan of n_scan samples, bisection) and those whose inner
side lies in the component are summed: shells that are not star-shaped (curved, kidney-shaped components of
non-reciprocal bands) are integrated exactly, each zone point once.  A component the grid does not resolve (fewer
than ShellRate.min_cells cells: a small low-temperature shell) is a star-shaped shell about its centre, one root per
ray.  ('segment': the earlier heuristic, a candidate
kept if the straight segment to every kept centre leaves the region, one root per ray; it counts a curved component
twice and misses the hidden parts of a non-star shell.)  Scope: shells local in k-space (thermal magnons of a gapless or weakly gapped magnet).  Shells of
high-energy magnons over the whole zone may wrap the zone and are flagged: use relaxation_rate(method='triangle')
there (where the triangle method converges, since such shells are not thin).  1 -> 3 needs a non-convex band
(E1 = E2 + E3 + E4 with k1 = k2 + k3 + k4); for the nearest-neighbour square / honeycomb AFMs, with or without gap,
the phase space is empty (both methods give exactly 0).  Parallel: the outer nodes are split over
qinetic.parallel.pmap workers (results identical to the serial sum).

References: Harris, Kumar, Halperin and Hohenberg, PRB 3, 961 (1971) [HKHH]; S. Weinberg, PRL 17, 616 (1966)
(sigma-model amplitude); Chernyshev and Zhitomirsky, RMP 85, 219 (2013).
"""
from math import pi

import numpy as np

from .magnon_interactions import _PROCESSES, bose


# ====================================================================================== quadrature grids
def gauss_panels(edges, n):
    """Gauss-Legendre nodes and weights on consecutive panels [edges[i], edges[i+1]] with n nodes each (n int or one
    per panel)."""
    edges = np.asarray(edges, float)
    ns = np.broadcast_to(np.asarray(n, int), (len(edges) - 1,))
    xs, ws = [], []
    for a, b, m in zip(edges[:-1], edges[1:], ns):
        if b <= a:
            continue
        x, w = np.polynomial.legendre.leggauss(int(m))
        xs.append(0.5 * (b - a) * x + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * w)
    return np.concatenate(xs), np.concatenate(ws)


def _radial_edges(k, T, c, r_max):
    e = [0.0]
    for x in (abs(k), 1.5 * T / c, 4.0 * T / c, 10.0 * T / c, r_max):
        if x > e[-1] * (1 + 1e-9) and x <= r_max:
            e.append(x)
    if e[-1] < r_max:
        e.append(r_max)
    return np.array(e)


def _angle_edges(n_geo, first=0.02, last=pi):
    """[0, first, 2 first, 4 first, ..., last]: panels refined geometrically towards the collinear direction."""
    e = [0.0, first]
    while e[-1] * 3 < last:
        e.append(e[-1] * 3)
    e.append(last)
    return np.array(e[: n_geo + 2] if n_geo else e)


class QGrid:
    """Nodes q (Nq, d) and weights w (Nq,) of the k2 integral: sum_j w_j g(q_j) ~ int d^dq g(q)."""

    def __init__(self, q, w):
        self.q, self.w = np.asarray(q, float), np.asarray(w, float)

    def __len__(self):
        return len(self.w)


def polar_q_grid(k, T, c, n_r=12, n_chi=8, r_max=None, first=0.02):
    """Polar grid of the k2 plane aligned with k1 = k: Gauss-Legendre in r on the panels [0, |k|], [|k|, 1.5T/c],
    [1.5T/c, 4T/c], [4T/c, 10T/c], [10T/c, r_max] (r_max = 30 T/c: the Bose tail e^{-30}), and in the angle chi
    in [0, pi] on panels refined geometrically towards chi = 0, mirrored to [-pi, 0] (no reflection symmetry is
    assumed).  d^2q = r dr dchi."""
    k = np.asarray(k, float)
    r_max = 30.0 * T / c if r_max is None else float(r_max)
    r, wr = gauss_panels(_radial_edges(np.linalg.norm(k), T, c, r_max), n_r)
    ch, wc = gauss_panels(_angle_edges(0, first), n_chi)
    ch, wc = np.r_[ch, -ch], np.r_[wc, wc]
    phi0 = np.arctan2(k[1], k[0])
    R, X = np.meshgrid(r, ch, indexing="ij")
    W = (wr * r)[:, None] * wc[None, :]
    q = np.stack([R * np.cos(X + phi0), R * np.sin(X + phi0)], -1).reshape(-1, 2)
    return QGrid(q, W.ravel())


def _frame(e):
    """Orthonormal e1, e2 perpendicular to the unit vectors e (..., 3)."""
    e = np.asarray(e, float)
    trial = np.where(np.abs(e[..., :1]) < 0.9, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    e1 = np.cross(e, trial)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    return e1, np.cross(e, e1)


def spherical_q_grid(k, T, c, n_r=10, n_chi=6, n_psi=8, r_max=None, first=0.02):
    """Spherical grid of k2 about Gamma with the polar axis along k1 = k: Gauss-Legendre in r (panels as
    polar_q_grid) and in the polar angle chi on panels refined towards chi = 0 (weight sin chi), trapezoid in the
    azimuth psi (n_psi points).  d^3q = r^2 sin chi dr dchi dpsi."""
    k = np.asarray(k, float)
    r_max = 30.0 * T / c if r_max is None else float(r_max)
    r, wr = gauss_panels(_radial_edges(np.linalg.norm(k), T, c, r_max), n_r)
    ch, wc = gauss_panels(_angle_edges(0, first), n_chi)
    ps = 2 * pi * (np.arange(n_psi) + 0.5) / n_psi
    e = k / np.linalg.norm(k)
    e1, e2 = _frame(e)
    R, X, Y = np.meshgrid(r, ch, ps, indexing="ij")
    W = (wr * r ** 2)[:, None, None] * (wc * np.sin(ch))[None, :, None] * np.full(n_psi, 2 * pi / n_psi)[None, None]
    d = (np.cos(X)[..., None] * e + np.sin(X)[..., None] * (np.cos(Y)[..., None] * e1 + np.sin(Y)[..., None] * e2))
    return QGrid((R[..., None] * d).reshape(-1, 3), W.ravel())


# ====================================================================================== root finding on rays
def _ray_root(f, lo, hi, flo, fhi, scale, iters=200, ftol=1e-16, rtol=1e-14):
    """Vectorized root of the decreasing functions f(rho) on [lo, hi] (f(lo) > 0 >= f(hi)) by the Illinois method
    (modified regula falsi, superlinear and always bracketed; bisection when a step leaves the bracket).  A ray is
    frozen once its bracket is below rtol hi or |f| <= ftol scale (round-off), so that every ray's root is independent
    of the other rays in the block (results identical for any split of the k2 nodes)."""
    lo, hi, Flo, Fhi = (np.array(x, float) for x in (lo, hi, flo, fhi))
    scale = np.broadcast_to(np.asarray(scale, float), lo.shape)
    x = hi.copy()
    side = np.zeros(lo.shape, int)
    done = np.zeros(lo.shape, bool)
    for _ in range(iters):
        xn = (lo * Fhi - hi * Flo) / (Fhi - Flo)
        bad = ~np.isfinite(xn) | (xn <= lo) | (xn >= hi)
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        fn = f(xn)
        act = ~done
        pos = fn > 0
        x = np.where(act, xn, x)
        nlo = np.where(pos, xn, lo); nFlo = np.where(pos, fn, Flo)
        nhi = np.where(pos, hi, xn); nFhi = np.where(pos, Fhi, fn)
        nFhi = np.where(pos & (side == 1), 0.5 * nFhi, nFhi)       # an end point kept twice: halve its value
        nFlo = np.where(~pos & (side == -1), 0.5 * nFlo, nFlo)
        lo, Flo = np.where(act, nlo, lo), np.where(act, nFlo, Flo)
        hi, Fhi = np.where(act, nhi, hi), np.where(act, nFhi, Fhi)
        side = np.where(act, np.where(pos, 1, -1), side)
        done |= act & ((np.abs(fn) <= ftol * scale) | (hi - lo <= rtol * np.abs(hi)))
        if np.all(done):
            break
    return x


def _bracket(f, guess, f0, tries=60):
    """[lo, hi] around the root of f (decreasing from f(0) = f0 > 0) for every ray, starting from guess: hi = 1.05
    guess doubled until f(hi) <= 0, lo = 0.95 guess if f > 0 there (else 0).  Returns lo, hi, f(lo), f(hi)."""
    g = np.array(guess, float)
    hi = 1.05 * g
    fh = f(hi)
    for _ in range(tries):
        bad = fh > 0
        if not np.any(bad):
            break
        hi = np.where(bad, hi * 2.0, hi)
        fh = np.where(bad, f(hi), fh)
    lo = np.minimum(0.95 * g, 0.5 * hi)
    fl = f(lo)
    okl = fl > 0
    return np.where(okl, lo, 0.0), hi, np.where(okl, fl, f0), fh


# ====================================================================================== the rate
# shell geometry of every process kind: outer variable v (the k2 grid node), shell variable w and partner P - w
#   2-2  1 + 2 -> 3 + 4 : v = k2 (in),  w = k3 (out), P - w = k4 (out), P = k1 + k2, E_t = E1 + E2(v)
#   1-3  1 -> 2 + 3 + 4 : v = k2 (out), w = k3 (out), P - w = k4 (out), P = k1 - k2, E_t = E1 - E2(v)
#   3-1  1 + 2 + 3 -> 4 : v = k4 (out), w = k2 (in),  P - w = k3 (in),  P = k4 - k1, E_t = E4(v) - E1
# (the sums over (k2, k3) and over (k4, k2) are the same sum: unit Jacobian)
_GEOMETRY = {"2-2": (1.0, 1.0), "1-3": (-1.0, -1.0), "3-1": (1.0, 1.0)}      # (sign of v in P, sign of E(v) in E_t)


class ShellRate:
    """On-shell Born rate of the four-magnon processes of an AntiferromagnetQuartic (module text).
        model   : magnon_interactions.AntiferromagnetQuartic (two- or three-dimensional)
        n_theta : nodes of the shell angle theta (2D: trapezoid in tau on [0, 2 pi); 3D: Gauss-Legendre on [0, pi])
        n_psi   : 3D: trapezoid nodes of the shell azimuth psi
        eps_min : smallest tip-clustering parameter of the theta map
        chunk   : outer nodes per vectorized block
        soft    : shell points with a final energy below soft x T are left out (round-off of the Goldstone
                  cancellation; their exact contribution is O(soft))
        components: 'auto' (2-2: one shell about the stationary point reached from P/2, the low-temperature case;
                  1-3 / 3-1: all candidate components, module text) or 'all' (candidate components for every process)
    After a rate, `nonstar` counts the rays on which the star-shape test failed (f(rho0/2) <= 0 or f(3 rho0/2) >= 0);
    it must be 0 for the result to be trusted."""

    def __init__(self, model, n_theta=64, n_psi=16, eps_min=1e-3, chunk=None, soft=1e-6, components="auto",
                 connectivity="grid", grid=None, n_scan=96, min_cells=None):
        self.m = model
        self.components = components
        if connectivity not in ("grid", "segment"):
            raise ValueError("ShellRate: connectivity 'grid' or 'segment'")
        self.connectivity = connectivity
        self.grid = int(grid) if grid else (96 if model.dim == 2 else 32)
        self.n_scan = int(n_scan)
        self.min_cells = int(min_cells) if min_cells is not None else (16 if model.dim == 2 else 8)
        self.soft = float(soft)
        self.dim = model.dim
        self.n_theta, self.n_psi, self.eps_min = int(n_theta), int(n_psi), float(eps_min)
        self.chunk = chunk or (16 if self.dim == 2 else 2)
        self.nonstar = 0

    # ---------------------------------------------------------------- energies of single bands
    def _E(self, p, b):
        return self.m.energies(p)[..., b]

    def _symmetric(self, ba, bb):
        """E_ba(w) = E_bb(w) = E_ba(-w) (checked at random points): the shell is symmetric about P/2."""
        key = (ba, bb)
        if not hasattr(self, "_sym"):
            self._sym = {}
        if key not in self._sym:
            w = np.random.default_rng(5).uniform(-2.0, 2.0, (12, self.dim))
            Ea, Eb, Em = self._E(w, ba), self._E(w, bb), self._E(-w, ba)
            tol = 1e-10 * (1 + np.max(np.abs(Ea)))
            self._sym[key] = bool(np.max(np.abs(Ea - Eb)) < tol and np.max(np.abs(Ea - Em)) < tol)
        return self._sym[key]

    def _f(self, Et, Cc, d, ba, bb, P):
        """f(rho) = E_t - E_ba(w) - E_bb(P - w) on the rays w = Cc + rho d."""
        def f(rho):
            w = Cc + rho[..., None] * d
            return Et - self._E(w, ba) - self._E(P - w, bb)
        return f

    def _semi_axis(self, Et, Cc, d, ba, bb, P, f0, guess):
        f = self._f(Et, Cc, d, ba, bb, P)
        lo, hi, fl, fh = _bracket(f, guess, f0)
        return _ray_root(f, lo, hi, fl, fh, np.abs(Et))

    def _centre(self, P, ba, bb, steps=4, h=1e-5, start=None):
        """Stationary point of g(w) = E_ba(w) + E_bb(P - w) (Newton with finite differences) from start (default P/2;
        exactly P/2 for equal, inversion-symmetric bands): the point about which the shell {g = E_t} is star-shaped."""
        C = 0.5 * P if start is None else np.array(start, float)
        d = self.dim
        g = lambda w: self._E(w, ba) + self._E(P - w, bb)
        if start is None and self._symmetric(ba, bb):
            return C
        I = np.eye(d)
        for _ in range(steps):
            grad = np.stack([(g(C + h * I[i]) - g(C - h * I[i])) / (2 * h) for i in range(d)], -1)
            g0 = g(C)
            H = np.empty(C.shape[:-1] + (d, d))
            for i in range(d):
                for j in range(d):
                    if i == j:
                        H[..., i, i] = (g(C + h * I[i]) - 2 * g0 + g(C - h * I[i])) / h ** 2
                    else:
                        H[..., i, j] = (g(C + h * (I[i] + I[j])) - g(C + h * (I[i] - I[j])) - g(C - h * (I[i] - I[j]))
                                        + g(C - h * (I[i] + I[j]))) / (4 * h * h)
            step = np.linalg.solve(H + 1e-12 * np.eye(d), grad[..., None])[..., 0]
            C = C - np.where(np.all(np.isfinite(step), -1, keepdims=True), step, 0.0)
        return C

    def _component_labels(self, P, Et, ba, bb, cands):
        """Connected component of the periodic region {g(w) = E_ba(w) + E_bb(P - w) < E_t} that holds each candidate
        centre: g on an n^d grid of the reciprocal cell (n = self.grid), components by flood fill
        (scipy.ndimage.label, face neighbours) with the opposite faces of the cell identified (union-find).  Returns
        a list (one per candidate) of integer labels (nv,): equal labels = same component; a candidate whose grid
        cell is outside the region (a component thinner than the grid) gets a label of its own."""
        from scipy import ndimage
        m, d, n = self.m, self.dim, self.grid
        u = (np.stack(np.meshgrid(*([np.arange(n)] * d), indexing="ij"), -1).reshape(-1, d) + 0.5) / n
        W = u @ m.b                                                     # (n^d, d) grid of the reciprocal cell
        binv = np.linalg.inv(m.b)
        nv = len(P)
        out = [np.zeros(nv, np.int64) for _ in cands]
        grids = np.zeros((nv,) + (n,) * d, np.int64)
        fresh = -1
        for s in range(nv):
            g = self._E(W, ba) + self._E(P[s] - W, bb)
            reg = (g < Et[s]).reshape((n,) * d)
            lab, nl = ndimage.label(reg)
            parent = np.arange(nl + 1)

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x
            for ax in range(d):                                         # periodic: glue opposite faces
                a = np.take(lab, 0, axis=ax).ravel()
                b = np.take(lab, n - 1, axis=ax).ravel()
                for x, y in zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)]):
                    rx, ry = find(x), find(y)
                    if rx != ry:
                        parent[max(rx, ry)] = min(rx, ry)
            root = np.array([find(x) for x in range(nl + 1)])
            grids[s] = root[lab]
            for c, C in enumerate(cands):
                f = np.mod(C[s] @ binv, 1.0)
                idx = tuple(np.minimum((f * n).astype(int), n - 1))
                l0 = lab[idx]
                if l0 == 0:
                    out[c][s] = fresh
                    fresh -= 1
                else:
                    out[c][s] = find(l0)
        return out, grids

    def _crossings(self, ff, C, D, node, grids, labc):
        """All roots of f along the rays C + rho D (flat ray index), rho in the fundamental cell centred at C (the
        reciprocal cell of side 1 in fractional coordinates about C: every point of the zone counted once), by a scan
        of n_scan uniform and n_scan/2 geometric samples and bisection; a root is kept if the grid label of the last inner sample (f > 0) equals
        the component label labc[node].  Returns (ray index, rho, number of roots whose label is not resolved by
        the grid, which are dropped)."""
        m, d = self.m, self.dim
        n = grids.shape[1]
        binv = np.linalg.inv(m.b)
        fr = D @ binv
        rmax = np.min(0.5 / np.maximum(np.abs(fr), 1e-300), axis=1) * (1 - 1e-9)
        Ns = self.n_scan
        # uniform samples plus geometric ones towards the centre (shells much smaller than the cell, low T)
        sj = np.unique(np.concatenate([np.linspace(0.0, 1.0, Ns + 1), np.geomspace(1e-6, 1.0, Ns // 2 + 1)]))
        allx = np.arange(len(D))
        F = np.stack([ff(allx, rmax * x) for x in sj], 1)
        inside = F > 0
        ri, ji = np.nonzero(inside[:, :-1] != inside[:, 1:])
        if len(ri) == 0:
            return ri, np.zeros(0), 0
        lo, hi = rmax[ri] * sj[ji], rmax[ri] * sj[ji + 1]
        flo = F[ri, ji]
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = ff(ri, mid)
            same = (fm > 0) == (flo > 0)
            lo, flo = np.where(same, mid, lo), np.where(same, fm, flo)
            hi = np.where(same, hi, mid)
        rho = 0.5 * (lo + hi)
        jin = np.where(inside[ri, ji], ji, ji + 1)                         # last inner sample
        win = C[ri] + (rmax[ri] * sj[jin])[:, None] * D[ri]
        base = np.floor(np.mod(win @ binv, 1.0) * n).astype(int)
        nd = node[ri]
        lab = np.zeros(len(ri), np.int64)
        # the sample is inside at the scan resolution; if its grid cell is not (a thinner neck than the grid), the
        # nearest labelled neighbour cell (face and corner neighbours) is used
        offs = [np.zeros(d, int)] + [np.array(o) - 1 for o in np.ndindex(*(3,) * d) if any(x != 1 for x in o)]
        for o in offs:
            idx = np.mod(base + o, n)
            cand = grids[(nd,) + tuple(idx.T)]
            lab = np.where(lab == 0, cand, lab)
        own = labc[nd]
        unres = int(np.sum((lab == 0) & (own > 0)))
        keep = (lab == own) | ((own < 0) & (lab == 0))      # a component thinner than the grid: unlabelled roots
        return ri[keep], rho[keep], unres

    # ---------------------------------------------------------------- shell integral for a block of outer nodes
    def _block(self, proc, k1, band, T, v, combo, F1, E1):
        m = self.m
        d = self.dim
        b2, b3, b4 = combo
        sP, sE = _GEOMETRY[proc]
        bv = b4 if proc == "3-1" else b2                                   # band of the outer variable
        ba, bb = (b2, b3) if proc == "3-1" else (b3, b4)                   # bands of w and P - w
        nv = len(v)
        Eva, tva = m.modes(v)
        Ev = Eva[:, bv]
        P = sP * v + (-k1 if proc == "3-1" else k1)                        # 2-2: k1 + v, 1-3: k1 - v, 3-1: v - k1
        Et = sE * Ev + (-E1 if proc == "3-1" else E1)
        out = np.zeros(nv)
        okE = (Et > 0) & (Ev > 0)
        if not np.any(okE):
            return out
        sel = np.flatnonzero(okE)
        P, Et, Ev, v = P[sel], Et[sel], Ev[sel], v[sel]
        tv = tva[sel][..., :, bv]
        # centres of the components of the region {g(w) = E_ba(w) + E_bb(P - w) < E_t} (periodic in w): the stationary
        # points reached by Newton from P/2 + G/2 (the minimum for convex bands; G/2 over the half reciprocal vectors)
        # and from w = 0 and w = P (the minima with a soft final magnon: high-energy 1 -> 3 decays, flat bands).  A
        # candidate is kept if E_t > g there and the segment to every kept centre leaves the region (a separate
        # component); each component is integrated about its centre and tested for star shape.
        gfun = lambda C, P=P: self._E(C, ba) + self._E(P - C, bb)
        cands = [self._centre(P, ba, bb)]
        if proc != "2-2" or self.components == "all":
            cands += [self._centre(P, ba, bb, start=0.5 * P + 0.5 * np.asarray(G) @ m.b)
                      for G in list(np.ndindex(*(2,) * d))[1:]]
            cands += [self._centre(P, ba, bb, start=np.zeros_like(P)), self._centre(P, ba, bb, start=P)]
        kept, uses, klabs = [], [], []
        multi = len(cands) > 1 and self.connectivity == "grid"
        grids = None
        if multi:
            labs, grids = self._component_labels(P, Et, ba, bb, cands)
            lam = np.linspace(0.0, 1.0, 17)[1:-1]
            for C, lab in zip(cands, labs):
                use = Et - gfun(C) > 0
                for Ck, lk, uk in zip(kept, klabs, uses):
                    same = lk == lab
                    small = (lk < 0) | (lab < 0)          # a component below the grid resolution: segment test
                    if np.any(small & uk & use):
                        seg = np.max([gfun(Ck + t * (C - Ck)) for t in lam], axis=0)
                        same = np.where(small, (seg < Et) | (np.linalg.norm(C - Ck, axis=-1) <= 1e-6), same)
                    use &= ~(uk & same)
                kept.append(C)
                uses.append(use)
                klabs.append(lab)
        else:
            lam = np.linspace(0.0, 1.0, 17)[1:-1]
            for C in cands:
                use = Et - gfun(C) > 0
                for Ck, uk in zip(kept, uses):
                    seg = np.max([gfun(Ck + t * (C - Ck)) for t in lam], axis=0)
                    use &= ~uk | ((seg >= Et) & (np.linalg.norm(C - Ck, axis=-1) > 1e-6))
                kept.append(C)
                uses.append(use)
                klabs.append(None)
        P_a, Et_a, Ev_a, v_a, tv_a, sel_a = P, Et, Ev, v, tv, sel
        for Cc_all, use, labc in zip(kept, uses, klabs):
            P, Et, Ev, v, tv, sel = P_a, Et_a, Ev_a, v_a, tv_a, sel_a
            Cc = Cc_all
            f0 = Et - self._E(Cc, ba) - self._E(P - Cc, bb)
            Pn = np.linalg.norm(P, axis=-1)
            ok = (f0 > 0) & use
            if not np.any(ok):
                continue
            sel2 = np.flatnonzero(ok)
            sel = sel[sel2]
            P, Pn, Et, Ev, v, tv, Cc, f0 = (x[sel2] for x in (P, Pn, Et, Ev, v, tv, Cc, f0))
            e = np.where(Pn[:, None] > 1e-12, P / np.maximum(Pn, 1e-300)[:, None], np.eye(d)[0])
            a0 = np.maximum(0.5 * Pn, 1e-3)
            if d == 2:
                ep = np.stack([-e[:, 1], e[:, 0]], -1)
                a = self._semi_axis(Et, Cc, e, ba, bb, P, f0, a0)
                a = np.where(np.isfinite(a) & (a > 0), a, a0)
                b = self._semi_axis(Et, Cc, ep, ba, bb, P, f0, np.maximum(0.5 * a, 1e-14))
                b = np.where(np.isfinite(b) & (b > 0), b, a)
                eps = np.clip(b / a, self.eps_min, 1.0)
                n = self.n_theta
                tau = 2 * pi * np.arange(n) / n
                th = tau[None] - (1 - eps[:, None]) * 0.5 * np.sin(2 * tau)[None]
                dth = (1 - (1 - eps[:, None]) * np.cos(2 * tau)[None]) * (2 * pi / n)   # dtheta/dtau x trapezoid weight
                dirs = (a[:, None, None] * np.cos(th)[..., None] * e[:, None]
                        + b[:, None, None] * np.sin(th)[..., None] * ep[:, None])        # (nv, n, 2)
                jac = (a * b)[:, None] * dth
                power = 1
            else:
                e1, e2 = _frame(e)
                a = self._semi_axis(Et, Cc, e, ba, bb, P, f0, a0)
                b1 = self._semi_axis(Et, Cc, e1, ba, bb, P, f0, np.maximum(0.5 * a, 1e-14))
                b2_ = self._semi_axis(Et, Cc, e2, ba, bb, P, f0, np.maximum(0.5 * a, 1e-14))
                eps = np.clip(np.minimum(b1, b2_) / a, self.eps_min, 1.0)
                x, wq = np.polynomial.legendre.leggauss(self.n_theta)
                tau = 0.5 * pi * (x + 1)
                wt = 0.5 * pi * wq
                th = tau[None] - (1 - eps[:, None]) * 0.5 * np.sin(2 * tau)[None]          # (nv, nt)
                dth = (1 - (1 - eps[:, None]) * np.cos(2 * tau)[None]) * wt[None]
                ps = 2 * pi * (np.arange(self.n_psi) + 0.5) / self.n_psi
                ct, st = np.cos(th)[..., None, None], np.sin(th)[..., None, None]
                cp, sp_ = np.cos(ps)[None, None, :, None], np.sin(ps)[None, None, :, None]
                dirs = (a[:, None, None, None] * ct * e[:, None, None]
                        + st * (b1[:, None, None, None] * cp * e1[:, None, None]
                                + b2_[:, None, None, None] * sp_ * e2[:, None, None]))  # (nv, nt, np, 3)
                jac = ((a * b1 * b2_)[:, None] * np.sin(th) * dth)[..., None] * (2 * pi / self.n_psi)
                jac = np.broadcast_to(jac, dirs.shape[:-1])
                power = 2
            shp = dirs.shape[:-1]
            ext = (slice(None),) + (None,) * (len(shp) - 1)
            nper = int(np.prod(shp[1:]))
            Df = dirs.reshape(-1, d)
            Cf = np.broadcast_to(Cc[ext], shp + (d,)).reshape(-1, d)
            Pf = np.broadcast_to(P[ext], shp + (d,)).reshape(-1, d)
            Etf = np.broadcast_to(Et[ext], shp).reshape(-1)
            node = np.repeat(np.arange(len(sel)), nper)
            jacf = np.asarray(jac).reshape(-1)

            def ff(ix, rho):
                w = Cf[ix] + rho[:, None] * Df[ix]
                return Etf[ix] - self._E(w, ba) - self._E(Pf[ix] - w, bb)
            def single_root():
                f0B = np.broadcast_to(f0[ext], shp)
                EtB = np.broadcast_to(Et[ext], shp)
                f = self._f(EtB, np.broadcast_to(Cc[ext], shp + (d,)), dirs, ba, bb,
                            np.broadcast_to(P[ext], shp + (d,)))
                lo, hi, fl, fh = _bracket(f, np.ones(shp), f0B)
                r = _ray_root(f, lo, hi, fl, fh, EtB)
                bad = ((f(0.5 * r) <= 0) | (f(1.5 * r) >= 0)).reshape(-1)
                return r.reshape(-1), bad
            if multi:
                # every crossing of the shell on every ray inside the fundamental cell centred at C, kept if the
                # region on its inner side belongs to this component (grid labels): shells of any shape.  A
                # component that the grid does not resolve (fewer than min_cells cells) is a small shell about its
                # centre: one root per ray, as without connectivity
                gl = grids[sel2]
                lc = labc[sel2]
                ncell = np.array([np.sum(gl[i] == lc[i]) if lc[i] > 0 else 0 for i in range(len(sel))])
                small = ncell < self.min_cells
                ri, rho = np.zeros(0, int), np.zeros(0)
                if not np.all(small):
                    ri, rho, unres = self._crossings(ff, Cf, Df, node, gl, np.where(small, 0, lc))
                    keep = ~small[node[ri]]
                    ri, rho = ri[keep], rho[keep]
                    self.nonstar += unres                   # unresolved roots of resolved components only
                if np.any(small):
                    r1, bad = single_root()
                    take = small[node]
                    self.nonstar += int(np.sum(bad & take))
                    ri = np.concatenate([ri, np.flatnonzero(take)])
                    rho = np.concatenate([rho, r1[take]])
            else:
                rho, bad = single_root()
                self.nonstar += int(np.sum(bad))
                ri = np.arange(len(rho))
            if len(ri) == 0:
                continue
            h = 1e-6 * rho
            dfdr = (ff(ri, rho + h) - ff(ri, rho - h)) / (2 * h)
            nd = node[ri]
            w = Cf[ri] + rho[:, None] * Df[ri]
            wp = Pf[ri] - w
            Ewa, twa = m.modes(w)
            Epa, tpa = m.modes(wp)
            Ew, Ep = Ewa[..., ba], Epa[..., bb]
            s2, s3, outs, pref = _PROCESSES[proc]
            vB, tvB, EvB = v[nd], tv[nd], Ev[nd]
            if proc == "3-1":                       # legs 2 = w, 3 = P - w (in), 4 = v (out)
                k2, t2, k3, t3, k4, t4 = w, twa[..., :, b2], wp, tpa[..., :, b3], vB, tvB
                E2, E3, E4 = Ew, Ep, EvB
            else:                                   # legs 2 = v, 3 = w, 4 = P - w
                k2, t2, k3, t3, k4, t4 = vB, tvB, w, twa[..., :, b3], wp, tpa[..., :, b4]
                E2, E3, E4 = EvB, Ew, Ep
            F2 = m._leg(t2, k2, b2, outs[0])
            F3 = m._leg(t3, k3, b3, outs[1])
            F4 = m._leg(t4, k4, b4, outs[2])
            M = m._amplitude([F1, F2, F3, F4])
            nn = [bose(np.maximum(x, 1e-300), T) for x in (E2, E3, E4)]
            fwd = np.ones(len(ri))
            for x, o in zip(nn, outs):
                fwd = fwd * ((1 + x) if o else x)
            g = np.abs(M) ** 2 * fwd * -np.expm1(-E1 / T)
            # the tips of a nearly collinear shell reach a soft final magnon, where M is a cancellation of terms ~ E^-1/2
            # (lost to round-off); there the exact integrand is bounded (|M|^2 ~ E, 1 + n ~ T/E) on an angle ~ b/a: dropped
            g = np.where(np.minimum(np.minimum(E2, E3), E4) > self.soft * T, g, 0.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                val = jacf[ri] * rho ** power * g / np.abs(dfdr)
            val = np.where(np.isfinite(val), val, 0.0)
            out[sel] += np.bincount(nd, weights=val, minlength=len(sel))
        return out

    def integrand(self, k, band, T, q, process="2-2"):
        """sum over band triples of the shell integral of |M|^2 delta(f) x (detailed Bose factor) at the outer nodes q
        (Nq, d) (k2 for '2-2' and '1-3', k4 for '3-1'), without the prefactor of the process / A_BZ^2."""
        m = self.m
        k = np.asarray(k, float)
        E1a, t1 = m.modes(k)
        E1 = float(E1a[band])
        F1 = m._leg(t1[:, band], k, band, False)
        q = np.asarray(q, float)
        out = np.zeros(len(q))
        for combo in m.combos(process, band):
            for s in range(0, len(q), self.chunk):
                out[s:s + self.chunk] += self._block(process, k, band, T, q[s:s + self.chunk], combo, F1, E1)
        return out

    def rate(self, k, band, T, qgrid, workers=None, parts=None, processes=("2-2",), by_process=False):
        """Born relaxation rate 1/tau of mode (band, k) for the processes ('2-2', '1-3', '3-1') with the outer nodes
        of qgrid (polar_q_grid / spherical_q_grid at low T, bz_q_grid over the whole zone); workers:
        qinetic.parallel.pmap processes over blocks of nodes (the sum is done in the serial order: identical results).
        by_process: {process: rate}."""
        from .. import parallel
        nw = parallel.workers(workers) if workers is None else int(workers)
        n = len(qgrid)
        nparts = parts or (1 if nw <= 1 else min(n, 8 * nw))
        sl = [parallel.split(n, nparts, i) for i in range(nparts)]
        res = {}
        total = 0

        def part(s, proc):
            self.nonstar = 0
            return self.integrand(k, band, T, qgrid.q[s], proc), self.nonstar
        for proc in processes:
            vals = parallel.pmap(lambda s: part(s, proc), sl, workers=nw)
            g = np.concatenate([x[0] for x in vals])
            total += sum(x[1] for x in vals)
            res[proc] = float(_PROCESSES[proc][3] * np.dot(qgrid.w, g) / self.m.bz_area ** 2)
        self.nonstar = total
        if total:
            import warnings
            warnings.warn(f"ShellRate: {total} shell rays failed the star-shape test (a shell that is not star-shaped "
                          "about its centre, or that wraps the zone: high-energy / whole-zone kinematics); the rate is "
                          "not reliable there, use relaxation_rate(method='triangle')", RuntimeWarning, stacklevel=2)
        return res if by_process else float(sum(res.values()))


def bz_q_grid(model, n):
    """Midpoint grid of the whole reciprocal cell (n per side): outer nodes for rates at high T or of high-energy
    modes (1-3 / 3-1 processes of gapped magnets)."""
    q, w = model.bz_patch(n).centers()
    return QGrid(q, np.full(len(q), w))


def sigma_model_scale(model, T):
    """(T^{2d-1} / (c^{2d-4} rho_s^2), c) of the classical Heisenberg Neel AFM on the square / simple cubic lattice
    (rho_s = J S^2 a^{2-d}, c = 2 sqrt(d) J S, a = 1): the unit of the scaling function f_d(c k / T) of the sigma-model
    Born rate, 1/tau = T^3/rho_s^2 f_2 (d = 2), T^5/(c^2 rho_s^2) f_3 (d = 3).  (Power counting of the golden rule:
    1/E1 x d^dp2/E2 x dPhi_2 x |A|^2 ~ p^{2d-1} c^3 / rho_s^2 with p = T/c.)"""
    S = model.S
    d = model.dim
    J = float(np.max([abs(b[3]) for b in model.bonds]))
    c = 2 * np.sqrt(d) * J * S
    rho = J * S ** 2
    return T ** (2 * d - 1) / (c ** (2 * d - 4) * rho ** 2), c


__all__ = ["ShellRate", "QGrid", "polar_q_grid", "spherical_q_grid", "bz_q_grid", "gauss_panels", "sigma_model_scale"]
