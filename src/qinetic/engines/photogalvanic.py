"""
Second-order dc photocurrents of non-interacting fermions (band insulators and metals at T >= 0): shift and injection
currents in the length gauge, by sum over states, for tight-binding Bloch Hamiltonians in 1, 2 or 3 dimensions.

Conventions (hbar = 1, carrier charge q, energies in the model unit, lengths in the lattice unit)
--------------------------------------------------------------------------------------------------
* Field E(t) = E e^{-i w t} + E^* e^{+i w t};  dc current J^a = 2 sigma^{abc}(w) Re[E^b E^{c*}] (shift) and
  dJ^a/dt = eta^{abc}(w) E^b E^{c*} (injection).
* Tight-binding position operator diagonal in the orbitals at positions r_i (the usual tight-binding approximation);
  the Bloch Hamiltonian is taken in the position gauge, H(k) = sum_R H(R) e^{i k.(R + r_j - r_i)}, with exact
  derivatives v^a = d_a H, w^{ab} = d_a d_b H.  Eigenstates |n>, energies e_n, w_nm = e_n - e_m, f_nm = f_n - f_m,
  Delta^a_nm = v^a_nn - v^a_mm, interband position r^a_nm = v^a_nm / (i w_nm) (n != m).
* Generalized (covariant) derivative r^b_{nm;a} = d_a r^b_nm - i (A^a_nn - A^a_mm) r^b_nm, from the tight-binding sum
  rule (Sipe and Shkrebtii, PRB 61, 5337 (2000); with the d_a d_b H term of a lattice model: Cook, Fregoso, de Juan,
  Coh and Moore, Nat. Commun. 8, 14176 (2017), Methods), derived in this module's docstring of covariant_r:
      r^b_{nm;a} = (-i / w_nm) [ w^{ab}_nm - (v^a_nm Delta^b_nm + v^b_nm Delta^a_nm) / w_nm
                                 + sum_{p != n, m} ( v^a_np v^b_pm / w_np - v^b_np v^a_pm / w_pm ) ].
  It is gauge invariant (no derivative of eigenvectors); covariant_r_fd checks it by finite differences in a
  parallel-transport gauge.
* Shift conductivity (Sipe and Shkrebtii 2000; Cook et al. 2017, Eq. (2)):
      sigma^{abc}(w) = (pi q^3 / 2) int[dk] sum_{nm} f_nm Im[ r^b_mn r^c_{nm;a} + r^c_mn r^b_{nm;a} ] delta(w_nm - w),
  int[dk] = int d^dk / (2 pi)^d.  For two bands with H = d0 + d.sigma in one dimension it reduces to the geometric
  form sigma^{xxx} = (pi q^3 / 4) int dk/2pi  d^.(d^' x d^'') delta(2|d| - w)  (checked in tutorial 43).
* Injection coefficient (Fermi's golden rule with the field above; Sipe and Shkrebtii 2000, Eq. for eta):
      eta^{abc}(w) = 2 pi q^3 int[dk] sum_{nm} f_nm Delta^a_mn r^b_mn r^c_nm delta(w_mn - w).
  Circular photogalvanic tensor beta_ij = (1/2) eps_jbc eta^{ibc}, dJ_i/dt = beta_ij [E x E^*]_j.  For a single
  Weyl node in the Pauli-allowed window, tr beta = i q^3 C / (4 pi) = i pi q^3 C / h^2 (de Juan, Grushin, Morimoto
  and Moore, Nat. Commun. 8, 15995 (2017), Eq. (1)), with C the Chern number of the lower band on a surface around the
  node (outward normal).
* Delta functions: a normalized Gaussian of width `broadening`.  A smooth window is exact for frequency-averaged
  quantities: int dw g(w - w0) tr beta(w) = i q^3 C / (4 pi) whenever the window lies inside the quantization range.
* Degenerate pairs (|w_nm| < tol) are dropped: the formulas need non-degenerate bands (non-Abelian otherwise).

Sum rule: int_0^inf dw sigma^{abc}(w) = (pi q^3 / 2) int[dk] sum_{w_nm > 0} f_nm Im[...] (shift_current_integrated),
the delta function integrates to one.
"""
import itertools

import numpy as np


# ------------------------------------------------------------------ Bloch Hamiltonians in d = 1, 2, 3
class BlochTable:
    """H(k) = sum_R H(R) e^{i k.(R + r_j - r_i)} (position gauge), R = sum_i n_i a_i.

    hoppings  : {(n1, ..., nd): (n, n) complex matrix}, H(-R) = H(R)^dag (every R given, as Wannier90 writes them)
    lattice   : (d, d) array, rows a_i (Cartesian)
    positions : (n, d) orbital positions (Cartesian)
    charge    : carrier charge q (q = -1 for electrons with e = 1; the default 1 follows the package's tutorials)
    """

    def __init__(self, hoppings, lattice, positions, charge=1.0, name="bloch table"):
        self.lattice = np.atleast_2d(np.asarray(lattice, float))
        self.dim = self.lattice.shape[0]
        self.positions = np.asarray(positions, float).reshape(-1, self.dim)
        self.Rs = sorted(tuple(int(x) for x in R) for R in hoppings)
        self.mats = np.array([np.asarray(hoppings[R], complex) for R in self.Rs])
        self.n = self.mats.shape[-1]
        if self.positions.shape[0] != self.n:
            raise ValueError(f"{self.positions.shape[0]} positions for {self.n} orbitals")
        Rc = np.array(self.Rs, float) @ self.lattice                       # (nR, d)
        self.dvec = Rc[:, None, None, :] + self.positions[None, None, :, :] - self.positions[None, :, None, :]
        self.recip = 2 * np.pi * np.linalg.inv(self.lattice).T             # rows b_i
        self.charge, self.name = float(charge), name
        H0 = self.H(np.zeros(self.dim))
        if np.max(np.abs(H0 - H0.conj().T)) > 1e-9 * max(1.0, np.max(np.abs(H0))):
            raise ValueError("the hopping table is not Hermitian (H(-R) != H(R)^dag)")

    @classmethod
    def from_model(cls, model, charge=None):
        """The package's number-conserving fermion QuadraticModel (2D lattice, positions of every component)."""
        if model.bdg:
            raise ValueError("photogalvanic: needs a number-conserving model (no pairing)")
        if not np.allclose(np.asarray(model.species.metric), np.eye(model.dim)):
            raise ValueError("photogalvanic: fermions (metric 1)")
        if charge is None:
            q = model.species.charges.get("charge")
            qd = np.ones(model.dim) if q is None else np.real(np.diag(np.asarray(q)))
            if not np.allclose(qd, qd[0]):
                raise ValueError("photogalvanic: orbitals with different charges; give charge=")
            charge = float(qd[0]) if qd[0] != 0 else 1.0
        lat = model.lattice
        return cls(model.hoppings, np.array([lat.a1, lat.a2]), np.asarray(model.positions, float),
                   charge=charge, name=model.name)

    def _phases(self, k):
        return np.exp(1j * np.einsum("...i,rabi->...rab", k, self.dvec))

    def H(self, k):
        k = np.asarray(k, float)
        return np.einsum("...rab,rab->...ab", self._phases(k), self.mats)

    def derivatives(self, k):
        """H, dH[a], d2H[a][b] at k (..., d): exact, from the table."""
        k = np.asarray(k, float)
        P = self._phases(k) * self.mats                                    # (..., nR, n, n)
        H = P.sum(-3)
        dH = [np.sum(P * (1j * self.dvec[..., a]), -3) for a in range(self.dim)]
        d2H = [[np.sum(P * (-self.dvec[..., a] * self.dvec[..., b]), -3) for b in range(self.dim)]
               for a in range(self.dim)]
        return H, dH, d2H

    def grid(self, N, shift=0.0, box=None):
        """k points and the weight d^dk/(2pi)^d of each.  N: int or one per direction.  box = (centre, half_widths):
        a Cartesian box instead of the Brillouin zone (for integrands that vanish outside it, e.g. near a node)."""
        d = self.dim
        Ns = [int(N)] * d if np.ndim(N) == 0 else [int(x) for x in N]
        us = [(np.arange(n) + shift) / n for n in Ns]
        U = np.stack(np.meshgrid(*us, indexing="ij"), -1).reshape(-1, d)
        if box is None:
            k = U @ self.recip
            vol = abs(np.linalg.det(self.recip))
        else:
            c, hw = np.asarray(box[0], float), np.broadcast_to(np.asarray(box[1], float), (d,))
            k = c + (2 * U - 1) * hw
            vol = np.prod(2 * hw)
        return k, vol / len(k) / (2 * np.pi) ** d


# ------------------------------------------------------------------ matrix elements
def band_quantities(table, k, tol=1e-8):
    """Energies e (..., n), eigenvectors U, v[a] and w[a][b] in the band basis, w_nm, Delta^a_nm and r^a_nm."""
    H, dH, d2H = table.derivatives(k)
    e, U = np.linalg.eigh(H)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    v = np.array([Ud @ X @ U for X in dH])                                 # (d, ..., n, n)
    w = np.array([[Ud @ X @ U for X in row] for row in d2H])              # (d, d, ..., n, n)
    wnm = e[..., :, None] - e[..., None, :]
    off = np.abs(wnm) > tol
    inv = np.where(off, 1.0 / np.where(off, wnm, 1.0), 0.0)
    r = -1j * v * inv                                                      # r^a_nm = v^a_nm / (i w_nm)
    vd = np.real(np.diagonal(v, axis1=-2, axis2=-1))                       # (d, ..., n)
    Delta = vd[..., :, None] - vd[..., None, :]                            # Delta^a_nm = v_nn - v_mm
    return dict(e=e, U=U, v=v, w=w, wnm=wnm, inv=inv, off=off, r=r, Delta=Delta)


def covariant_r(bq):
    """r^b_{nm;a} (array [a][b], ..., n, n) from the sum rule.  Derivation: with A^a_np = i<n|d_a p> and
    d_a v^b_nm = w^{ab}_nm + i sum_p (A^a_np v^b_pm - v^b_np A^a_pm), the covariant derivative of r^b = -i v^b / w_nm
    collects the p = n, m terms into the Delta terms and leaves the sum over p != n, m."""
    v, w, inv, Delta = bq["v"], bq["w"], bq["inv"], bq["Delta"]
    d = v.shape[0]
    out = np.empty((d, d) + v.shape[1:], complex)
    for a in range(d):
        for b in range(d):
            # sum over p != n, m of v^a_np v^b_pm / w_np - v^b_np v^a_pm / w_pm: inv = 0 removes p = n from the first
            # and p = m from the second term; the p = m (first) and p = n (second) terms, (v^a inv)_nm (v^b_mm - v^b_nn),
            # are subtracted
            S = np.einsum("...np,...pm->...nm", v[a] * inv, v[b]) - np.einsum("...np,...pm->...nm", v[b], v[a] * inv) \
                + v[a] * inv * Delta[b]
            br = w[a, b] - (v[a] * Delta[b] + v[b] * Delta[a]) * inv + S
            out[a, b] = -1j * inv * br
    return out


def covariant_r_fd(table, k, a, h=1e-5):
    """r^b_{nm;a} for every b at a single k by central finite differences of r^b_nm in a parallel-transport gauge
    (<u_n(k)|u_n(k +- h e_a)> real and positive), independent of the sum rule.  Non-degenerate bands only."""
    k = np.asarray(k, float)
    e_a = np.zeros(table.dim); e_a[a] = h
    b0 = band_quantities(table, k)
    rs = []
    for s in (+1, -1):
        H, dH, _ = table.derivatives(k + s * e_a)
        e, U = np.linalg.eigh(H)
        ov = np.einsum("in,in->n", np.conj(b0["U"]), U)
        U = U * (np.abs(ov) / ov)[None, :]                                 # align phases with k
        Ud = U.conj().T
        wnm = e[:, None] - e[None, :]
        inv = np.where(np.abs(wnm) > 1e-8, 1.0 / np.where(np.abs(wnm) > 1e-8, wnm, 1.0), 0.0)
        rs.append(np.array([-1j * (Ud @ X @ U) * inv for X in dH]))
    return (rs[0] - rs[1]) / (2 * h)


def _occupations(e, mu, T):
    if T == 0:
        return np.where(e < mu, 1.0, np.where(e > mu, 0.0, 0.5))
    return 0.5 * (1.0 - np.tanh(0.5 * (e - mu) / T))


def _delta(x, broadening, kind):
    if kind == "gaussian":
        return np.exp(-0.5 * (x / broadening) ** 2) / (np.sqrt(2 * np.pi) * broadening)
    if kind == "lorentzian":
        return broadening / np.pi / (x ** 2 + broadening ** 2)
    raise ValueError("broadening kind: 'gaussian' or 'lorentzian'")


def _components(spec, d, n_idx):
    if spec is None:
        return [c for c in itertools.product(range(d), repeat=n_idx)]
    ax = {"x": 0, "y": 1, "z": 2}
    return [tuple(ax[c] if isinstance(c, str) else int(c) for c in s) for s in spec]


def _key(c):
    return "".join("xyz"[i] for i in c)


def _chunks(k, wk, chunk):
    for s in range(0, len(k), chunk):
        yield k[s:s + chunk], (wk if np.ndim(wk) == 0 else wk[s:s + chunk])


# ------------------------------------------------------------------ shift current
def shift_current(table, omegas, mu=0.0, T=0.0, N=120, shift=0.0, box=None, broadening=0.02, kind="gaussian",
                  components=None, chunk=1000, k=None, weights=None):
    """
    Shift conductivity sigma^{abc}(w) (module docstring), symmetric in (b, c); per unit length^d (d = dimension).
    omegas : frequencies (> 0);  mu, T : chemical potential and temperature of the bands (T = 0: step);
    N, shift, box : k grid (BlochTable.grid) unless explicit k (..., d) and weights are given;
    components : e.g. ["xxx", "yxx"]; default all.
    Returns dict(omega, sigma={key: array}, integrated={key: frequency integral from the sum rule}).
    """
    omegas = np.atleast_1d(np.asarray(omegas, float))
    if k is None:
        k, weights = table.grid(N, shift, box)
    comps = _components(components, table.dim, 3)
    q3 = table.charge ** 3
    sig = {c: np.zeros(len(omegas)) for c in comps}
    tot = {c: 0.0 for c in comps}
    for kk, wk in _chunks(np.asarray(k, float).reshape(-1, table.dim), weights, chunk):
        bq = band_quantities(table, kk)
        rd = covariant_r(bq)
        f = _occupations(bq["e"], mu, T)
        fnm = f[..., :, None] - f[..., None, :]
        pos = bq["wnm"] > 0
        wkk = np.broadcast_to(np.asarray(wk, float), (len(kk),))
        Dl = _delta(bq["wnm"][None] - omegas[:, None, None, None], broadening, kind)   # (n_w, k, n, n)
        for c in comps:
            a, b, cc = c
            r_mn_b = np.swapaxes(bq["r"][b], -1, -2)
            r_mn_c = np.swapaxes(bq["r"][cc], -1, -2)
            I = 0.5 * np.pi * q3 * fnm * np.imag(r_mn_b * rd[a, cc] + r_mn_c * rd[a, b])
            I = np.where(pos & bq["off"], I, 0.0) * wkk[:, None, None]    # w > 0 selects w_nm > 0
            sig[c] += np.tensordot(Dl, I, axes=3)
            tot[c] += np.sum(I)
    return dict(omega=omegas, sigma={_key(c): v for c, v in sig.items()},
                integrated={_key(c): v for c, v in tot.items()})


# ------------------------------------------------------------------ injection current
def injection_current(table, omegas, mu=0.0, T=0.0, N=120, shift=0.0, box=None, broadening=0.02, kind="gaussian",
                      chunk=1000, k=None, weights=None):
    """
    Injection coefficient eta^{abc}(w) (complex, all components; module docstring) and the circular photogalvanic
    tensor beta_ij = (1/2) eps_jbc eta^{ibc} (d = 3) or beta_iz = (1/2)(eta^{ixy} - eta^{iyx}) (d = 2).
    Returns dict(omega, eta (n_w, d, d, d), beta, trace (d = 3: tr beta), integrated eta).
    """
    omegas = np.atleast_1d(np.asarray(omegas, float))
    if k is None:
        k, weights = table.grid(N, shift, box)
    d = table.dim
    q3 = table.charge ** 3
    eta = np.zeros((len(omegas), d, d, d), complex)
    tot = np.zeros((d, d, d), complex)
    for kk, wk in _chunks(np.asarray(k, float).reshape(-1, d), weights, chunk):
        bq = band_quantities(table, kk)
        f = _occupations(bq["e"], mu, T)
        fnm = f[..., :, None] - f[..., None, :]
        wmn = -bq["wnm"]                                                  # w_mn = e_m - e_n for element (n, m)
        sel = (wmn > 0) & bq["off"]
        wkk = np.broadcast_to(np.asarray(wk, float), (len(kk),))
        r = bq["r"]
        Dmn = -bq["Delta"]                                                # Delta^a_mn
        base = 2 * np.pi * q3 * np.where(sel, fnm, 0.0) * wkk[:, None, None]
        Dl = _delta(wmn[None] - omegas[:, None, None, None], broadening, kind)          # (n_w, k, n, n)
        for a in range(d):
            for b in range(d):
                for c in range(d):
                    X = base * Dmn[a] * np.swapaxes(r[b], -1, -2) * r[c]   # r^b_mn r^c_nm
                    tot[a, b, c] += np.sum(X)
                    eta[:, a, b, c] += np.tensordot(Dl, X, axes=3)
    out = dict(omega=omegas, eta=eta, integrated=tot)
    if d == 3:
        eps = np.zeros((3, 3, 3))
        for i, j, l in itertools.permutations(range(3)):
            eps[i, j, l] = np.linalg.det(np.eye(3)[[i, j, l]])
        out["beta"] = 0.5 * np.einsum("jbc,wibc->wij", eps, eta)
        out["trace"] = np.einsum("wii->w", out["beta"])
    elif d == 2:
        out["beta"] = 0.5 * (eta[:, :, 0, 1] - eta[:, :, 1, 0])          # beta_iz
    return out


def cpge_quantum(charge=1.0, chern=1):
    """The quantized trace of de Juan et al. (2017), Eq. (1): tr beta = i pi q^3 C / h^2 = i q^3 C / (4 pi)."""
    return 1j * charge ** 3 * chern / (4 * np.pi)
