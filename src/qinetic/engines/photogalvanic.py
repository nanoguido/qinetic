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
* Degenerate bands (non-Abelian formulation).  Bands closer than tol form a multiplet N (e.g. the Kramers pairs of a
  PT-symmetric crystal, (PT)^2 = -1).  Within a multiplet the eigenvectors are defined only up to a U(|N|) rotation,
  and the U(1) recipe (one Berry connection A_nn per band, shift vector R = d_a phi_nm + A_nn - A_mm) depends on that
  choice.  The gauge-covariant object is the non-Abelian derivative (Wilson line / parallel transport of the whole
  multiplet; Ahn, Guo and Nagaosa, PRX 10, 041041 (2020), Sec. II and App. A; Watanabe and Yanase, PRX 11, 011001
  (2021), Sec. III):
      (D_a r^b)_nm = d_a r^b_nm - i sum_{n' in N} A^a_nn' r^b_n'm + i sum_{m' in M} r^b_nm' A^a_m'm .
  The sum rule above stays valid with two changes, both implemented: the sum over p runs over p outside the
  multiplets of n and m (the intra-multiplet terms are the connection that D_a removes), and Delta^a_nm uses the
  multiplet velocity (P_N v^a P_N = d_a e_N P_N for an exact degeneracy).  Every response is a sum over n in N and
  m in M of traces such as Tr[r^b_MN (D_a r^c)_NM], invariant under U(|N|) x U(|M|).  covariant_r_fd(transport=
  'wilson') checks D_a r against finite differences with the multiplet transported by the polar part of the overlap
  matrix (the discrete Wilson line); transport='band' (per-band U(1) phases) is the Abelian recipe, which fails for
  degenerate bands.  Non-degenerate bands are multiplets of one band and give the Abelian formulas unchanged.
* Full shift tensor (shift_tensor) for any polarization (Sipe and Shkrebtii 2000, Eq. (57) with the conventions
  above; Watanabe and Yanase 2021, Eqs. (20)-(22)):
      chi^{abc}(w) = -i pi q^3 int[dk] sum_{w_nm > 0} f_nm [ K^{abc}_nm - (K^{acb}_nm)^* ] delta(w_nm - w),
      K^{abc}_nm = r^b_mn r^c_{nm;a},        J^a = chi^{abc} E^b E^{c*}  (chi^{acb} = chi^{abc*}).
  Its real symmetric part is the linear shift current (chi^{abc} + chi^{acb} = 4 sigma^{abc}); its imaginary
  antisymmetric part is the circular shift ("gyration") current, gamma_ij = (1/2) eps_jbc chi^{ibc} with
  J_i = gamma_ij [E x E^*]_j (d = 2: gamma_iz = (1/2)(chi^{ixy} - chi^{iyx})).  Selection rules: time reversal
  kills the gyration current and the linear injection current; PT (the magnets of Watanabe and Yanase) kills the
  linear shift current and the circular injection current, so that a PT-symmetric antiferromagnet has a circular
  shift current and a linear ("magnetic") injection current, eta^{abc} real and symmetric in (b, c).

Sum rule: int_0^inf dw sigma^{abc}(w) = (pi q^3 / 2) int[dk] sum_{w_nm > 0} f_nm Im[...] (shift_current_integrated),
the delta function integrates to one.
"""
import itertools

import numpy as np

from .. import parallel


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
def multiplets(e, tol=1e-8):
    """Boolean mask same[..., n, m]: bands n and m belong to the same degenerate multiplet (|e_n - e_m| <= tol;
    the diagonal is True).  e (..., n) ascending, as from eigh."""
    e = np.asarray(e, float)
    gap = np.diff(e, axis=-1) > tol                                       # a new multiplet starts after each gap
    lab = np.concatenate([np.zeros(e.shape[:-1] + (1,), int), np.cumsum(gap, axis=-1)], -1)
    return lab[..., :, None] == lab[..., None, :]


def random_multiplet_gauge(U, e, tol=1e-8, rng=None):
    """U with every degenerate multiplet rotated by an independent Haar-random U(|N|) (a random phase for single
    bands): a random gauge of the eigenvectors, for gauge-invariance tests.  U (..., n, n) columns = eigenvectors."""
    rng = np.random.default_rng(rng)
    U = np.array(U, complex, copy=True)
    same = multiplets(e, tol)
    flatU, flatS = U.reshape(-1, *U.shape[-2:]), same.reshape(-1, *same.shape[-2:])
    for Ui, Si in zip(flatU, flatS):
        done = np.zeros(Si.shape[0], bool)
        for n in range(Si.shape[0]):
            if done[n]:
                continue
            g = np.flatnonzero(Si[n]); done[g] = True
            Z = rng.normal(size=(len(g), len(g))) + 1j * rng.normal(size=(len(g), len(g)))
            Q, R = np.linalg.qr(Z)
            Q = Q * (np.diagonal(R) / np.abs(np.diagonal(R)))[None, :]      # Haar measure
            Ui[:, g] = Ui[:, g] @ Q
    return flatU.reshape(U.shape)


def band_quantities(table, k, tol=1e-8, basis=None, gauge=None):
    """Energies e (..., n), eigenvectors U, v[a] and w[a][b] in the band basis, w_nm, Delta^a_nm and r^a_nm.
    tol: degeneracy threshold (bands closer than tol form a multiplet; module docstring).  basis: eigenvectors to use
    instead of those of eigh (columns; e.g. a rotated gauge); gauge: a seed or Generator for random_multiplet_gauge."""
    H, dH, d2H = table.derivatives(k)
    e, U = np.linalg.eigh(H)
    if basis is not None:
        U = np.asarray(basis, complex)
    if gauge is not None:
        U = random_multiplet_gauge(U, e, tol, gauge)
    Ud = np.conj(np.swapaxes(U, -1, -2))
    v = np.array([Ud @ X @ U for X in dH])                                 # (d, ..., n, n)
    w = np.array([[Ud @ X @ U for X in row] for row in d2H])              # (d, d, ..., n, n)
    wnm = e[..., :, None] - e[..., None, :]
    same = multiplets(e, tol)
    off = ~same
    inv = np.where(off, 1.0 / np.where(off, wnm, 1.0), 0.0)
    r = -1j * v * inv                                                      # r^a_nm = v^a_nm / (i w_nm)
    vd = np.real(np.diagonal(v, axis1=-2, axis2=-1))                       # (d, ..., n)
    # multiplet velocity Tr(P_N v P_N) / |N| (= v_nn for single bands; P_N v P_N = d e_N P_N for a degeneracy)
    vbar = np.einsum("...nm,d...m->d...n", same.astype(float), vd) / np.sum(same, -1)
    Delta = vbar[..., :, None] - vbar[..., None, :]                        # Delta^a_nm = v_nn - v_mm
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


def _transport(U0, U, same0, mode):
    """Align the eigenvectors U (at k + dk) with U0 (at k): 'band' per-band U(1) phases (<u_n|u_n'> > 0), 'wilson' the
    polar part of the overlap of every multiplet (U0_N^dag U_N Hermitian positive: the discrete Wilson line)."""
    U = U.copy()
    if mode == "band":
        ov = np.einsum("in,in->n", np.conj(U0), U)
        return U * (np.abs(ov) / ov)[None, :]
    done = np.zeros(len(same0), bool)
    for n in range(len(same0)):
        if done[n]:
            continue
        g = np.flatnonzero(same0[n]); done[g] = True
        X, _, Yh = np.linalg.svd(U0[:, g].conj().T @ U[:, g])
        U[:, g] = U[:, g] @ (X @ Yh).conj().T
    return U


def covariant_r_fd(table, k, a, h=1e-5, transport="band", basis=None, tol=1e-8, twist=None):
    """r^b_{nm;a} for every b at a single k by central finite differences of r^b_nm, independent of the sum rule.
    transport : 'band'   per-band U(1) parallel transport (<u_n(k)|u_n(k +- h e_a)> real and positive): the Abelian
                         recipe, valid for non-degenerate bands only;
                'wilson' parallel transport of every degenerate multiplet (polar decomposition of the overlap): the
                         non-Abelian covariant derivative D_a r of the module docstring.
    basis : eigenvectors at k (columns) defining the gauge at k (default: eigh).
    twist : Hermitian generator X (n x n).  The eigenvectors at k + s h e_a are first Wilson-transported and then
            rotated by exp(i s h P_N X P_N) inside every multiplet: a smooth k-dependent gauge change.  It leaves the
            'wilson' result unchanged and changes the 'band' result of degenerate multiplets (Abelian formula fails)."""
    k = np.asarray(k, float)
    e_a = np.zeros(table.dim); e_a[a] = h
    b0 = band_quantities(table, k, tol, basis=basis)
    same0 = multiplets(b0["e"], tol)
    rs = []
    for s in (+1, -1):
        H, dH, _ = table.derivatives(k + s * e_a)
        e, U = np.linalg.eigh(H)
        if twist is not None:
            U = _transport(b0["U"], U, same0, "wilson")
            Xp = np.where(same0, np.asarray(twist, complex), 0.0)          # P_N X P_N, block by block
            lam, V = np.linalg.eigh(Xp)
            U = U @ (V @ np.diag(np.exp(1j * s * h * lam)) @ V.conj().T)
        U = _transport(b0["U"], U, same0, transport)
        Ud = U.conj().T
        wnm = e[:, None] - e[None, :]
        off = ~multiplets(e, tol)
        inv = np.where(off, 1.0 / np.where(off, wnm, 1.0), 0.0)
        rs.append(np.array([-1j * (Ud @ X @ U) * inv for X in dH]))
    return (rs[0] - rs[1]) / (2 * h)


def multiplet_trace(bq, X, Y):
    """T_NM = sum_{n in N, m in M} X_mn Y_nm for every pair of multiplets, returned as the (n, n) array whose element
    (n, m) is T of the multiplets of n and m (gauge invariant when X and Y transform covariantly)."""
    same = multiplets(bq["e"]).astype(float)
    P = np.swapaxes(X, -1, -2) * Y                                       # X_mn Y_nm at (n, m)
    return same @ P @ same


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


def _chunk_sum(func, k, wk, chunk, workers):
    """sum over the k chunks of func(kk, wk) (tuples of arrays), the chunks on parallel.pmap (workers; None: from
    the environment), added in chunk order as the serial loop does."""
    parts = parallel.pmap(lambda c: func(*c), list(_chunks(k, wk, chunk)), workers=workers)
    acc = None
    for part in parts:
        acc = list(part) if acc is None else [a + b for a, b in zip(acc, part)]
    return acc


# ------------------------------------------------------------------ shift current
def shift_current(table, omegas, mu=0.0, T=0.0, N=120, shift=0.0, box=None, broadening=0.02, kind="gaussian",
                  components=None, chunk=1000, k=None, weights=None, workers=None):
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

    def part(kk, wk):
        bq = band_quantities(table, kk)
        rd = covariant_r(bq)
        f = _occupations(bq["e"], mu, T)
        fnm = f[..., :, None] - f[..., None, :]
        pos = bq["wnm"] > 0
        wkk = np.broadcast_to(np.asarray(wk, float), (len(kk),))
        Dl = _delta(bq["wnm"][None] - omegas[:, None, None, None], broadening, kind)   # (n_w, k, n, n)
        sg, tt = np.zeros((len(comps), len(omegas))), np.zeros(len(comps))
        for i, c in enumerate(comps):
            a, b, cc = c
            r_mn_b = np.swapaxes(bq["r"][b], -1, -2)
            r_mn_c = np.swapaxes(bq["r"][cc], -1, -2)
            I = 0.5 * np.pi * q3 * fnm * np.imag(r_mn_b * rd[a, cc] + r_mn_c * rd[a, b])
            I = np.where(pos & bq["off"], I, 0.0) * wkk[:, None, None]    # w > 0 selects w_nm > 0
            sg[i] = np.tensordot(Dl, I, axes=3)
            tt[i] = np.sum(I)
        return sg, tt

    sg, tt = _chunk_sum(part, np.asarray(k, float).reshape(-1, table.dim), weights, chunk, workers)
    sig = {c: sg[i] for i, c in enumerate(comps)}
    tot = {c: float(tt[i]) for i, c in enumerate(comps)}
    return dict(omega=omegas, sigma={_key(c): v for c, v in sig.items()},
                integrated={_key(c): v for c, v in tot.items()})


def _eps3():
    eps = np.zeros((3, 3, 3))
    for i, j, l in itertools.permutations(range(3)):
        eps[i, j, l] = np.linalg.det(np.eye(3)[[i, j, l]])
    return eps


def shift_tensor(table, omegas, mu=0.0, T=0.0, N=120, shift=0.0, box=None, broadening=0.02, kind="gaussian",
                 chunk=1000, k=None, weights=None, tol=1e-8, workers=None):
    """
    Full shift-current tensor chi^{abc}(w) (complex, J^a = chi^{abc} E^b E^{c*}; module docstring) for linear and
    circular light, with the non-Abelian covariant derivative for degenerate bands (tol: degeneracy threshold).
    Returns dict(omega, chi (n_w, d, d, d), sigma = (chi + chi^T_bc) / 4 (the linear shift conductivity of
    shift_current), gyration: gamma_ij = (1/2) eps_jbc chi^{ibc} (d = 3) or gamma_iz (d = 2), J_i = gamma_ij [E x E^*]_j;
    integrated chi (frequency integral, delta-free)).
    """
    omegas = np.atleast_1d(np.asarray(omegas, float))
    if k is None:
        k, weights = table.grid(N, shift, box)
    d = table.dim
    q3 = table.charge ** 3

    def part(kk, wk):
        chi = np.zeros((len(omegas), d, d, d), complex)
        tot = np.zeros((d, d, d), complex)
        bq = band_quantities(table, kk, tol)
        rd = covariant_r(bq)
        f = _occupations(bq["e"], mu, T)
        fnm = f[..., :, None] - f[..., None, :]
        sel = (bq["wnm"] > 0) & bq["off"]
        wkk = np.broadcast_to(np.asarray(wk, float), (len(kk),))
        base = -1j * np.pi * q3 * np.where(sel, fnm, 0.0) * wkk[:, None, None]
        Dl = _delta(bq["wnm"][None] - omegas[:, None, None, None], broadening, kind)   # (n_w, k, n, n)
        rT = np.swapaxes(bq["r"], -1, -2)                                 # r^b_mn at (n, m)
        for a in range(d):
            for b in range(d):
                for c in range(d):
                    X = base * (rT[b] * rd[a, c] - np.conj(rT[c] * rd[a, b]))
                    tot[a, b, c] += np.sum(X)
                    chi[:, a, b, c] += np.tensordot(Dl, X, axes=3)
        return chi, tot

    chi, tot = _chunk_sum(part, np.asarray(k, float).reshape(-1, d), weights, chunk, workers)
    out = dict(omega=omegas, chi=chi, integrated=tot,
               sigma=np.real(chi + np.swapaxes(chi, -1, -2)) / 4)
    if d == 3:
        out["gyration"] = 0.5 * np.einsum("jbc,wibc->wij", _eps3(), chi)
    elif d == 2:
        out["gyration"] = 0.5 * (chi[:, :, 0, 1] - chi[:, :, 1, 0])
    return out


# ------------------------------------------------------------------ a PT-symmetric antiferromagnet
def honeycomb_neel_table(t=(1.0, 1.2, 0.85), lam=0.08, J=0.6, neel=(0.0, 0.0, 1.0), stagger=0.0, sector=None,
                         charge=1.0):
    """
    Electrons on a honeycomb lattice with a Neel exchange field (a CuMnAs-like PT-symmetric antiferromagnet in two
    dimensions; cf. Watanabe and Yanase, PRX 11, 011001 (2021), Sec. V, and Ahn, Guo and Nagaosa, PRX 10, 041041
    (2020)), orbitals (A up, A down, B up, B down), nearest-neighbour distance 1 (a1 = (sqrt3, 0), a2 = (sqrt3/2, 3/2),
    A at the origin, B at (0, 1)):
        H = sum_<ij> t_ij c_i^dag c_j + i lam sum_<<ij>> nu_ij c_i^dag s_z c_j + J sum_i xi_i c_i^dag (n.s) c_i
            + stagger sum_i xi_i c_i^dag c_i,
    t = (t1, t2, t3) the three bond directions (unequal: breaks C3 and the mirrors), lam the Kane-Mele spin-orbit
    coupling (nu = +1 for A along a1, a2 - a1, -a2 and -1 for B), xi = +1 on A and -1 on B.
    Symmetries: the Neel term breaks P (A <-> B) and T but keeps PT; with stagger = 0, (PT)^2 = -1 gives a Kramers
    pair at every k.  stagger != 0 breaks PT and lifts the degeneracy.  neel = (0, 0, 1) conserves s_z; sector = +1
    or -1 then returns the 2-band table of that spin (A, B), whose sum reproduces the 4-band model.
    """
    t1, t2, t3 = t
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1.0, -1.0]) + 0j
    nvec = np.asarray(neel, float)
    ns = nvec[0] * sx + nvec[1] * sy + nvec[2] * sz
    if sector is not None:
        if not np.allclose(nvec[:2], 0):
            raise ValueError("sector: needs neel along z (s_z conserved)")
        sgn = float(sector)
        ns, sz, I2 = np.array([[sgn * nvec[2]]], complex), np.array([[sgn]], complex), np.eye(1)
    else:
        I2 = np.eye(2)
    m = I2.shape[0]
    Z = np.zeros((m, m), complex)
    blk = lambda AA, AB, BA, BB: np.block([[AA, AB], [BA, BB]])
    H = {}

    def add(R, M):
        H[R] = H.get(R, 0) + M
        Rm = (-R[0], -R[1])
        if Rm != R:
            H[Rm] = H.get(Rm, 0) + M.conj().T
        else:
            H[R] = H[R] + M.conj().T

    onsite = blk((J * ns + stagger * I2) / 2, Z, Z, (-J * ns - stagger * I2) / 2)     # halved: add() doubles R = 0
    add((0, 0), onsite)
    for R, tt in (((0, 0), t1), ((1, -1), t2), ((0, -1), t3)):                         # A(0) -> B(R)
        add(R, blk(Z, tt * I2, Z, Z))
    for R in ((1, 0), (-1, 1), (0, -1)):                                               # Kane-Mele, nu_A = +1
        add(R, blk(1j * lam * sz, Z, Z, -1j * lam * sz))
    lat = np.array([[np.sqrt(3), 0.0], [np.sqrt(3) / 2, 1.5]])
    pos = np.repeat(np.array([[0.0, 0.0], [0.0, 1.0]]), m, axis=0)
    return BlochTable(H, lat, pos, charge=charge, name="honeycomb Neel antiferromagnet")


# ------------------------------------------------------------------ injection current
def injection_current(table, omegas, mu=0.0, T=0.0, N=120, shift=0.0, box=None, broadening=0.02, kind="gaussian",
                      chunk=1000, k=None, weights=None, workers=None):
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

    def part(kk, wk):
        eta = np.zeros((len(omegas), d, d, d), complex)
        tot = np.zeros((d, d, d), complex)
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
        return eta, tot

    eta, tot = _chunk_sum(part, np.asarray(k, float).reshape(-1, d), weights, chunk, workers)
    out = dict(omega=omegas, eta=eta, integrated=tot)
    if d == 3:
        out["beta"] = 0.5 * np.einsum("jbc,wibc->wij", _eps3(), eta)
        out["trace"] = np.einsum("wii->w", out["beta"])
    elif d == 2:
        out["beta"] = 0.5 * (eta[:, :, 0, 1] - eta[:, :, 1, 0])          # beta_iz
    return out


def cpge_quantum(charge=1.0, chern=1):
    """The quantized trace of de Juan et al. (2017), Eq. (1): tr beta = i pi q^3 C / h^2 = i q^3 C / (4 pi)."""
    return 1j * charge ** 3 * chern / (4 * np.pi)
