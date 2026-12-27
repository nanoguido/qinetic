"""
Physical response coefficients in the conventions of G. Saez, A. Qaiumzadeh and R. E. Troncoso, "Zero-field
nonlinear magnon thermal Hall effect in PT-symmetric antiferromagnets" (2026):

  * per unit cell (densities multiplied by the cell area), hbar = k_B = 1;
  * heat current   j^E = -kappa grad T                       (linear),
                   j^E_c = -sum_n tau^n kappa^(n)_cab d_aT d_bT (second order);
  * spin current: the same with alpha; spin counted in units of -hbar z (the spin each magnon removes from the
    order; a magnon on a spin-up site counts +1);
  * "transport" coefficients: the curl of the magnetization is removed (linear: local + d_T M; second order:
    the current of the local equilibrium, the Moyal term, is included).

Drives: 'gradient' (real temperature gradient, statistical drive; reproduces the Boltzmann equation) or
'force' (Luttinger gravitational potential, mechanical drive).

Mode-resolved relaxation times: linear(..., tau=...) and second_order(..., tau=...) accept tau_n(k) (a number, an
array of the shape of g.L, a callable tau(k, E) or a lifetimes.Lifetimes built on the same grid; lifetimes.tau_grid)
and return, in addition to the coefficients of tau^n, the contributions with tau included.  The relaxation term
becomes Gamma o (rho - rho_loc) in the eigenbasis of K, Gamma_nm = (1/tau_n + 1/tau_m)/2 (a coherence relaxes at the
mean rate of its two bands), so that the band-diagonal part of rho is tau_n times its source and the expansion in
powers of tau keeps its form: R = W o Pd + G - (1/W) o G^2 + ..., W_nm = 1/Gamma_nm.  For a constant tau the
contributions are tau^n times the coefficients (returned as exactly that product).
"""
import itertools
import numpy as np
from scipy.special import spence

from . import kinetic as E
from . import statistics as STAT

XY = "xy"


def _sign(observable):
    """Output sign of an observable: spin is counted in units of -hbar z (see above); heat and any other charge as
    they are."""
    return -1.0 if observable == "spin" else 1.0


# ------------------------------------------------------------------ band geometry and magnetization
def _band_charges(g, observable):
    """Charge carried by every band, q_n = sign (T^-1 O T)_nn with O = g.charge(observable) (spin: sign = -1, so
    q = 1 for every band in the reduced collinear basis).  Raises if the charge is not conserved (O does not commute
    with K, e.g. S^z in a non-collinear order)."""
    Qt = g.to_qp(np.broadcast_to(g.charge(observable), g.K.shape).astype(complex))
    if np.max(np.abs(Qt - np.where(g.offmask, 0.0, Qt))) > 1e-8 * max(1.0, np.max(np.abs(Qt))):
        raise ValueError(f"{observable} magnetization: the charge is not conserved (e.g. S^z in a non-collinear "
                         "order); not defined")
    return _sign(observable) * np.real(np.diagonal(Qt, axis1=-2, axis2=-1))


def geometry(g):
    """Signed energies L, interband Berry curvature Omega^xy_{mu nu} and Q^xx (eigenbasis of K)."""
    Vt = [g.to_qp(g.V[a]) for a in (0, 1)]
    r = [np.where(g.offmask, Vt[a] / np.where(g.offmask, 1j * g.Lqp, 1.0), 0) for a in (0, 1)]
    Q = r[0] * np.swapaxes(r[1], -1, -2)
    return g.L, -2 * np.imag(Q), r[0] * np.swapaxes(r[0], -1, -2)


def magnetization(g, T, observable="heat", dT=False):
    """Equilibrium energy (heat) or spin-current magnetization per cell, closed band formula.
    Spin: every band carries the spin charge q_n = -(T^-1 Q T)_nn (q = 1 for all bands in the reduced basis, where
    Q = -1); the formula needs a conserved spin (Q commuting with K), i.e. a collinear order.
    dT=True returns the temperature derivative dM/dT, analytic (x = E/T):
        d rho/dT = rho (1 + rho) x / T,
        I0 = T ln(1 + rho) = int_E^inf rho      ->  dI0/dT = ln(1 + rho) + x rho,
        I1 = T^2 [x ln(1 + rho) + Li2(e^-x)] = int_E^inf eps rho  ->  dI1/dT = 2 I1 / T + T x^2 rho.
    Below the gap the local Hall coefficient and dM/dT cancel to many digits, so dM/dT must be exact: a finite
    difference in T is not accurate enough there."""
    L, Om, _ = geometry(g)
    Lm, Ln = L[..., :, None], L[..., None, :]
    q = 1.0
    if observable != "heat":
        q = _band_charges(g, observable)[..., None, :]                         # charge of band n
    w = 0.25 * (Ln ** 2 - Lm ** 2) if observable == "heat" else 0.5 * q * (Ln - Lm)
    m = np.sum(w * Om, -1); Omu = np.sum(Om, -1)
    s, rho, I0, I1 = STAT.band_integrals(g.stats, L, T, order=1 if dT else 0)
    integ = s * I1 if observable == "heat" else q[..., 0, :] * I0 if np.ndim(q) else q * I0
    return float(np.sum(s * rho * m - Omu * integ)) * g.meas * g.cell_area * g.nambu


def drude_magnetization_dT(g, T, observable="heat", tau=None):
    """
    dG_a/dT for a = x, y: G_a is the equilibrium magnetization formula (magnetization()) evaluated on the
    tau-linear Drude distribution of a gradient along a, per unit (-tau d_aT):  rho -> v_a d_T rho, so that
      int_E^inf rho      -> v_a dI0/dT = v_a [ln(1 + rho) + x rho]            (spin; = c1(rho))
      int_E^inf eps rho  -> v_a dI1/dT = v_a [2 I1/T + T x^2 rho]              (heat),
    and one more derivative in T (x = E/T):
      d^2 rho/dT^2 = rho (1 + rho) (x/T^2) [(1 + 2 rho) x - 2],
      d^2 I0/dT^2  = rho (1 + rho) x^2 / T,
      d^2 I1/dT^2  = 2 I1/T^2 + x^2 rho + x^3 rho (1 + rho).
    The curl of this non-equilibrium magnetization is the tau^1 counterpart of the dM/dT term of the linear Hall
    coefficient (Kondo and Akagi, PRR 4, 013186 (2022), Eq. 10, for spin).  Per cell.
    tau (an array of the shape of g.L): the Drude distribution of a mode-resolved tau_n(k), rho -> tau_n v_a d_T rho;
    the result is then the full tau-linear quantity (not per tau).
    """
    L, Om, _ = geometry(g)
    Lm, Ln = L[..., :, None], L[..., None, :]
    q = 1.0
    if observable != "heat":
        q = _band_charges(g, observable)
    w = 0.25 * (Ln ** 2 - Lm ** 2) if observable == "heat" else 0.5 * (q[..., None, :] if np.ndim(q) else q) * (Ln - Lm)
    m = np.sum(w * Om, -1); Omu = np.sum(Om, -1)
    s, d2rho, d2I0, d2I1 = STAT.band_integrals(g.stats, L, T, order=2)
    integ = s * d2I1 if observable == "heat" else q * d2I0
    out = np.zeros(2)
    for a in (0, 1):
        v = np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1))
        if tau is not None:
            v = v * tau
        out[a] = float(np.sum(s * v * d2rho * m - Omu * v * integ)) * g.meas * g.cell_area * g.nambu
    return out


def tau1_magnetization_tensor(g, T, observable="heat", tau=None):
    """Correction to kappa^(1)_{c;ab} from the curl of the Drude magnetization: -(eps_cb G'_a + eps_ca G'_b)/2
    (tau: the mode-resolved tau_n(k), see drude_magnetization_dT)."""
    dG = drude_magnetization_dT(g, T, observable, tau)
    eps = np.array([[0.0, 1.0], [-1.0, 0.0]])
    out = np.zeros((2, 2, 2))
    for c, a, b in itertools.product((0, 1), repeat=3):
        out[c, a, b] = -0.5 * (eps[c, b] * dG[a] + eps[c, a] * dG[b])
    return out


# ------------------------------------------------------------------ linear response
# ------------------------------------------------------------------ mode-resolved tau_n(k)
def _tau_weights(tau):
    """W_nm = 2 tau_n tau_m / (tau_n + tau_m) = 1/Gamma_nm on the eigenbasis (W_nn = tau_n), tau (..., d)."""
    tn, tm = tau[..., :, None], tau[..., None, :]
    s = tn + tm
    return np.where(s > 0, 2 * tn * tm / np.where(s > 0, s, 1.0), 0.0)


def _pd_tau(g, X, W):
    """Band-diagonal (degenerate-block) part of X weighted by W: the tau-proportional (Drude) solution."""
    Xt = g.to_qp(X)
    return g.from_qp(np.where(g.offmask, 0.0, Xt * W))


def _c_tau(g, X, W):
    """Order-1/tau interband part -Gamma o G^2(X), Gamma = 1/W (the constant-tau -G(X, 2)/tau)."""
    Xt = g.to_qp(X)
    den = np.where(g.offmask, 1j * g.Lqp, 1.0) ** 2
    return g.from_qp(np.where(g.offmask, -Xt / (den * np.where(g.offmask, W, 1.0)), 0.0))


def _linear_source(g, T, c, observable, drive):
    """(source S of the first-order density matrix for a unit drive along c, factor f) such that the Drude current
    along a is f * current(Pd(S), a): gradient -T (per E_T, as linear_realgrad), mechanical drives 1."""
    e = np.eye(2)[c]
    if drive == "gradient":
        return g._drift(g._dT_N0(T)[0], e), -T
    form = "luttinger" if drive == "force" else drive
    return g.DT(g.N0(T), e, form), 1.0


def _realgrad_series_tau(g, T, gradT, W):
    """realgrad_series (kinetic.QKTGrid) with the mode-resolved relaxation W = 1/Gamma (module text): the second-order
    density matrix split by the power of tau it carries (tau2, tau1, tau0), tau included."""
    gv = np.asarray(gradT, float)
    _, d2 = g._dT_N0(T)
    S1p = g._drift(d2, gv)                                         # d_T of the first-order source
    A1p, B1p, C1p = _pd_tau(g, S1p, W), g.G(S1p), _c_tau(g, S1p, W)
    DA, DB, DC = g._drift(A1p, gv), g._drift(B1p, gv), g._drift(C1p, gv)
    M = g._moyal2(d2, gv)
    return dict(tau2=_pd_tau(g, DA, W),
                tau1=_pd_tau(g, DB, W) + g.G(DA) + _pd_tau(g, M, W),
                tau0=_pd_tau(g, DC, W) + g.G(DB) + _c_tau(g, DA, W) + g.G(M))


def linear(g, T, observable="heat", drive="gradient", tau=None):
    """
    Linear coefficients per cell (drive 'gradient' or 'force': response to grad T; 'zeeman': response to a field
    gradient, j_c = -sigma_cb d_b B, with sigma^heat_xy = T alpha^spin_xy by Onsager):
      hall       : transport Hall coefficient (kappa_xy or alpha_xy), magnetization current removed
                   (nan for spin when S^z is not conserved, a non-collinear order)
      hall_local : the same before removing it
      drude_xx   : longitudinal coefficient per tau (kappa_xx / tau)
    tau (optional; a number, an array tau_n(k) of the shape of g.L, a callable tau(k, E) or a Lifetimes on the same
    grid) adds
      drude_tau    : the Drude (tau-linear) tensor [a, c] with tau_n(k) included (kappa_ac, j_a = -kappa_ac d_c T)
      drude_xx_tau : its xx element (a constant tau: exactly tau * drude_xx)
    The Hall coefficient is of order tau^0 (intrinsic) and does not depend on tau; the extrinsic (disorder) Hall
    parts are in engines.impurity.
    """
    sg = _sign(observable); A = g.cell_area
    conv = lambda v: (v / T) * sg * A
    if drive == "gradient":
        dxx, _ = g.linear_realgrad(T, 0, 0, kind=observable)
        _, lxy = g.linear_realgrad(T, 0, 1, kind=observable)
        _, lyx = g.linear_realgrad(T, 1, 0, kind=observable)
        hall_local = 0.5 * (conv(lxy) - conv(lyx))
        try:
            corr = magnetization(g, T, observable, dT=True)
        except ValueError:                       # spin not conserved (non-collinear order): no magnetization
            corr = float("nan")
    elif drive == "force":
        dxx, _ = g.linear(T, 0, 0, kind=observable)
        _, lxy = g.linear(T, 0, 1, kind=observable)
        _, lyx = g.linear(T, 1, 0, kind=observable)
        hall_local = 0.5 * (conv(lxy) - conv(lyx))
        if observable != "heat":
            try:
                corr = magnetization(g, T, observable) / T
            except ValueError:
                corr = float("nan")
        else:
            # force correction beyond 2M_E/T: 2 M_Berry + M_self-rotation + sum eps n m  (SM of the paper)
            if g.stats.name != "bose":
                raise NotImplementedError("drive 'force' for the heat current is derived for bosons; use 'gradient'")
            L, Om, _ = geometry(g); s = np.sign(L); e = np.abs(L); rho = E.bose(e, T)
            Lm, Ln = L[..., :, None], L[..., None, :]; Omu = np.sum(Om, -1)
            I1 = T ** 2 * ((e / T) * np.log1p(rho) + spence(1 - rho / (1 + rho)))
            S_ = lambda X: float(np.sum(X)) * g.meas * A * g.nambu
            Mself = S_(s * rho * np.sum(0.25 * (Ln ** 2 - Lm ** 2) * Om, -1))
            Mber = S_(-Omu * s * I1)
            Mmom = S_(s * rho * L * np.sum(0.5 * (Ln - Lm) * Om, -1))
            corr = (2 * Mber + Mself + Mmom) / T
    elif drive in ("zeeman", "electric"):
        # zeeman: field gradient, j_c = -sigma_cb d_b B (a magnon of spin q feels the force -q grad B, K -> K + B Q);
        # electric: potential phi coupled to the charge 'charge', j_c = sigma_cb E_b with E = -grad phi
        src = "spin" if drive == "zeeman" else "charge"
        # the engine field is e = -grad phi: zeeman keeps its sign convention (force -q grad B on a magnon of spin q,
        # Onsager-checked); electric: j = sigma E with E = e, so sigma = +current (Boltzmann-checked)
        conv = (lambda v: -A * sg * v) if drive == "zeeman" else (lambda v: A * sg * v)
        dxx, _ = g.linear(T, 0, 0, kind=observable, form=drive)
        _, lxy = g.linear(T, 0, 1, kind=observable, form=drive)
        _, lyx = g.linear(T, 1, 0, kind=observable, form=drive)
        hall_local = 0.5 * (conv(lxy) - conv(lyx))
        try:   # heat: remove the curl of the energy magnetization shifted by phi(r), i.e. the magnetization of src
            corr = magnetization(g, T, src) if observable == "heat" else 0.0
        except ValueError:
            raise ValueError(f"drive '{drive}' needs a conserved {src} charge")
    else:
        raise ValueError("drive must be 'gradient', 'force', 'zeeman' or 'electric'")
    out = dict(hall=hall_local + corr, hall_local=hall_local, drude_xx=conv(dxx))
    if tau is not None:
        from .lifetimes import tau_grid
        tg = tau_grid(g, tau)
        D = np.zeros((2, 2))
        if np.ndim(tg) == 0:
            D[0, 0] = conv(dxx)
            for a, c in ((0, 1), (1, 0), (1, 1)):
                S, f = _linear_source(g, T, c, observable, drive)
                D[a, c] = conv(f * g.current(g.Pd(S), a, observable))
            out["drude_tau"] = tg * D
            out["drude_xx_tau"] = tg * conv(dxx)
        else:
            W = _tau_weights(tg)
            for c in (0, 1):
                S, f = _linear_source(g, T, c, observable, drive)
                X = _pd_tau(g, S, W)
                for a in (0, 1):
                    D[a, c] = conv(f * g.current(X, a, observable))
            out["drude_tau"] = D
            out["drude_xx_tau"] = D[0, 0]
    return out


# ------------------------------------------------------------------ second order
def moyal_tensor(g, T, observable="heat"):
    """Current of the local equilibrium (Moyal term), C_{c;ab} per (dT)^2 in the engine convention J_c = C g_a g_b."""
    _, d2 = g._dT_N0(T)
    O = g.charge(observable)
    C = np.zeros((2, 2, 2))
    for c in (0, 1):
        jc = 0.5 * (O @ g.V[c] + g.V[c] @ O)
        for a, b in itertools.product((0, 1), repeat=2):
            C[c, a, b] = -np.real(np.sum(np.trace(g.Dk(g.Dk(jc, a), b) @ d2, axis1=-2, axis2=-1))) * g.meas * g.nambu / 8
    return C


# tau -> infinity limit of the force-drive correction, emulated by a large finite tau (units of hbar/E).  Paper AFM,
# T = 1: the correction at tau = 200 differs from tau = 800 by 2e-7 (relative).
TAU_INF = 200.0


def _solve_rates(g, S, Gam):
    """Exact solution with the relaxation matrix Gam (eigenbasis of K):  N~_qp = S~_qp / (i L_qp + Gam_qp)."""
    return g.from_qp(g.to_qp(S) / (1j * g.Lqp + Gam))


def _force_tau0_correction(g, T, e, c, tau_inf=TAU_INF, relaxation="same", observable="heat", W=None):
    """Current of order tau^0 that the force drive adds beyond the engine, per E_T^2 (engine convention).
    heat: [dZ + J1]_{tau -> inf} + J2 + Moyal (own current of the local state and the potential in the current
    operator); spin: dZ only, because the Weyl symbol of the spin current, (1/2){Q, V_psi} = (1 + psi) j^S for a
    linear psi, has no correction at the point where psi = 0.  Checked against ribbons driven by psi(y).
    Static intracell rotor excluded.
    W (optional): mode-resolved weights W = 1/Gamma (_tau_weights) of a tau_n(k); the limit tau -> inf is then taken
    along tau_n(k) -> lambda tau_n(k) with lambda min(tau) = tau_inf (the shape of tau_n(k) kept)."""
    e = np.asarray(e, float); K, V = g.K, g.V
    anti = lambda X, Y: X @ Y + Y @ X
    comm = lambda X, Y: X @ Y - Y @ X
    tr = lambda J, X: float(np.real(np.sum(np.trace(J @ X, axis1=-2, axis2=-1)))) * g.meas * g.nambu
    N0 = g.N0(T)
    j0 = 0.5 * anti(g.charge(observable), V[c])
    m = E.relaxation_rate(relaxation, 2)
    if W is None:
        solve = lambda S, n: g.solve_exact(S, n, tau_inf)
    else:
        diagW = np.diagonal(W, axis1=-2, axis2=-1)
        Gam = np.min(diagW) / (tau_inf * W)                  # Gamma_nm / lambda, lambda = tau_inf / min tau_n(k)
        solve = lambda S, n: _solve_rates(g, S, n * Gam)
    rho1 = solve(g.DT(N0, e), 1)
    Y = solve(-1j * comm(K, rho1), m)
    dZ = solve(0.5 * sum(e[a] * anti(V[a], Y) for a in (0, 1)), m)
    if observable != "heat":
        return tr(j0, dZ)
    J1 = -0.25j * sum(e[a] * (comm(K, g.Dk(V[c], a)) + comm(V[c], V[a])) for a in (0, 1))
    J2 = 0.125 * sum(e[a] * e[b] * anti(V[a], g.Dk(V[c], b)) for a in (0, 1) for b in (0, 1))
    DDN0 = sum(e[a] * e[b] * g.Dk(g.Dk(N0, a), b) for a in (0, 1) for b in (0, 1))
    return tr(j0, dZ) + tr(J1, rho1) + tr(J2, N0) - 0.25 * tr(j0, DDN0)


def second_order(g, T, observable="heat", drive="gradient", transport=True, relaxation="same", ordering="luttinger",
                 tau1_magnetization=None, tau=None):
    """
    Second-order coefficients per cell, kappa^(n)_{c;ab} (or alpha), n = 2 (Drude), 1 (Berry-curvature dipole),
    0 (intrinsic), as arrays [c, a, b] symmetric in (a, b).  transport=True adds to n = 0 the current of the
    local equilibrium (gradient) or the force's own current (force).
    tau1_magnetization (gradient drive; default: the value of transport) removes from n = 1 the curl of the
    magnetization carried by the tau-linear Drude distribution (tau1_magnetization_tensor), the counterpart of dM/dT
    at linear order: the transport coefficient, as in Kondo and Akagi, PRR 4, 013186 (2022).  False gives the local
    tau^1 current.
    relaxation (force drive only): 'same' (default; every order relaxes at 1/tau, as the gradient, so the two drives
    are compared on equal terms) or 'adiabatic' (order n relaxes at n/tau, as in Varshney et al.; Drude halved).
    The statistical drive always relaxes at 1/tau towards the local equilibrium.
    ordering (force drive only): 'luttinger' (default, K_psi = K + (1/2){K, psi}) or 'varshney' (the source term of
    Varshney et al., PRB 108, 165412 (2023), Eq. 2, with the interband Berry connection).  The force's own current
    (transport=True) is derived for the Luttinger ordering; with 'varshney' use transport=False (state only).
    tau (any drive; a number, an array tau_n(k) of the shape of g.L, a callable tau(k, E) or a Lifetimes on the
    same grid, see the module text) adds the key "tau": {2, 1, 0: the contributions with tau_n(k) included, and
    "total": their sum}, in the units of the coefficients (gradient: j_c = -sum_ab total_cab d_aT d_bT).  A constant
    tau gives exactly tau^n times the coefficients; a k-dependent tau also changes the tau^0 part (the 1/tau interband
    terms then weigh the bands differently), and needs tau > 0 on every grid point.  Mechanical drives (force,
    electric): d_k acts on tau_n(k) as well (Boltzmann: tau F.d_k (tau F.d_k f0)); the force's own tau^0 current is
    its tau -> inf limit taken along lambda tau_n(k).
    Returns dict {2: (2,2,2), 1: ..., 0: ...} (and "tau").
    """
    sg = _sign(observable); A = g.cell_area
    out = {n: np.zeros((2, 2, 2)) for n in (2, 1, 0)}
    key = {2: "tau2", 1: "tau1", 0: "tau0"}
    if drive == "gradient":
        dirs = {"x": (1.0, 0.0), "y": (0.0, 1.0), "s": (1.0, 1.0)}
        ser = {k: g.realgrad_series(T, np.array(v))["nl"] for k, v in dirs.items()}
        for n in (2, 1, 0):
            for c in (0, 1):
                cur = {k: g.current(ser[k][key[n]], c, observable) for k in dirs}
                xx, yy = cur["x"], cur["y"]; xy = 0.5 * (cur["s"] - xx - yy)
                out[n][c] = -A * sg * np.array([[xx, xy], [xy, yy]])
        if transport:
            out[0] += -A * sg * moyal_tensor(g, T, observable)
        use_mag = transport if tau1_magnetization is None else tau1_magnetization
        if use_mag:
            try:
                out[1] += tau1_magnetization_tensor(g, T, observable)
            except ValueError:                     # charge not conserved (non-collinear order): no magnetization term
                if observable != "heat":
                    out[1][:] = np.nan
        if tau is not None:
            out["tau"] = _second_order_tau(g, T, observable, out, tau, transport, use_mag)
    elif drive == "force":
        for n in (2, 1, 0):
            for c, a, b in itertools.product((0, 1), repeat=3):
                if b < a:
                    continue
                X = g.nonlinear(T, c, a, b, kind=observable, form=ordering, relaxation=relaxation)[key[n]]
                out[n][c, a, b] = out[n][c, b, a] = -A * sg * X / T ** 2
        if transport and ordering == "luttinger":
            for c in (0, 1):
                ex, ey = np.array([1.0, 0.0]), np.array([0.0, 1.0])
                fc = lambda e: _force_tau0_correction(g, T, e, c, relaxation=relaxation, observable=observable)
                cx, cy, cs = fc(ex), fc(ey), fc(ex + ey)
                cxy = 0.5 * (cs - cx - cy)
                out[0][c] += -A * sg * np.array([[cx, cxy], [cxy, cy]]) / T ** 2
        if tau is not None:
            out["tau"] = _second_order_tau_mechanical(g, T, observable, drive, out, tau, relaxation, ordering,
                                                      transport and ordering == "luttinger")
    elif drive == "electric":
        # uniform electric field (a mechanical drive: no magnetization correction), j_c = sum_n tau^n chi^(n)_cab E_a E_b
        for n in (2, 1, 0):
            for c, a, b in itertools.product((0, 1), repeat=3):
                if b < a:
                    continue
                X = g.nonlinear(T, c, a, b, kind=observable, form="electric", relaxation=relaxation)[key[n]]
                out[n][c, a, b] = out[n][c, b, a] = A * sg * X
        if tau is not None:
            out["tau"] = _second_order_tau_mechanical(g, T, observable, drive, out, tau, relaxation, "electric", False)
    else:
        raise ValueError("drive must be 'gradient', 'force' or 'electric'")
    return out


def _mechanical_series_tau(g, T, e1, e2, form, relaxation, W):
    """kinetic.QKTGrid.second_order with the mode-resolved relaxation W = 1/Gamma (module text), tau included:
    rho1 = W o Pd(S0) + G(S0) - Gamma o G^2(S0),  S0 = D(N0, e1);  second order with the rate m Gamma (m = 1 'same',
    2 'adiabatic'):  tau2 = W o Pd(DA)/m,  tau1 = W o Pd(DB)/m + G(DA),  tau0 = W o Pd(DC)/m + G(DB) - m Gamma o G^2(DA),
    D_a acting on W(k) too (the Boltzmann tau E.d_k (tau E.d_k f0) of a k-dependent tau)."""
    m = E.relaxation_rate(relaxation, 2)
    S0 = g.DT(g.N0(T), e1, form)
    A1, B1, C1 = _pd_tau(g, S0, W), g.G(S0), _c_tau(g, S0, W)
    DA, DB, DC = (g.DT(X, e2, form) for X in (A1, B1, C1))
    return dict(tau2=_pd_tau(g, DA, W) / m,
                tau1=_pd_tau(g, DB, W) / m + g.G(DA),
                tau0=_pd_tau(g, DC, W) / m + g.G(DB) + m * _c_tau(g, DA, W))


def _second_order_tau_mechanical(g, T, observable, drive, coef, tau, relaxation, form, correction):
    """Contributions {2, 1, 0, 'total'} of the force ('luttinger'/'varshney' form) or electric drive with tau_n(k),
    in the units of second_order's coefficients for that drive.  correction: add the force's own tau^0 current
    (_force_tau0_correction, its tau -> inf limit along lambda tau_n(k))."""
    from .lifetimes import tau_grid
    tg = tau_grid(g, tau)
    if np.ndim(tg) == 0:
        res = {n: tg ** n * coef[n] for n in (2, 1, 0)}
        res["total"] = res[2] + res[1] + res[0]
        return res
    if np.any(tg <= 0):
        raise ValueError("second_order: tau must be positive on every grid point (fill the states outside the "
                         "energy window with a finite tau, e.g. Lifetimes.on_grid(fill=...))")
    sg = _sign(observable); A = g.cell_area
    W = _tau_weights(tg)
    key = {2: "tau2", 1: "tau1", 0: "tau0"}
    unit = (lambda X: -A * sg * X / T ** 2) if drive == "force" else (lambda X: A * sg * X)
    res = {n: np.zeros((2, 2, 2)) for n in (2, 1, 0)}
    ex = np.eye(2)
    ser = {(a, b): _mechanical_series_tau(g, T, ex[a], ex[b], form, relaxation, W)
           for a, b in itertools.product((0, 1), repeat=2)}
    for n in (2, 1, 0):
        for c, a, b in itertools.product((0, 1), repeat=3):
            if b < a:
                continue
            X = 0.5 * (g.current(ser[a, b][key[n]], c, observable) + g.current(ser[b, a][key[n]], c, observable))
            res[n][c, a, b] = res[n][c, b, a] = unit(X)
    if correction:
        for c in (0, 1):
            e0, e1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
            fc = lambda e: _force_tau0_correction(g, T, e, c, relaxation=relaxation, observable=observable, W=W)
            cx, cy, cs = fc(e0), fc(e1), fc(e0 + e1)
            cxy = 0.5 * (cs - cx - cy)
            res[0][c] += -A * sg * np.array([[cx, cxy], [cxy, cy]]) / T ** 2
    res["total"] = res[2] + res[1] + res[0]
    return res


def _second_order_tau(g, T, observable, coef, tau, transport, use_mag):
    """Contributions {2, 1, 0, 'total'} of the gradient drive with tau_n(k) (second_order)."""
    from .lifetimes import tau_grid
    tg = tau_grid(g, tau)
    if np.ndim(tg) == 0:
        res = {n: tg ** n * coef[n] for n in (2, 1, 0)}
    else:
        if np.any(tg <= 0):
            raise ValueError("second_order: tau must be positive on every grid point (fill the states outside the "
                             "energy window with a finite tau, e.g. Lifetimes.on_grid(fill=...))")
        sg = _sign(observable); A = g.cell_area
        W = _tau_weights(tg)
        dirs = {"x": (1.0, 0.0), "y": (0.0, 1.0), "s": (1.0, 1.0)}
        ser = {k: _realgrad_series_tau(g, T, np.array(v), W) for k, v in dirs.items()}
        res = {n: np.zeros((2, 2, 2)) for n in (2, 1, 0)}
        key = {2: "tau2", 1: "tau1", 0: "tau0"}
        for n in (2, 1, 0):
            for c in (0, 1):
                cur = {k: g.current(ser[k][key[n]], c, observable) for k in dirs}
                xx, yy = cur["x"], cur["y"]; xy = 0.5 * (cur["s"] - xx - yy)
                res[n][c] = -A * sg * np.array([[xx, xy], [xy, yy]])
        if transport:
            res[0] += -A * sg * moyal_tensor(g, T, observable)
        if use_mag:
            try:
                res[1] += tau1_magnetization_tensor(g, T, observable, tau=tg)
            except ValueError:
                if observable != "heat":
                    res[1][:] = np.nan
    res["total"] = res[2] + res[1] + res[0]
    return res


# ------------------------------------------------------------------ light
def light(g, omega, pol, T, gamma=0.05, observable="spin", gamma2=None):
    """DC photocurrent (shift + injection, engine units, field amplitude 1; densities per unit area) and absorbed
    power.  gamma2: damping of the second-order density matrix (default gamma)."""
    tot, parts = E.photocurrent(g, omega, pol, T, gamma=gamma, kind=observable, dressed=(observable == "heat"),
                                gamma2=gamma2)
    P = E.absorption(g, omega, pol, T, gamma=gamma)
    return dict(current=tot, shift=parts["shift"], injection=parts["inj"], absorption=P)
