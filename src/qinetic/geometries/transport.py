"""
Two-terminal coherent transport (Landauer-Buttiker) for Hermitian quadratic models: fermions, or bosons without
pairing (magnons of collinear ferromagnets, phonons are not Hermitian in this sense).

Geometry: a ribbon of Ny cells along a2, infinite along a1 (= x).  The two semi-infinite ends are the leads (clean),
the middle Nx slices are the device (optionally with on-site Anderson disorder).  A slice is the column of Ny cells
with the same n1; slices further apart than one are grouped into principal layers.

  T(E) = Tr[Gamma_L G_1N Gamma_R G_1N^dag]                 Caroli et al., J. Phys. C 4, 916 (1971)
  Gamma = i (Sigma - Sigma^dag),  Sigma from the surface Green function of each lead
          (decimation: Lopez Sancho, Lopez Sancho, Rubio, J. Phys. F 15, 851 (1985))
  G_1N by the recursive Green function method (Lewenkopf and Mucciolo, J. Comput. Electron. 12, 203 (2013)).

Linear response from T(E) (k_B = 1, energies measured as in the model: fermions from mu):
  L_n(mu, T) = int dE T(E) (E - mu)^n (-df/dE)
  fermions: G = (e^2/h) L_0,  S = -L_1 / (e T L_0),  kappa = (L_2 - L_1^2 / L_0) / (h T)
  bosons:   kappa = (1/h) int dE T(E) E dn/dT                (chemical potential 0)
Each open channel at a perfectly transmitted energy contributes e^2/h (fermions) and, at low temperature,
the thermal conductance quantum pi^2 k_B^2 T / (3h)  (Pendry, J. Phys. A 16, 2161 (1983); Rego and Kirczenow,
PRL 81, 232 (1998)).
"""
import numpy as np


# ------------------------------------------------------------------ the ribbon cut into slices
def slices(model, Ny):
    """H_m: the block between slice n1 and slice n1 + m (m = 0, 1, ..., R), each (Ny d) x (Ny d)."""
    t = model.bloch_table
    if t is None:
        raise ValueError("transport needs the Bloch table of the model; model['H'] was overridden")
    metric = np.asarray(model.species.metric)
    if not np.allclose(metric, np.eye(metric.shape[0])):
        raise NotImplementedError("transport needs a Hermitian model (fermions, or bosons without pairing); "
                                  "para-unitary (BdG) transport is not available yet")
    d = metric.shape[0]
    R = max(abs(n1) for n1, _ in t)
    H = [np.zeros((Ny * d, Ny * d), complex) for _ in range(R + 1)]
    for (n1, n2), tt in t.items():
        if n1 < 0:
            continue
        for i2 in range(Ny):
            j2 = i2 + n2
            if 0 <= j2 < Ny:
                H[n1][i2 * d:(i2 + 1) * d, j2 * d:(j2 + 1) * d] += tt
    if np.abs(H[0] - H[0].conj().T).max() > 1e-10:
        raise RuntimeError("slice Hamiltonian is not Hermitian")
    return H


def principal_layer(H):
    """Group R slices into one layer: H00 (on-layer) and H01 (layer n -> n+1), nearest-layer coupling only."""
    R = len(H) - 1
    if R == 0:
        raise ValueError("the model has no hopping along a1: nothing to transport")
    M = H[0].shape[0]
    H00 = np.zeros((R * M, R * M), complex); H01 = np.zeros_like(H00)
    for a in range(R):
        for b in range(R):
            m = b - a
            if 0 <= m <= R:
                H00[a * M:(a + 1) * M, b * M:(b + 1) * M] = H[m]
            elif m < 0:
                H00[a * M:(a + 1) * M, b * M:(b + 1) * M] = H[-m].conj().T
            m = b + R - a                                        # layer n slice a -> layer n+1 slice b
            if m <= R:
                H01[a * M:(a + 1) * M, b * M:(b + 1) * M] = H[m]
    return H00, H01


# ------------------------------------------------------------------ Green functions
def surface_green(z, H00, t, tol=1e-12, maxiter=200):
    """Surface Green function of a semi-infinite chain of layers H00 coupled by t (surface -> bulk), decimation.
    z a number: (M, M); z an array of energies: (len(z), M, M), all energies decimated at once (stacked LAPACK and
    BLAS calls, each energy stopped at its own convergence: the same iterations and numbers as one by one)."""
    if np.ndim(z) > 0:
        return _surface_green_stack(np.asarray(z, complex).ravel(), H00, t, tol, maxiter)
    es, e, a, b = H00.copy(), H00.copy(), t.copy(), t.conj().T.copy()
    I = np.eye(len(H00))
    for _ in range(maxiter):
        g = np.linalg.inv(z * I - e)
        agb, bga = a @ g @ b, b @ g @ a
        es, e = es + agb, e + agb + bga
        a, b = a @ g @ a, b @ g @ b
        if np.abs(a).max() + np.abs(b).max() < tol:
            break
    return np.linalg.inv(z * I - es)


def _surface_green_stack(z, H00, t, tol, maxiter):
    n, M = len(z), len(H00)
    H00, t = np.asarray(H00, complex), np.asarray(t, complex)
    es = np.broadcast_to(H00, (n, M, M)).copy(); e = es.copy()
    a = np.broadcast_to(t, (n, M, M)).copy(); b = np.broadcast_to(t.conj().T, (n, M, M)).copy()
    I = np.eye(M)
    zz = z[:, None, None]
    act = np.arange(n)
    for _ in range(maxiter):
        if len(act) == 0:
            break
        aa, bb, ee = a[act], b[act], e[act]
        g = np.linalg.inv(zz[act] * I - ee)
        agb, bga = aa @ g @ bb, bb @ g @ aa
        es[act], e[act] = es[act] + agb, ee + agb + bga
        a_new, b_new = aa @ g @ aa, bb @ g @ bb
        a[act], b[act] = a_new, b_new
        conv = np.abs(a_new).max(axis=(1, 2)) + np.abs(b_new).max(axis=(1, 2)) < tol
        act = act[~conv]
    return np.linalg.inv(zz * I - es)


def _transmission_stack(E, H00, H01, dis, Nx, eta, q, vals):
    """T(E) (and T by charge) of a stack of energies: the recursion of transmission() on stacked matrices."""
    n, M = len(E), len(H00)
    z = (E + 1j * eta)[:, None, None]
    I = np.eye(M)
    H10 = H01.conj().T
    gL = _surface_green_stack(E + 1j * eta, H00, H10, 1e-12, 200)           # left lead: towards -x
    gR = _surface_green_stack(E + 1j * eta, H00, H01, 1e-12, 200)           # right lead: towards +x
    SL = H10 @ gL @ H01
    SR = H01 @ gR @ H10
    GL, GR = 1j * (SL - np.conj(np.swapaxes(SL, 1, 2))), 1j * (SR - np.conj(np.swapaxes(SR, 1, 2)))
    G = np.linalg.inv(z * I - H00 - np.diag(dis[0]) - SL - (SR if Nx == 1 else 0))
    G1n = G
    for k in range(1, Nx):
        Sig = H10 @ G @ H01
        G = np.linalg.inv(z * I - H00 - np.diag(dis[k]) - Sig - (SR if k == Nx - 1 else 0))
        G1n = G1n @ H01 @ G
    A = GL @ G1n
    G1nH = np.conj(np.swapaxes(G1n, 1, 2))
    T = np.real(np.trace(A @ GR @ G1nH, axis1=1, axis2=2))
    Tq = {}
    for v in (vals if q is not None else []):
        P = np.diag((np.abs(q - v) < 1e-9).astype(float))
        Tq[float(v)] = np.real(np.trace(A @ (P @ GR @ P) @ G1nH, axis1=1, axis2=2))
    return T, Tq


def transmission(model, Ny, E, Nx=1, disorder=0.0, seed=0, eta=1e-8, charge=None, workers=None):
    """
    Transmission T(E) between the two leads through Nx clean (disorder = 0) or disordered principal layers.
    disorder = W: on-site energies uniform in [-W/2, W/2] on every orbital of the device (Anderson).
    charge: a diagonal charge of the model ("sz"): returns also T resolved by the charge arriving in the right lead.
    The energies are independent: they are processed in stacks (decimation and recursion on stacked matrices) and the
    stacks on parallel.pmap (workers; None: parallel.workers()), the same numbers as one energy at a time.
    Returns dict(E, T [, T_by_charge {value: T}]) ."""
    from .. import parallel
    H00, H01 = principal_layer(slices(model, Ny))
    n = len(H00)
    E = np.atleast_1d(np.asarray(E, float))
    rng = np.random.default_rng(seed)
    dis = [rng.uniform(-disorder / 2, disorder / 2, n) if disorder else np.zeros(n) for _ in range(Nx)]
    q = vals = None
    if charge is not None:
        from .finite import _charge_diag
        q = _charge_diag(model, charge, n // np.asarray(model.species.metric).shape[0])
        vals = np.unique(np.round(q, 9))
    stack = max(1, min(len(E), 400_000 // max(n * n, 1)))
    nparts = max(1, -(-len(E) // stack))
    parts = parallel.pmap(lambda sl: _transmission_stack(E[sl], H00, H01, dis, Nx, eta, q, vals),
                          [parallel.split(len(E), nparts, i) for i in range(nparts)], workers=workers)
    T = np.concatenate([p[0] for p in parts])
    out = dict(E=E, T=T)
    if q is not None:
        out["T_by_charge"] = {float(v): np.concatenate([p[1][float(v)] for p in parts]) for v in vals}
    return out


# ------------------------------------------------------------------ linear response from T(E)
def landauer(E, T, Temp, mu=0.0, statistics="fermi"):
    """
    Linear-response coefficients from T(E) on a uniform energy grid E (it must cover mu +- ~20 Temp; bosons: the
    whole band).  Fermions: conductance G (e^2/h), Seebeck S (k_B/e), electronic thermal conductance kappa
    (k_B^2 T / h ... in units k_B = h = 1) and kappa / kappa_0 with kappa_0 = pi^2 T / 3 per channel; Lorenz number
    kappa / (G T) (pi^2 / 3 for a smooth T(E)).  Bosons: kappa and kappa / kappa_0."""
    E, T = np.asarray(E, float), np.asarray(T, float)
    dE = E[1] - E[0]
    if statistics == "fermi":
        x = (E - mu) / Temp
        mdf = 1 / (4 * Temp * np.cosh(x / 2) ** 2)                 # -df/dE
        L0, L1, L2 = (np.sum(T * (E - mu) ** k * mdf) * dE for k in (0, 1, 2))
        kap = (L2 - L1 ** 2 / L0) / Temp if L0 > 0 else 0.0
        return dict(G=L0, S=-L1 / (Temp * L0) if L0 > 0 else 0.0, kappa=kap,
                    kappa_over_kappa0=kap / (np.pi ** 2 * Temp / 3), lorenz=kap / (L0 * Temp) if L0 > 0 else np.nan)
    pos = E > 0
    x = E[pos] / Temp
    dndT = x / Temp / (4 * np.sinh(x / 2) ** 2)                   # d n_B / dT
    kap = np.sum(T[pos] * E[pos] * dndT) * dE
    return dict(kappa=kap, kappa_over_kappa0=kap / (np.pi ** 2 * Temp / 3))


# ------------------------------------------------------------------ normal metal - superconductor junction
def _normal_part(blocks, n):
    """The same BdG slice blocks with the pairing removed (the normal-metal lead of the same material)."""
    out = []
    for X in blocks:
        Y = X.copy()
        M = Y.shape[0] // (2 * n)                          # cells in the block
        e = np.tile(np.r_[np.ones(n), np.zeros(n)], M).astype(bool)
        Y[np.ix_(e, ~e)] = 0; Y[np.ix_(~e, e)] = 0
        out.append(Y)
    return out


def andreev_conductance(model, Ny, E, Nx=1, barrier=0.0, disorder=0.0, seed=0, eta=1e-8, lead_mu=None):
    """
    Differential conductance dI/dV (units e^2/h, T = 0, bias eV = E) of a normal metal - superconductor junction:
    left lead = the model without pairing, a tunnel barrier U on its last layer (+U electrons, -U holes), then Nx
    superconducting layers and a semi-infinite superconducting lead (Blonder, Tinkham and Klapwijk, PRB 25, 4515
    (1982); Green-function form: Anantram and Datta, PRB 53, 16390 (1996)):
        G = N_e - R_ee + R_he = 2 R_he + T_e,     R_he = Tr[Gamma_L^h G_11 Gamma_L^e G_11^dag]
    (T_e: electrons transmitted as quasiparticles into the superconductor, nonzero above the gap).
    lead_mu: chemical potential of the normal lead (default: that of the superconductor), e.g. to keep the lead
    metallic when the superconductor is a trivial wire with |mu| > 2t.
    A Majorana zero mode at the end of a topological wire gives G(0) = 2 e^2/h for any barrier
    (Law, Lee and Ng, PRL 103, 237001 (2009)); a trivial superconductor gives G(0) -> 0 behind a barrier.
    Returns dict(E, G, R_he, T_e)."""
    if not model.extra.get("superconductor"):
        raise ValueError("andreev_conductance needs a superconductor (fermions with pairing)")
    n = model.dim // 2
    S = slices(model, Ny)
    S00, S01 = principal_layer(S)
    N00, N01 = principal_layer(_normal_part(S, n))
    m = len(S00)
    e = np.tile(np.r_[np.ones(n), np.zeros(n)], m // (2 * n)).astype(bool)
    Pe, Ph = np.diag(e.astype(float)), np.diag((~e).astype(float))
    if lead_mu is not None:                               # onsite already holds -mu; electrons -dmu, holes +dmu
        dmu = float(lead_mu) - model.species.mu
        N00 = N00 - dmu * (Pe - Ph)
    rng = np.random.default_rng(seed)
    # layers of the device: the barrier (normal), then Nx superconducting layers; couplings: normal hopping
    H = [N00 + barrier * (Pe - Ph)] + [S00 + (np.diag(rng.uniform(-disorder / 2, disorder / 2, m) * np.where(e, 1, -1))
                                              if disorder else 0) for _ in range(Nx)]
    Vc = [N01] + [S01] * (Nx - 1)                          # H[k] -> H[k+1]
    I = np.eye(m)
    G_out, R_out, T_out = (np.zeros(len(np.atleast_1d(E))) for _ in range(3))
    for i, en in enumerate(np.atleast_1d(np.asarray(E, float))):
        z = en + 1j * eta
        SL = N01.conj().T @ surface_green(z, N00, N01.conj().T) @ N01
        SR = S01 @ surface_green(z, S00, S01) @ S01.conj().T
        GL = 1j * (SL - SL.conj().T); GR = 1j * (SR - SR.conj().T)
        # right-to-left sweep: gs[k] = Green function of layers k..N connected to the right lead (not to the left)
        L = len(H)
        gs = [None] * L
        gs[-1] = np.linalg.inv(z * I - H[-1] - SR - (SL if L == 1 else 0))
        for k in range(L - 2, -1, -1):
            gs[k] = np.linalg.inv(z * I - H[k] - Vc[k] @ gs[k + 1] @ Vc[k].conj().T - (SL if k == 0 else 0))
        G11 = gs[0]                                          # full Green function of the first layer
        G1N = G11
        for k in range(1, L):
            G1N = G1N @ Vc[k - 1] @ gs[k]                    # G_1k = G_1,k-1 V_{k-1} g_k
        Rhe = np.real(np.trace(Ph @ GL @ Ph @ G11 @ Pe @ GL @ Pe @ G11.conj().T))
        Te = np.real(np.trace(GR @ G1N.conj().T @ Pe @ GL @ Pe @ G1N))
        R_out[i], T_out[i] = Rhe, Te
        G_out[i] = 2 * Rhe + Te
    return dict(E=np.atleast_1d(np.asarray(E, float)), G=G_out, R_he=R_out, T_e=T_out)
