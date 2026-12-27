"""
Accumulation of spin, orbital angular momentum, heat and charge at surfaces and interfaces, driven by bulk currents:
drift-diffusion with relaxation lengths and boundary conditions, with the coefficients taken from the kinetic engine.

DRIFT-DIFFUSION (one channel)
-----------------------------
A density rho = chi phi with conjugate potential phi (spin accumulation mu_s, orbital accumulation mu_L, magnon
chemical potential, magnon temperature, electrochemical potential) obeys, across a stack of layers along y,
    j   = -sigma d_y phi + j_src                 (j_src: a uniform source current, e.g. the spin Hall current
                                                  theta_SH j_c, the spin Nernst current alpha_xy d_xT, the thermal
                                                  Hall current, a bath-gradient driven current)
    d_y j = -chi phi / tau_s                     (relaxation of the accumulated density; tau_s = infinity for a
                                                  conserved charge)
    ->  phi'' = phi / lambda^2,   lambda = sqrt(D tau_s),   D = sigma / chi.
Solution in every layer: phi = A cosh(s/lambda) + B sinh(s/lambda) (s measured from the layer centre), or A + B s for
a conserved channel.  Boundary conditions (literature standard: Valet and Fert, PRB 48, 7099 (1993); Zhang, PRL 85,
393 (2000); Chen et al., PRB 87, 144411 (2013); Manchon et al., RMP 91, 035004 (2019), Sec. II):
    outer face, outward normal n:   n j = G phi            G = 0: open surface (no current through it),
                                                           0 < G < inf: leak into a reservoir held at phi = 0
                                                           (a spin sink: spin-mixing conductance G_r; a heat
                                                           bath: Kapitza conductance), G = inf: phi = 0
    interface between layers i, i+1:   j_i = j_{i+1}       (current continuity)
                                       j = G (phi_i - phi_{i+1})   (interface conductance; G = inf: phi continuous)
Units are those of the inputs (SI or code units): G has the units of sigma / length.

Closed forms (tests):
    open bar of width W, uniform source:   phi(y) = (j_src lambda / sigma) sinh(y/lambda) / cosh(W/2lambda),
                                           phi(+-W/2) = +-(j_src lambda / sigma) tanh(W/2lambda)
        (spin Hall accumulation: Zhang 2000 with phi = mu_s / e and sigma -> sigma_c / 2 below; magnon spin Nernst
         accumulation: Zhang and Cheng, Phys. Rev. Applied 16, 034035 (2021), Eq. 8);
    conserved charge (lambda -> inf):       phi(y) = j_src y / sigma (the Hall voltage of a bar);
    spin Hall magnetoresistance (Chen et al. 2013, Eq. 9 with Im G = 0): heavy-metal film of thickness d on a spin
    sink with real spin-mixing conductance G_r,
        Delta rho_1 / rho = theta^2 (lambda/d) 2 lambda G_r tanh^2(d/2lambda) / (sigma + 2 lambda G_r coth(d/lambda)).

Electron spin channel convention (Chen et al. 2013): phi = mu_s / e (V), mu_s = mu_up - mu_down; spin current in
charge units (A/m^2), j_s = -(sigma_c/2) d_y phi + theta_SH j_c, i.e. channel conductivity sigma_c / 2; interface
j_s = G_r phi with G_r in S/m^2.  Orbital channel: the same with the orbital Hall conductivity and the orbital
diffusion length lambda_L (orbital accumulation: Go, Jo, Kim and Lee, PRL 121, 086602 (2018); observed by
Choi et al., Nature 619, 52 (2023) and Lyalin et al., PRL 131, 156702 (2023)).

COUPLED CHANNELS
----------------
Several potentials phi = (phi_1, ..., phi_n) with an Onsager matrix and a relaxation matrix:
    j = -Sigma d_y phi + j_src,   d_y j = -Gamma phi,   Gamma = chi / tau  (all densities relax at the same rate)
-> Sigma phi'' = Gamma phi, solved on the eigenvectors of Sigma^-1 Gamma (real positive eigenvalues 1/lambda_k^2 for
the thermodynamic pairs below).  Magnons: phi = (mu, delta T_m), the magnon chemical potential and the magnon
temperature relative to the bath (Cornelissen, Peters and van Wees, PRB 94, 014412 (2016): coupled mu and T_m).

COEFFICIENTS FROM THE ENGINE
----------------------------
bulk_channels(g, T, tau): Boltzmann sums on a kinetic.QKTGrid with the engine's occupation w(L) and band charges.
A local equilibrium with potentials (mu, dT) shifts K -> K + mu Q (Q = eta S^z; band charge q_n = -(T^-1 Q T)_nn, the
spin in units of -hbar z as in engines.responses, so that mu couples to q_n as L_n -> L_n - q_n mu) and T -> T + dT,
so that every column changes by
    dN_n = n(1+n)/T [ q_n mu + L_n dT / T ]           (w(L) = sign(L) n_B(|L|), w'(L) = -n(1+n)/T).
Densities  rho_O = nambu sum_k O_n N_n,  O = q_n (spin, engine convention -hbar z) or L_n (energy):
    chi_{O,P} = nambu sum_k O_n dN_n/dP,                  P = mu, T
    Sigma_{O,P} = tau nambu sum_k O_n v_n,y^2 dN_n/dP     (relaxation-time Boltzmann, intraband),
per unit area (code units).  The bath gradient d_yT drives j_src = -Sigma[:, T] d_yT.  spin_lifetime(g, T, rates)
gives the spin relaxation time of the mu mode from mode rates (e.g. lifetimes.gilbert_rates): the chi-weighted mean
rate, 1/tau_s = sum q^2 n(1+n) / tau_n / sum q^2 n(1+n).

MICROSCOPIC CHECK
-----------------
ribbon_accumulation(rib, T, tau): the kinetic ribbon of geometries.realspace (relaxation to the local equilibrium
at rate 1/tau, no gradient expansion) with T = T0 + g y: the density deviation from the local equilibrium,
delta rho = rho - rho_loc, and the current across the ribbon, per row, at order g.  Since the collision term relaxes
every density at 1/tau, continuity gives the exact sum rule  int_0^{W/2} delta rho dy = tau j_y(0)  (accumulated
amount per edge = tau times the bulk current), which drift-diffusion also obeys; the shape near the edge tests the
diffusion closure, which is not controlled when lambda ~ mean free path (relaxation-time approximation).

TENSOR TOOLS (second-order transverse heat current, net current through cuts)
-----------------------------------------------------------------------------
ribbon_component(kappa, theta): e_c n_a n_b kappa_cab, the coefficient a ribbon along e = (cos theta, sin theta) with
the gradient along n = (-sin theta, cos theta) measures.  symmetric_part(kappa) (the part that deposits heat, measured
without edges by a heater or a thermal grating), delta_from_ribbon(...) (Delta = kappa_xyy - kappa_yxy from one ribbon
coefficient and the symmetric part), rotated_config(cfg, along, partner) (the same crystal with a chosen lattice vector
along x, for ribbons in other directions).
"""
import copy
from dataclasses import dataclass, field

import numpy as np

INF = np.inf


# ====================================================================== one channel, stack of layers
@dataclass
class Layer:
    """One layer of a drift-diffusion stack along y.
      thickness : extent along y
      sigma     : conductivity of the channel, j = -sigma d_y phi + source
      length    : relaxation length lambda (np.inf: conserved density)
      source    : uniform source current density along y (spin Hall, spin Nernst, thermal Hall, ...)
      chi       : susceptibility, density = chi phi (only for densities and the neutrality condition)."""
    thickness: float
    sigma: float
    length: float = INF
    source: float = 0.0
    chi: float = 1.0
    name: str = ""

    @property
    def conserved(self):
        return not np.isfinite(self.length)

    @property
    def tau(self):
        """Relaxation time lambda^2 chi / sigma (inf for a conserved channel)."""
        return INF if self.conserved else self.length ** 2 * self.chi / self.sigma

    def basis(self, s):
        """phi and d phi/dy per unit coefficient (A, B) at the distance s from the layer centre: arrays (2,), (2,)."""
        if self.conserved:
            return np.array([1.0, s]), np.array([0.0, 1.0])
        lam = self.length
        c, h = np.cosh(s / lam), np.sinh(s / lam)
        return np.array([c, h]), np.array([h, c]) / lam


@dataclass
class StackProfile:
    """Solution of solve_stack: phi(y), current(y), density(y) on y measured from the bottom face (y = 0)."""
    layers: list
    faces: np.ndarray          # layer boundaries, len(layers) + 1
    coef: np.ndarray           # (L, 2): A, B of every layer

    def _locate(self, y):
        y = np.atleast_1d(np.asarray(y, float))
        i = np.clip(np.searchsorted(self.faces, y, side="right") - 1, 0, len(self.layers) - 1)
        return y, i

    def _eval(self, y, what):
        y, idx = self._locate(y)
        out = np.empty_like(y)
        for k, (yy, i) in enumerate(zip(y, idx)):
            lay = self.layers[i]
            s = yy - 0.5 * (self.faces[i] + self.faces[i + 1])
            f, df = lay.basis(s)
            phi, dphi = f @ self.coef[i], df @ self.coef[i]
            out[k] = {"phi": phi, "current": -lay.sigma * dphi + lay.source, "density": lay.chi * phi}[what]
        return out

    def phi(self, y):
        return self._eval(y, "phi")

    def current(self, y):
        return self._eval(y, "current")

    def density(self, y):
        return self._eval(y, "density")

    def face_values(self, i, side):
        """phi and j at face i (0 = bottom), from the layer below (side = -1) or above (side = +1)."""
        k = i - 1 if side < 0 else i
        lay = self.layers[k]
        s = self.faces[i] - 0.5 * (self.faces[k] + self.faces[k + 1])
        f, df = lay.basis(s)
        return float(f @ self.coef[k]), float(-lay.sigma * (df @ self.coef[k]) + lay.source)

    def accumulated(self, i):
        """Integrated density chi int phi dy of layer i."""
        lay = self.layers[i]; h = 0.5 * lay.thickness
        A, B = self.coef[i]
        if lay.conserved:
            return lay.chi * 2 * h * A
        return lay.chi * 2 * lay.length * np.sinh(h / lay.length) * A


def solve_stack(layers, interfaces=None, bottom=0.0, top=0.0):
    """
    Drift-diffusion across a stack of layers (module text).  layers: list of Layer from bottom (y = 0) to top.
    interfaces: list of len(layers) - 1 interface conductances (np.inf: transparent, phi continuous); default all inf.
    bottom, top: conductance of the outer faces to a reservoir at phi = 0 (0: open surface, inf: phi = 0).
    When every layer conserves its density and both faces are open, phi is fixed up to a constant: the total
    accumulated density is set to zero (neutrality).  Returns StackProfile.
    """
    layers = list(layers); L = len(layers)
    interfaces = [INF] * (L - 1) if interfaces is None else list(interfaces)
    if len(interfaces) != L - 1:
        raise ValueError("solve_stack: give len(layers) - 1 interface conductances")
    faces = np.concatenate([[0.0], np.cumsum([lay.thickness for lay in layers])])
    rows, rhs = [], []

    def at(i, y):
        lay = layers[i]
        f, df = lay.basis(y - 0.5 * (faces[i] + faces[i + 1]))
        return f, -lay.sigma * df, lay.source          # phi coefficients, current coefficients, current constant

    def outer(i, y, n, G):
        f, jc, j0 = at(i, y)
        row = np.zeros(2 * L)
        if np.isinf(G):
            row[2 * i:2 * i + 2] = f; rows.append(row); rhs.append(0.0)
        else:                                          # n (jc . c + j0) - G f . c = 0
            row[2 * i:2 * i + 2] = n * jc - G * f; rows.append(row); rhs.append(-n * j0)

    outer(0, faces[0], -1.0, bottom)
    for i, G in enumerate(interfaces):
        y = faces[i + 1]
        f1, j1, s1 = at(i, y); f2, j2, s2 = at(i + 1, y)
        row = np.zeros(2 * L); row[2 * i:2 * i + 2] = j1; row[2 * i + 2:2 * i + 4] = -j2
        rows.append(row); rhs.append(s2 - s1)                                       # j_i = j_{i+1}
        row = np.zeros(2 * L)
        if np.isinf(G):
            row[2 * i:2 * i + 2] = f1; row[2 * i + 2:2 * i + 4] = -f2; rows.append(row); rhs.append(0.0)
        else:                                                                       # j_i = G (phi_i - phi_{i+1})
            row[2 * i:2 * i + 2] = j1 - G * f1; row[2 * i + 2:2 * i + 4] = G * f2; rows.append(row); rhs.append(-s1)
    outer(L - 1, faces[-1], 1.0, top)
    M, b = np.array(rows), np.array(rhs)
    floating = all(lay.conserved for lay in layers) and bottom == 0 and top == 0
    if floating:
        row = np.zeros(2 * L)
        for i, lay in enumerate(layers):
            row[2 * i] = lay.chi * lay.thickness       # int phi over a conserved layer = A * thickness
        M = np.vstack([M, row]); b = np.append(b, 0.0)
    # equilibrate rows and columns (layers with very different conductances, SI units)
    dr = 1.0 / np.maximum(np.max(np.abs(M), axis=1), 1e-300)
    dc = 1.0 / np.maximum(np.max(np.abs(M * dr[:, None]), axis=0), 1e-300)
    Ms = (M * dr[:, None]) * dc[None, :]
    x = np.linalg.lstsq(Ms, b * dr, rcond=None)[0] if floating else np.linalg.solve(Ms, b * dr)
    coef = x * dc
    return StackProfile(layers, faces, coef.reshape(L, 2))


# ====================================================================== closed forms
def open_bar_profile(source, sigma, length, width, y):
    """phi(y) of a bar of width W with open faces at y = +-W/2 and a uniform source current:
    (j_src lambda/sigma) sinh(y/lambda)/cosh(W/2lambda); lambda = inf gives the Hall profile j_src y / sigma."""
    y = np.asarray(y, float)
    if not np.isfinite(length):
        return source * y / sigma
    return source * length / sigma * np.sinh(y / length) / np.cosh(0.5 * width / length)


def open_bar_edge(source, sigma, length, width):
    """phi(W/2) = (j_src lambda/sigma) tanh(W/2lambda) (Zhang 2000; Zhang and Cheng 2021, Eq. 8)."""
    if not np.isfinite(length):
        return source * 0.5 * width / sigma
    return source * length / sigma * np.tanh(0.5 * width / length)


def smr_closed_form(theta, length, thickness, sigma_c, G_r):
    """Spin Hall magnetoresistance Delta rho_1 / rho of a film (Chen et al., PRB 87, 144411 (2013), Eq. 9, real
    spin-mixing conductance G_r in S/m^2; sigma_c the charge conductivity)."""
    lam, d = length, thickness
    return theta ** 2 * (lam / d) * 2 * lam * G_r * np.tanh(0.5 * d / lam) ** 2 / \
        (sigma_c + 2 * lam * G_r / np.tanh(d / lam))


def spin_hall_magnetoresistance(theta, length, thickness, sigma_c, G_r, n=4001):
    """The same from the drift-diffusion solver: a film 0 < z < d, spin channel conductivity sigma_c/2, source
    theta j_c (j_c = 1), spin sink G_r at z = 0, open top face.  The diffusive spin current j_s - theta j_c flows back
    into a charge current theta (j_s - theta j_c) by the inverse spin Hall effect; its G_r-dependent part, averaged
    over the thickness, is -Delta rho_1/rho.  Returns (Delta rho_1/rho, profile with the sink)."""
    film = Layer(thickness, 0.5 * sigma_c, length, theta)
    z = np.linspace(0.0, thickness, n)
    trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(z)))
    mean_back = lambda prof: theta * trap(prof.current(z) - theta) / thickness
    with_sink = solve_stack([film], bottom=G_r, top=0.0)
    free = solve_stack([film], bottom=0.0, top=0.0)
    return float(mean_back(with_sink) - mean_back(free)), with_sink


# ====================================================================== coupled channels, one layer
@dataclass
class CoupledProfile:
    """Solution of solve_coupled on -W/2 < y < W/2: phi(y) (n, ...), current(y), the lengths lambda_k."""
    sigma: np.ndarray
    source: np.ndarray
    V: np.ndarray
    lengths: np.ndarray
    A: np.ndarray
    B: np.ndarray

    def _psi(self, y, deriv=False):
        y = np.atleast_1d(np.asarray(y, float))
        out = np.zeros((len(self.lengths), len(y)))
        for k, lam in enumerate(self.lengths):
            if np.isfinite(lam):
                c, s = np.cosh(y / lam), np.sinh(y / lam)
                out[k] = (self.A[k] * s + self.B[k] * c) / lam if deriv else self.A[k] * c + self.B[k] * s
            else:
                out[k] = self.B[k] + 0 * y if deriv else self.A[k] + self.B[k] * y
        return out

    def phi(self, y):
        return self.V @ self._psi(y)

    def current(self, y):
        return -self.sigma @ (self.V @ self._psi(y, True)) + self.source[:, None]


def solve_coupled(sigma, relax, source, width, bottom=None, top=None):
    """
    Coupled drift-diffusion of n potentials across a layer -W/2 < y < W/2 (module text):
        j = -sigma phi' + source,   d_y j = -relax phi,   n_face . j = G phi at the faces.
    sigma, relax: (n, n); source: (n,); bottom, top: (n, n) conductance matrices (None: open faces).
    Returns CoupledProfile; profile.lengths are the relaxation lengths of the eigenmodes of sigma^-1 relax.
    """
    S = np.atleast_2d(np.asarray(sigma, float)); R = np.atleast_2d(np.asarray(relax, float))
    src = np.atleast_1d(np.asarray(source, float)); n = len(src)
    k2, V = np.linalg.eig(np.linalg.solve(S, R))
    if np.max(np.abs(np.imag(k2))) > 1e-9 * max(1.0, np.max(np.abs(k2))):
        raise ValueError("solve_coupled: sigma^-1 relax has complex eigenvalues (not a thermodynamic pair)")
    k2, V = np.real(k2), np.real(V)
    if np.any(k2 < -1e-12 * np.max(np.abs(k2))):
        raise ValueError("solve_coupled: negative relaxation eigenvalue")
    lengths = np.array([1.0 / np.sqrt(x) if x > 1e-14 * max(1.0, np.max(k2)) else INF for x in k2])
    Gb = np.zeros((n, n)) if bottom is None else np.atleast_2d(np.asarray(bottom, float))
    Gt = np.zeros((n, n)) if top is None else np.atleast_2d(np.asarray(top, float))
    h = 0.5 * width

    def basis(y):              # psi and psi' per unit (A_k, B_k): matrices (n, 2n)
        P = np.zeros((n, 2 * n)); D = np.zeros((n, 2 * n))
        for k, lam in enumerate(lengths):
            if np.isfinite(lam):
                c, s = np.cosh(y / lam), np.sinh(y / lam)
                P[k, k], P[k, n + k] = c, s; D[k, k], D[k, n + k] = s / lam, c / lam
            else:
                P[k, k], P[k, n + k] = 1.0, y; D[k, n + k] = 1.0
        return V @ P, V @ D

    rows, rhs = [], []
    for y, nrm, G in ((-h, -1.0, Gb), (h, 1.0, Gt)):
        P, D = basis(y)
        rows.append(nrm * (-S @ D) - G @ P); rhs.append(-nrm * src)            # n (-S phi' + src) = G phi
    c = np.linalg.solve(np.vstack(rows), np.concatenate(rhs))
    return CoupledProfile(S, src, V, lengths, c[:n], c[n:])


# ====================================================================== coefficients from the engine
def _band_data(g, T):
    """q_n (spin charge in units of -hbar z: -(T^-1 Q T)_nn, as responses._band_charges), L_n, n(1+n)/T, v_x, v_y."""
    L = g.L
    q = -np.real(np.diagonal(g.to_qp(np.broadcast_to(g.Q, g.K.shape).astype(complex)), axis1=-2, axis2=-1)) \
        if g.has_spin else None                     # spin in units of -hbar z, as engines.responses
    e = np.abs(L)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        n = 1.0 / np.expm1(e / T)
    n = np.nan_to_num(n, nan=0.0, posinf=0.0)
    w1 = n * (1 + n) / T
    v = [np.real(np.diagonal(g.to_qp(g.V[a]), axis1=-2, axis2=-1)) for a in (0, 1)]
    return q, L, w1, v


@dataclass
class BulkChannels:
    """Drift-diffusion coefficients per unit area (code units) of the potentials `names` (e.g. ('mu', 'T')),
    along the direction `axis`: chi[O, P] and sigma[O, P] (= tau Boltzmann sums), the momentum relaxation time tau,
    and the response to the bath gradient, j_src = gradient_source * d_yT (= -sigma[:, T])."""
    names: tuple
    chi: np.ndarray
    sigma: np.ndarray
    tau: float
    gradient_source: np.ndarray

    def relax(self, tau_s=None):
        """Relaxation matrix chi / tau_s (default: the momentum relaxation time, as in the kinetic ribbon)."""
        return self.chi / (self.tau if tau_s is None else tau_s)

    def lengths(self, tau_s=None):
        """Relaxation lengths of the coupled modes."""
        k2 = np.real(np.linalg.eigvals(np.linalg.solve(self.sigma, self.relax(tau_s))))
        return np.sort(1.0 / np.sqrt(k2))


def bulk_channels(g, T, tau, axis=1, potentials=("mu", "T")):
    """
    Boltzmann drift-diffusion coefficients (module text) on a kinetic.QKTGrid at temperature T and momentum
    relaxation time tau (code units), for the potentials 'mu' (magnon / spin chemical potential, density = spin in
    the engine convention) and/or 'T' (temperature, density = energy).  Per unit area.  Returns BulkChannels.
    """
    q, L, w1, v = _band_data(g, T)
    dN = {"mu": None if q is None else q * w1, "T": L * w1 / T}
    dens = {"mu": q, "T": L}
    for p in potentials:
        if dN[p] is None:
            raise ValueError("bulk_channels: the model has no conserved spin (potential 'mu')")
    S = lambda X: float(np.sum(X)) * g.meas * g.nambu
    n = len(potentials)
    chi = np.zeros((n, n)); sig = np.zeros((n, n))
    for i, O in enumerate(potentials):
        for k, P in enumerate(potentials):
            chi[i, k] = S(dens[O] * dN[P])
            sig[i, k] = tau * S(dens[O] * v[axis] ** 2 * dN[P])
    gsrc = np.array([-tau * S(dens[O] * v[axis] ** 2 * dN["T"]) for O in potentials])
    return BulkChannels(tuple(potentials), chi, sig, float(tau), gsrc)


def spin_lifetime(g, T, rates):
    """Relaxation time of the magnon spin accumulation (the mu mode) from mode rates 1/tau_n(k) on the grid (e.g.
    lifetimes.gilbert_rates(g, alpha)): 1/tau_s = sum q^2 n(1+n) / tau_n / sum q^2 n(1+n)."""
    q, _, w1, _ = _band_data(g, T)
    wt = q ** 2 * w1
    return float(np.sum(wt) / np.sum(wt * np.asarray(rates, float)))


def orbital_channel(g, T, tau, axis=1):
    """
    Magnon orbital angular momentum L^z (wave-packet self-rotation, analysis.orbital_moments; Go, An, Lee and Kim,
    Nano Lett. 24, 5968 (2024)) as a drift-diffusion channel along `axis`, per unit area:
        orbital potential mu_L: dN_n = n(1+n)/T L_n mu_L,
        chi_L = sum L_n^2 n(1+n)/T,   sigma_L = tau sum L_n^2 v^2 n(1+n)/T,
        orbital Seebeck source  j^L = -tau sum L_n v^2 eps_n n(1+n)/T^2 d_yT  (eps_n = L_n, the signed energy).
    Returns dict(chi, sigma, gradient_source).  The orbital relaxation time tau_L is an input of the
    drift-diffusion (lambda_L = sqrt(sigma_L tau_L / chi_L)).
    """
    from ..analysis.tools import orbital_moments
    _, L, w1, v = _band_data(g, T)
    Lz = np.real(orbital_moments(g))
    S = lambda X: float(np.sum(X)) * g.meas * g.nambu
    return dict(chi=S(Lz ** 2 * w1), sigma=tau * S(Lz ** 2 * v[axis] ** 2 * w1),
                gradient_source=-tau * S(Lz * v[axis] ** 2 * L * w1 / T))


# ====================================================================== kinetic ribbon (microscopic check)
def ribbon_accumulation(rib, T, tau, Nkx=120):
    """
    Kinetic ribbon (geometries.realspace.Ribbon, relaxation to the local equilibrium at rate 1/tau) with the linear
    profile T = T0 + g y: at order g, per row and per area (code units), for the spin (-Q, Q = eta S^z: units of
    -hbar z as in engines.responses) and the energy (K):
        density deviation from the local equilibrium   delta rho = rho - rho_loc,
        current across the ribbon j_y (symmetrized vertex (1/2){O, D_yK}, D_yK = eta i[H, y]),
    Returns yrow (Ny,) and dict {'spin': (drho, jy), 'heat': (drho, jy)}.  The deviation decays into the interior,
    where the response is the bulk current j_y = -sigma_yy g; continuity of the kinetic equation gives the exact
    sum rule  sum over the upper half of drho dy = tau j_y(0).
    """
    from ..geometries.realspace import occupations, local_eq
    from .collisions import pair_den
    from .diagonalize import colpa
    yc = rib.r[:, 1] - rib.y0
    Lx = rib.lat.a1[0]; d, Ny, eta = rib.d, rib.Ny, rib.eta
    dy = rib.r[None, :, 1] - rib.r[:, None, 1]
    Qv = np.tile(rib.Q1, Ny) if rib.Q1 is not None else None
    out = {k: [np.zeros(rib.M), np.zeros(rib.M)] for k in ("spin", "heat")}
    for kx in (np.arange(Nkx) + 0.5) / Nkx * 2 * np.pi / Lx:
        H, _ = rib.H(kx)
        L, Tm, Ti = colpa(H, eta)
        P = Ti @ (yc[:, None] * Tm)
        F1 = local_eq(P, *occupations(L, T))[1]
        den = pair_den(L, tau)
        dN = Tm @ (F1 * (1.0 / den - 1.0)) @ Ti                       # N1 - N1_loc
        N1 = Tm @ (F1 / den) @ Ti
        K = eta[:, None] * H; dKy = eta[:, None] * (1j * dy * H)
        Jh = 0.5 * (K @ dKy + dKy @ K)
        out["heat"][0] += np.real(np.diag(0.5 * (K @ dN + dN @ K)))
        out["heat"][1] += np.real(np.einsum("ij,ji->i", Jh, N1))
        if Qv is not None:                                             # spin in units of -hbar z: -Q
            Js = 0.5 * (Qv[:, None] * dKy + dKy * Qv[None, :])
            out["spin"][0] -= np.real(Qv * np.diag(dN))
            out["spin"][1] -= np.real(np.einsum("ij,ji->i", Js, N1))
    norm = rib.nambu / (Nkx * Lx * rib.lat.a2[1])
    yrow = yc.reshape(Ny, d).mean(-1)
    res = {}
    for k, (rho, j) in out.items():
        if k == "spin" and Qv is None:
            continue
        res[k] = ((rho * norm).reshape(Ny, d).sum(-1), (j * norm).reshape(Ny, d).sum(-1))
    return yrow, res


def ribbon_prediction(bulk, width, y, tau_s=None, source=None):
    """Drift-diffusion prediction for ribbon_accumulation: open faces at +-width/2, source = bulk gradient current
    per unit g (default the Boltzmann one, bulk.gradient_source; give the exact bulk current, e.g. from
    analysis.gradient_expansion, to include the interband part at small tau).  Returns the density deviations
    chi phi(y), shape (n, len(y)), and the CoupledProfile."""
    src = bulk.gradient_source if source is None else np.asarray(source, float)
    prof = solve_coupled(bulk.sigma, bulk.relax(tau_s), src, width)
    return bulk.chi @ prof.phi(y), prof


# ====================================================================== second-order tensors, ribbons, cuts
def ribbon_component(kappa, theta):
    """e_c n_a n_b kappa[c, a, b] with e = (cos theta, sin theta) (ribbon axis, current) and n = (-sin, cos) (the
    gradient across the ribbon); theta in degrees."""
    t = np.radians(theta)
    e = np.array([np.cos(t), np.sin(t)]); nv = np.array([-np.sin(t), np.cos(t)])
    return float(np.einsum("c,a,b,cab->", e, nv, nv, np.asarray(kappa, float)))


def symmetric_part(kappa):
    """Totally symmetric part S_cab of kappa[c, a, b]: the only part that deposits heat (-div j = -S d_c d_a d_b),
    measurable without edges (local heater, thermal grating)."""
    import itertools
    k = np.asarray(kappa, float); S = np.zeros((2, 2, 2))
    for c, a, b in itertools.product(range(2), repeat=3):
        S[c, a, b] = np.mean([k[p] for p in itertools.permutations((c, a, b))])
    return S


def delta(kappa):
    """Delta = kappa_x;yy - kappa_y;xy (the part that is not totally symmetric; with the mirror M_y it fixes the
    whole remainder kappa - S: R_x;yy = 2 Delta/3, R_y;xy = -Delta/3, R_x;xx = 0)."""
    k = np.asarray(kappa, float)
    return float(k[0, 1, 1] - k[1, 0, 1])


def delta_from_ribbon(value, theta, S):
    """Delta from one ribbon coefficient f(theta) and the symmetric part S, assuming the mirror M_y (only x;xx,
    x;yy, y;xy nonzero, so that kappa = S + R(Delta), see delta): solves f(theta) = ribbon_component(S + R(Delta),
    theta) = ribbon_component(S, theta) + (2/3) Delta cos(theta) for Delta."""
    unit = np.zeros((2, 2, 2)); unit[0, 1, 1] = 2.0 / 3.0; unit[1, 0, 1] = unit[1, 1, 0] = -1.0 / 3.0
    slope = ribbon_component(unit, theta)
    if abs(slope) < 1e-12:
        raise ValueError(f"delta_from_ribbon: a ribbon at {theta} degrees does not see Delta")
    return (value - ribbon_component(S, theta)) / slope


def rotated_config(cfg, along=(1, 0), partner=(0, 1)):
    """
    The same crystal in a rotated frame: the lattice vector along = n1 a1 + n2 a2 becomes the new a1 (along x, as
    ribbons and flakes need) and partner = m1 a1 + m2 a2 the new a2 (|det| = 1).  Sites, `direction` of the
    interactions and in-plane field / anisotropy axes are rotated; out-of-plane quantities (z spins, out-of-plane
    DMI, z fields) are unchanged.  Returns (new cfg, rotation angle in degrees).
    """
    lat = cfg["lattice"]
    a1, a2 = np.asarray(lat["a1"], float), np.asarray(lat["a2"], float)
    n1, n2 = along; m1, m2 = partner
    if abs(n1 * m2 - n2 * m1) != 1:
        raise ValueError("rotated_config: along and partner must form a primitive basis (|det| = 1)")
    v1 = n1 * a1 + n2 * a2; v2 = m1 * a1 + m2 * a2
    ang = -np.arctan2(v1[1], v1[0])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    new = copy.deepcopy(cfg)
    b1, b2 = R @ v1, R @ v2
    if b2[1] < 0:
        b2 = -b2
    new["lattice"]["a1"] = [float(b1[0]), 0.0]
    new["lattice"]["a2"] = [float(x) for x in b2]
    new["lattice"]["sites"] = [[float(x) for x in R @ np.asarray(s, float)] for s in lat["sites"]]
    for it in new.get("interaction", []):
        if "direction" in it:
            it["direction"] = [float(x) for x in R @ np.asarray(it["direction"], float)[:2]]
    return new, float(np.degrees(-ang))
