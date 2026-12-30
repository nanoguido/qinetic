"""
Matter Majoranas of Kitaev's honeycomb model in the flux-free sector (A. Kitaev, Ann. Phys. 321, 2 (2006), Secs. 4,
5 and 9).

    H = -sum_<jk>_alpha J_alpha s^alpha_j s^alpha_k  -  kappa sum_<<jkl>> s^x_j s^y_k s^z_l

With s^alpha = i b^alpha c the bond operators u_jk = i b_j b_k are static; in the ground-state (flux-free) sector one
may take u_jk = +1 for j in A, k in B.  The matter Majoranas c (c^2 = 1) are then free fermions,

    H = (i/4) sum_jk A_jk c_j c_k,     A_jk = 2 J_alpha u_jk (nearest neighbours) + 2 kappa u u (second neighbours),

(Kitaev Secs. 4, 5).  With c_k = sum_j e^{-ik.r_j} c_j / sqrt(2N) (c_{-k} = c_k^dag) H = (1/2) sum_k Psi_k^dag
h(k) Psi_k over the whole Brillouin zone, Psi_k = (c_{k,A}, c_{k,B}), and

    h(k) = [[ Delta(k),     i f(k) ],
            [ -i f(k)^*,  -Delta(k) ]],   f(k) = 2 (J_z + J_x e^{ik.a_x} + J_y e^{ik.a_y}),
    Delta(k) = 4 kappa [ sin(k.a1) - sin(k.a2) + sin(k.(a2 - a1)) ]

in the lattice gauge (no basis positions in the phases).  Here a1 = (sqrt3, 0), a2 = (sqrt3/2, 3/2) (nearest-neighbour
distance 1), site B at (0, -1); the z bond joins A and B in the same cell, the x and y bonds the B atoms of the cells
-a1 + a2 and a2.  The spectrum is +-eps(k), eps = sqrt(|f|^2 + Delta^2); a quasiparticle of momentum k costs eps(k).
For kappa = 0 and isotropic J it is gapless at the corners K, K' of the zone (f = 0 there, the Dirac points of
graphene); kappa opens the gap |Delta(K)| = 6 sqrt3 |kappa| and the lower band acquires a Chern number
nu = +-1 (Sec. 9; Kitaev: nu = sgn(kappa)).  In a field h, kappa ~ h_x h_y h_z / Delta_v^2, Delta_v the
vison (flux) gap.

Majorana counting.  A Majorana is half a complex fermion: the QuadraticModel carries h(k) as a fermion model with
species weight nambu = 1/2 (as a Bogoliubov-de Gennes superconductor in models.quadratic), mu = 0, so that every sum
over k and both bands of h counts each physical mode once.  The thermal Hall conductivity of a band with Chern number
nu then has the low-temperature plateau

    kappa_xy / T = (nu / 2) (pi / 6) k_B^2 / hbar      (per layer; Kitaev Sec. 9, "chiral central charge c = nu/2"),

half the value of an integer quantum Hall edge.

What this model does not contain: thermally excited fluxes (visons, gap Delta_v; they proliferate above
T* ~ 0.012 J in the units of J. Nasu, J. Yoshitake and Y. Motome, PRL 119, 127204 (2017), and wash out the plateau),
phonons and their own thermal Hall effect, interlayer coupling, the non-Kitaev terms of real materials (Gamma, J_3).
"""
import numpy as np

from .lattice import Lattice, preset
from .model import Species
from .quadratic import build_quadratic

__all__ = ["kitaev_majorana_model", "bloch_hamiltonian", "majorana_gap", "plateau", "kappa_xy_si",
           "K_POINT", "LAYER_SPACING_RUCL3"]

SQ3 = np.sqrt(3.0)
A1, A2 = np.array([SQ3, 0.0]), np.array([SQ3 / 2, 1.5])
K_POINT = np.array([4 * np.pi / (3 * SQ3), 0.0])          # K.a1 = 4 pi/3, K.a2 = 2 pi/3: f(K) = 0 for isotropic J
LAYER_SPACING_RUCL3 = 5.72e-10                              # m, the layer distance used by Kasahara et al. (2018)

# nearest-neighbour bonds A(0) -> B(R) as (n1, n2) cells: z, x, y
_NN = {"z": (0, 0), "x": (-1, 1), "y": (0, 1)}
# second-neighbour vectors m of Delta(k) = 4 kappa sum_m s_m sin(k.m) on sublattice A (B: opposite sign)
_NNN = [((1, 0), 1.0), ((0, 1), -1.0), ((-1, 1), 1.0)]


def _couplings(J):
    J = np.broadcast_to(np.asarray(J, float), (3,))
    return dict(x=float(J[0]), y=float(J[1]), z=float(J[2]))


def kitaev_majorana_model(J=1.0, kappa=0.0, lattice: Lattice = None, name="Kitaev honeycomb, matter Majoranas"):
    """QuadraticModel of h(k) (module text): fermions with nambu = 1/2 (Majorana counting), mu = 0.
    J: one value or (J_x, J_y, J_z); kappa: the three-spin term."""
    lat = lattice if lattice is not None else preset("honeycomb")
    Jd = _couplings(J)
    hop = [(0, 1, n1, n2, 2j * Jd[a]) for a, (n1, n2) in _NN.items()]             # i f(k): (A, B) element
    for (n1, n2), s in _NNN:                     # 4 kappa s sin(k.m) = -2i kappa s e^{ik.m} + h.c.
        hop.append((0, 0, n1, n2, -2j * kappa * s))
        hop.append((1, 1, n1, n2, 2j * kappa * s))
    m = build_quadratic(lat, hoppings=hop, statistics="fermi", name=name)
    m.species = Species("fermi", np.eye(2), {}, nambu=0.5, mu=0.0)
    m.extra.update(kitaev=dict(J=[Jd["x"], Jd["y"], Jd["z"]], kappa=float(kappa)), majorana=True)
    return m


def bloch_hamiltonian(k, J=1.0, kappa=0.0):
    """h(k) of the module text written out (k: (..., 2)); an independent route to the model's H(k)."""
    k = np.asarray(k, float)
    Jd = _couplings(J)
    ph = lambda n1, n2: np.exp(1j * (k @ (n1 * A1 + n2 * A2)))
    f = 2 * sum(Jd[a] * ph(*R) for a, R in _NN.items())
    D = 4 * kappa * sum(s * np.sin(k @ (n1 * A1 + n2 * A2)) for (n1, n2), s in _NNN)
    h = np.zeros(k.shape[:-1] + (2, 2), complex)
    h[..., 0, 0], h[..., 1, 1] = D, -D
    h[..., 0, 1], h[..., 1, 0] = 1j * f, np.conj(1j * f)
    return h


def majorana_gap(kappa):
    """Majorana gap at K for isotropic J and small kappa: |Delta(K)| = 6 sqrt3 |kappa| (Kitaev 2006, Sec. 9)."""
    return 6 * SQ3 * np.abs(kappa)


def plateau(chern):
    """kappa_xy / T of the Majoranas at T -> 0, units k_B^2/hbar per layer: (nu/2)(pi/6)."""
    return 0.5 * chern * np.pi / 6


def kappa_xy_si(kxy_over_T, layer_spacing=LAYER_SPACING_RUCL3):
    """Bulk kappa_xy / T in W/(K^2 m) of stacked layers: (kappa_xy/T per layer, units k_B^2/hbar) k_B^2 / (hbar d)."""
    from scipy.constants import hbar, k as kB
    return np.asarray(kxy_over_T) * kB ** 2 / (hbar * layer_spacing)
