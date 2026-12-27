"""
Partner species built on the lattice of a magnet, for the interspecies collisions of the input file ([collisions];
engines/interspecies.py, models/vertices.py):

  * sd_electrons: electrons with spin on the magnetic sites (orbitals 2i = up, 2i + 1 = down of site i), hopping -t on
    the bonds of a neighbour shell, chemical potential mu, and the mean-field s-d splitting -J_sd S_i^z s^z of the
    local moments; with the s-d spin-flip vertex (vertices.sd_exchange).
  * lattice_phonons: in-plane phonons of the magnet's sites, springs k_L (along the bond) and k_T (across it) on a
    neighbour shell (phonons.build_phonons); striction_vertex: the exchange-striction vertex on the same bonds
    (vertices.exchange_striction).

Only the construction is here; the physics of the vertices is documented in models/vertices.py.
"""
import numpy as np

from .lattice import Lattice
from .quadratic import build_quadratic
from .phonons import build_phonons, spring_block
from . import vertices as V


def _half_shell(lat, shell):
    """Bonds (i, j, n1, n2, d) of a neighbour shell, each physical bond once."""
    out = []
    for i, j, n1, n2, d in lat.shell(int(shell)):
        if i < j or (i == j and (n1 > 0 or (n1 == 0 and n2 > 0))):
            out.append((i, j, n1, n2, d))
    if not out:
        raise ValueError(f"no bonds in neighbour shell {shell}")
    return out


def sd_electrons(mag, t=1.0, mu=0.0, J_sd=0.0, S=1.0, shell=1):
    """Electrons on the magnet's sites coupled by the s-d exchange -J_sd S_i . s_i.
    mag: collinear magnon model with number-conserving magnons (ferromagnet) or in the BdG basis (antiferromagnet:
    vertices.nambu_doubled of the reduced (a, b^dag) model, or [model] bdg = true); the same model must be the
    exchanged boson of the collision engine.
    Returns (electron model, resolve, vertex): resolve = diag(s^z) separates the spin-degenerate bands (band 0 = up
    at every k when the splitting is small), vertex = vertices.sd_exchange on every magnetic site."""
    lat = mag.lattice
    n = lat.n
    q = np.real(np.diag(mag.species.charges["spin"]))[:n]             # -1: moment along +z (BdG: first n entries)
    lat2 = Lattice(lat.a1, lat.a2, np.repeat(np.asarray(lat.sites, float), 2, axis=0))
    onsite = []
    for i in range(n):
        s = 1.0 if q[i] < 0 else -1.0                                   # S^z = +S (q = -1) or -S
        onsite += [(2 * i, -s * J_sd * S / 2), (2 * i + 1, s * J_sd * S / 2)]
    hops = [(2 * i + o, 2 * j + o, n1, n2, -t) for (i, j, n1, n2, _) in _half_shell(lat, shell) for o in (0, 1)]
    sz = np.tile([0.5, -0.5], n)
    el = build_quadratic(lat2, onsite=onsite, hoppings=hops, charges={"charge": -np.ones(2 * n), "sz": sz},
                         statistics="fermi", mu=mu, name="electrons")
    vertex = V.sd_exchange(el, mag, J_sd, S, pairs=[(2 * i, 2 * i + 1, i) for i in range(n)])
    return el, np.diag(sz), vertex


def lattice_phonons(mag, k_L=0.0, k_T=0.0, mass=1.0, shell=1):
    """In-plane phonons (displacements x, y) of the magnet's sites with central (k_L) and transverse (k_T) springs on
    a neighbour shell; every bond from both ends, as build_phonons expects."""
    if not (k_L or k_T):
        raise ValueError("phonons: give k_L and/or k_T")
    lat = mag.lattice
    blocks = [(i, j, n1, n2, spring_block(d, kL=k_L, kT=k_T)) for (i, j, n1, n2, d) in lat.shell(int(shell))]
    return build_phonons(lat, [mass] * lat.n, blocks, directions="xy", name="phonons")


def striction_vertex(mag, ph, dJ, S, shell=1):
    """Exchange-striction magnon-phonon vertex dJ/dr on the bonds of a neighbour shell (each bond once)."""
    bonds = [(i, j, n1, n2) for (i, j, n1, n2, _) in _half_shell(mag.lattice, shell)]
    return V.exchange_striction(mag, ph, dJ, S, bonds)
