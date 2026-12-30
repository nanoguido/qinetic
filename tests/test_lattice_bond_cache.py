"""The bond-table cache of models.lattice: all_bonds / shell_distances / shell equal (bitwise) the uncached loop, the
cache is shared by lattices of the same geometry, and callers cannot corrupt it."""
import numpy as np

from qinetic.models import lattice as LA
from qinetic.models.lattice import Lattice, preset


def reference_bonds(lat, nmax=4):
    """The loop of all_bonds before the cache (bond_vector, then the norm)."""
    out = []
    for i in range(lat.n):
        for j in range(lat.n):
            for n1 in range(-nmax, nmax + 1):
                for n2 in range(-nmax, nmax + 1):
                    if i == j and n1 == 0 and n2 == 0:
                        continue
                    d = lat.bond_vector(i, j, n1, n2)
                    out.append((i, j, n1, n2, d, float(np.linalg.norm(d))))
    return out


def reference_distances(lat, nshell, tol=1e-6, nmax=4):
    shells = []
    for d in sorted(b[5] for b in reference_bonds(lat, nmax)):
        if not shells or d - shells[-1] > tol:
            shells.append(d)
        if len(shells) == nshell:
            break
    return shells


def reference_shell(lat, k, tol=1e-6, nmax=4):
    dk = reference_distances(lat, k, tol, nmax)[k - 1]
    return [b[:5] for b in reference_bonds(lat, nmax) if abs(b[5] - dk) < tol]


def same(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x[:4] == y[:4]
        assert np.array_equal(x[4], y[4]) and x[4].dtype == y[4].dtype
        if len(x) > 5:
            assert x[5] == y[5]                                     # bitwise: same operations


def test_bitwise_equal_to_the_loop():
    LA.clear_bond_cache()
    lats = [preset(n) for n in LA.PRESETS] + [preset("honeycomb", a=1.37),
                                              Lattice([1.0, 0.1], [0.3, 0.9], [[0.0, 0.0], [0.11, 0.42]])]
    for lat in lats:
        for nmax in (2, 4):
            same(lat.all_bonds(nmax), reference_bonds(lat, nmax))
            same(lat.all_bonds(nmax), reference_bonds(lat, nmax))         # second call: from the cache
        for k in (1, 2, 3):
            same(lat.shell(k), reference_shell(lat, k))
        assert lat.shell_distances(4) == reference_distances(lat, 4)


def test_shared_between_equal_lattices():
    LA.clear_bond_cache()
    a, b = preset("kagome"), preset("kagome")
    a.all_bonds()
    n = len(LA._BOND_CACHE)
    b.all_bonds()
    b.shell(2)
    assert len(LA._BOND_CACHE) == n == 1


def test_callers_cannot_corrupt_the_cache():
    LA.clear_bond_cache()
    lat = preset("honeycomb")
    first = lat.all_bonds()
    first[0][4][:] = 99.0                                            # mutate a returned bond vector
    first.clear()                                                    # and the returned list
    sh = lat.shell(1)
    sh[0][4][0] = -5.0
    same(lat.all_bonds(), reference_bonds(lat))
    same(lat.shell(1), reference_shell(lat, 1))
    assert all(not d.flags.writeable for *_, d, _ in LA._BOND_CACHE[next(iter(LA._BOND_CACHE))])


def test_lattice_changed_in_place_gets_new_bonds():
    LA.clear_bond_cache()
    lat = preset("square")
    old = lat.all_bonds()
    lat.a1 = np.array([1.5, 0.0])                                     # strain applied to the same object
    new = lat.all_bonds()
    same(new, reference_bonds(lat))
    assert not np.array_equal(old[0][4], new[0][4])                  # (0, 0, -4, -4): d = -4 a1 - 4 a2


def test_cache_is_bounded():
    LA.clear_bond_cache()
    for i in range(LA._BOND_CACHE_SIZE + 10):
        preset("square", a=1.0 + 1e-3 * i).all_bonds(1)
    assert len(LA._BOND_CACHE) == LA._BOND_CACHE_SIZE
