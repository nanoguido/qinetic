"""qinetic.parallel: worker count, contiguous splits, pmap equal to the serial loop (order, values, shared arrays)."""
import os

import numpy as np
import pytest

from qinetic import parallel


def test_split_covers_range_contiguously():
    for n in (0, 1, 7, 10, 101):
        for parts in (1, 2, 3, 4, 12):
            sl = [parallel.split(n, parts, p) for p in range(parts)]
            assert sl[0].start == 0 and sl[-1].stop == n
            for a, b in zip(sl[:-1], sl[1:]):
                assert a.stop == b.start
            sizes = [s.stop - s.start for s in sl]
            assert max(sizes) - min(sizes) <= 1
            assert sizes == [len(c) for c in np.array_split(np.arange(n), parts)]
    with pytest.raises(ValueError):
        parallel.split(10, 3, 3)


def test_workers_from_environment(monkeypatch):
    monkeypatch.delenv("QKT_WORKERS", raising=False)
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    assert parallel.workers() == 1
    assert parallel.workers(3) == 3
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "12")
    assert parallel.workers() == 12
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw0")
    assert parallel.workers() == 1                       # test processes already fill the node
    monkeypatch.setenv("QKT_WORKERS", "5")
    assert parallel.workers() == 5                       # explicit request wins


def _row(i):
    rng = np.random.default_rng(i)
    a = rng.standard_normal((40, 40))
    return np.linalg.eigvalsh(a + a.T) @ np.cos(np.arange(40) * i)


def test_pmap_equals_serial_bitwise():
    items = list(range(23))
    serial = parallel.pmap(_row, items, workers=1)
    for w, c in ((4, None), (4, 1), (3, 5)):
        par = parallel.pmap(_row, items, workers=w, chunksize=c)
        assert len(par) == len(serial)
        for a, b in zip(serial, par):
            assert a == b
    assert sorted(parallel.pmap(_row, items, workers=4, ordered=False)) == sorted(serial)


def test_pmap_closure_and_shared_arrays():
    big = np.arange(200000, dtype=float).reshape(1000, 200)
    w = np.linspace(0, 1, 200)
    blocks = [parallel.split(1000, 7, p) for p in range(7)]

    def rows(sl, sh):
        return sh["M"][sl] @ sh["w"]

    ser = np.concatenate(parallel.pmap(rows, blocks, workers=1, shared={"M": big, "w": w}))
    par = np.concatenate(parallel.pmap(rows, blocks, workers=4, shared={"M": big, "w": w}))
    np.testing.assert_array_equal(par, ser)                       # same slices: bitwise
    np.testing.assert_allclose(ser, big @ w, rtol=1e-14)          # BLAS blocking of the full product differs
    out = np.concatenate(parallel.pmap(lambda sl: big[sl].sum(axis=1), blocks, workers=4))
    np.testing.assert_array_equal(out, big.sum(axis=1))


def _nested(i):
    return parallel.workers(), os.getpid()


def test_no_nested_pools_and_errors_propagate():
    res = parallel.pmap(_nested, range(8), workers=4)
    if parallel._has_fork():
        assert all(w == 1 for w, _ in res)
        assert len({p for _, p in res} - {os.getpid()}) >= 1

    def bad(x):
        if x == 3:
            raise RuntimeError("boom")
        return x
    with pytest.raises(RuntimeError):
        parallel.pmap(bad, range(6), workers=3)


def test_serial_fallbacks():
    assert parallel.pmap(lambda x: 2 * x, [], workers=4) == []
    assert parallel.pmap(lambda x: 2 * x, [5], workers=4) == [10]
    assert parallel.pmap(lambda x, s: x + s["a"], [1, 2], workers=1, shared={"a": 1}) == [2, 3]


def test_blas_threads_context_restores_environment():
    old = os.environ.get("OMP_NUM_THREADS")
    with parallel.blas_threads(1) as n:
        assert n == 1 and os.environ["OMP_NUM_THREADS"] == "1"
        a = np.ones((50, 50))
        assert float((a @ a)[0, 0]) == 50.0
    assert os.environ.get("OMP_NUM_THREADS") == old
