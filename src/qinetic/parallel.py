"""
Process-level parallelism shared by every engine (k-point sums, rows of collision matrices, frequency or parameter
sweeps).  Pure standard library + numpy; threadpoolctl is used when installed.

    workers(default=None) -> int
        Number of worker processes: QKT_WORKERS, else SLURM_CPUS_PER_TASK, else `default` (None: 1, serial; the
        laptop default).  Inside a pmap worker, or inside a pytest-xdist worker without QKT_WORKERS, it is 1 (no
        nested pools, no oversubscription of a node already filled by the test processes).
    blas_threads(n)
        Context manager limiting the BLAS/OpenMP threads to n (threadpoolctl if available, else the OpenBLAS/MKL
        C entry points found in the loaded libraries, plus the environment variables for children not yet started).
    pmap(func, items, workers=None, chunksize=None, shared=None, ordered=True) -> list
        [func(x) for x in items] (or func(x, shared) when `shared`, a dict of numpy arrays, is given) on a process
        pool.  With the fork start method (Linux) func, items and shared are inherited by the workers and never
        pickled (closures and lambdas are fine; only the results travel back).  Without fork the arrays of `shared`
        are placed in multiprocessing.shared_memory and func/items must be picklable (otherwise: serial, with a
        warning).  Inside a pmap worker pmap is always serial (no nested pools).  BLAS runs single-threaded
        inside the workers.  workers <= 1 or fewer than two items: plain serial loop in this process.  The result
        list is in the order of `items` (ordered=False: in order of completion), so reductions done by the caller
        over it are deterministic and equal to the serial ones.
    split(n_items, n_parts, part) -> slice
        Contiguous slice number `part` of range(n_items) cut into n_parts nearly equal pieces (sizes differ by at
        most one, the larger ones first, as numpy.array_split): rows of row-sliceable kernels, Slurm array tasks.

Typical use in a kernel (rows of a matrix, each row independent):

    from qinetic import parallel
    blocks = [parallel.split(P, nb, i) for i in range(nb)]
    parts = parallel.pmap(lambda s: kernel_rows(s), blocks, workers=workers)
    K = np.concatenate(parts)          # same order, same numbers as the serial loop
"""

import contextlib
import ctypes
import math
import os
import sys

import numpy as np

__all__ = ["workers", "blas_threads", "pmap", "split"]

_BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")

_IN_WORKER = False          # True inside a pmap worker process
_JOB = {}                   # (func, items, shared) of the running pmap, inherited by forked workers


# ---------------------------------------------------------------------------------------------------- worker count
def _int_env(name):
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    try:
        return max(1, int(v.split("(")[0]))
    except ValueError:
        return None


def workers(default=None):
    """Worker processes for pmap: QKT_WORKERS, else SLURM_CPUS_PER_TASK, else default (None -> 1)."""
    if _IN_WORKER:
        return 1
    n = _int_env("QKT_WORKERS")
    if n is not None:
        return n
    if os.environ.get("PYTEST_XDIST_WORKER"):
        return 1
    n = _int_env("SLURM_CPUS_PER_TASK")
    if n is not None:
        return n
    return 1 if default is None else max(1, int(default))


def _resolve(w):
    if w is None:
        return workers()
    return max(1, int(w))


# ---------------------------------------------------------------------------------------------------- BLAS threads
def _blas_handles():
    """(get, set) ctypes functions of the OpenBLAS / MKL libraries already loaded in this process (Linux)."""
    found = []
    try:
        with open("/proc/self/maps") as f:
            paths = {line.split()[-1] for line in f if ".so" in line}
    except OSError:
        return found
    for p in sorted(paths):
        name = os.path.basename(p).lower()
        try:
            if "openblas" in name or "scipy_openblas" in name:
                lib = ctypes.CDLL(p)
                for prefix in ("scipy_", ""):
                    try:
                        g = getattr(lib, prefix + "openblas_get_num_threads")
                        s = getattr(lib, prefix + "openblas_set_num_threads")
                        g.restype = ctypes.c_int
                        found.append((g, s))
                        break
                    except AttributeError:
                        continue
            elif "mkl_rt" in name:
                lib = ctypes.CDLL(p)
                g, s = lib.MKL_Get_Max_Threads, lib.MKL_Set_Num_Threads
                g.restype = ctypes.c_int
                found.append((g, s))
        except OSError:
            continue
    return found


@contextlib.contextmanager
def blas_threads(n):
    """Limit the BLAS / OpenMP thread pools to n threads inside the block (restored at exit)."""
    n = max(1, int(n))
    old_env = {k: os.environ.get(k) for k in _BLAS_ENV}
    for k in _BLAS_ENV:
        os.environ[k] = str(n)
    limiter = None
    restore = []
    try:
        try:
            from threadpoolctl import threadpool_limits
            limiter = threadpool_limits(limits=n)
        except Exception:
            for g, s in _blas_handles():
                try:
                    restore.append((s, int(g())))
                    s(ctypes.c_int(n))
                except Exception:
                    pass
        yield n
    finally:
        if limiter is not None:
            try:
                limiter.restore_original_limits()
            except Exception:
                pass
        for s, v in restore:
            try:
                s(ctypes.c_int(v))
            except Exception:
                pass
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------------------------------- pool workers
def _init_worker(shm_spec=None):
    """Runs once in every worker: mark it, single-threaded BLAS, attach shared arrays (spawn path)."""
    global _IN_WORKER
    _IN_WORKER = True
    for k in _BLAS_ENV:
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        for g, s in _blas_handles():
            try:
                s(ctypes.c_int(1))
            except Exception:
                pass
    if shm_spec is not None:                       # spawn: rebuild func, items and the shared arrays
        from multiprocessing import shared_memory
        func, items, specs = shm_spec
        arrays, keep = {}, []
        for key, (name, shape, dtype) in (specs or {}).items():
            m = shared_memory.SharedMemory(name=name)
            keep.append(m)
            arrays[key] = np.ndarray(shape, dtype=dtype, buffer=m.buf)
        _JOB["job"] = (func, items, arrays if specs is not None else None)
        _JOB["keep"] = keep


def _run_chunk(bounds):
    """Evaluate func on items[a:b] (indices into the inherited item list)."""
    a, b = bounds
    func, items, shared = _JOB["job"]
    if shared is None:
        return [func(items[i]) for i in range(a, b)]
    return [func(items[i], shared) for i in range(a, b)]


def _has_fork():
    import multiprocessing as mp
    return sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods()


def pmap(func, items, workers=None, chunksize=None, shared=None, ordered=True):
    """[func(x) for x in items] (func(x, shared) if shared is given) on `workers` processes; see the module text."""
    items = list(items)
    n_items = len(items)
    nw = 1 if _IN_WORKER else min(_resolve(workers), n_items)     # pool workers are daemons: no nested pools
    if shared is not None:
        shared = {k: (np.asarray(v) if isinstance(v, (np.ndarray, list, tuple)) else v) for k, v in shared.items()}
    if nw <= 1 or n_items < 2:
        if shared is None:
            return [func(x) for x in items]
        return [func(x, shared) for x in items]
    if chunksize is None:
        chunksize = max(1, math.ceil(n_items / (4 * nw)))
    chunksize = max(1, int(chunksize))
    bounds = [(a, min(a + chunksize, n_items)) for a in range(0, n_items, chunksize)]
    import multiprocessing as mp

    if _has_fork():
        prev = _JOB.get("job")
        _JOB["job"] = (func, items, shared)
        try:
            with mp.get_context("fork").Pool(nw, initializer=_init_worker) as pool:
                if ordered:
                    parts = pool.map(_run_chunk, bounds, chunksize=1)
                else:
                    parts = list(pool.imap_unordered(_run_chunk, bounds, chunksize=1))
        finally:
            if prev is None:
                _JOB.pop("job", None)
            else:
                _JOB["job"] = prev
    else:                                           # spawn (macOS, Windows): shared arrays in shared memory
        import pickle
        try:
            pickle.dumps((func, items))
        except Exception:                           # closures / lambdas cannot be sent to spawned workers
            import warnings
            warnings.warn("parallel.pmap: no fork start method and func is not picklable; running serially",
                          RuntimeWarning, stacklevel=2)
            if shared is None:
                return [func(x) for x in items]
            return [func(x, shared) for x in items]
        from multiprocessing import shared_memory
        blocks, specs = [], None
        try:
            if shared is not None:
                specs = {}
                for key, arr in shared.items():
                    arr = np.ascontiguousarray(arr)
                    m = shared_memory.SharedMemory(create=True, size=max(arr.nbytes, 1))
                    blocks.append(m)
                    np.ndarray(arr.shape, dtype=arr.dtype, buffer=m.buf)[...] = arr
                    specs[key] = (m.name, arr.shape, arr.dtype.str)
            with mp.get_context("spawn").Pool(nw, initializer=_init_worker,
                                              initargs=((func, items, specs),)) as pool:
                if ordered:
                    parts = pool.map(_run_chunk, bounds, chunksize=1)
                else:
                    parts = list(pool.imap_unordered(_run_chunk, bounds, chunksize=1))
        finally:
            for m in blocks:
                m.close()
                m.unlink()
    return [r for part in parts for r in part]


# ---------------------------------------------------------------------------------------------------- slicing
def split(n_items, n_parts, part):
    """Contiguous slice `part` (0 <= part < n_parts) of range(n_items) in n_parts nearly equal pieces."""
    n_items, n_parts, part = int(n_items), int(n_parts), int(part)
    if n_parts < 1 or not 0 <= part < n_parts:
        raise ValueError("split: need n_parts >= 1 and 0 <= part < n_parts")
    q, r = divmod(max(n_items, 0), n_parts)
    a = part * q + min(part, r)
    b = a + q + (1 if part < r else 0)
    return slice(a, b)
