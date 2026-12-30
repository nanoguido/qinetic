"""Time the cases of cases.py in one way of running and write one JSON file per case.

    python3 benchmarks/perf/run.py --modes serial,blas,workers --out results/perf/<tag>     (one node, in turn)
    python3 benchmarks/perf/run.py --modes part --part K --parts 4 --out results/perf/<tag>  (array task K)

Modes (environment of a fresh Python process per mode, so BLAS reads it before numpy starts):
    serial    1 core: QKT_WORKERS=1, BLAS 1 thread
    blas      1 process, BLAS on every allocated core (the default of the cluster scripts before this round)
    workers   QKT_WORKERS = allocated cores, BLAS 1 thread per worker (qinetic.parallel)
    part      as workers, on the points split(n_points, parts, part) only: one node of a multi-node run
Output: <out>/<case>__<mode>[_<part>].json with setup and per-point times and the numbers of every point."""
import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))


def split(n_items, n_parts, part):
    """Contiguous slice of part `part` (the rule of qinetic.scan.split; kept here so older trees can be timed)."""
    q, r = divmod(n_items, n_parts)
    a = part * q + min(part, r)
    return slice(a, a + q + (1 if part < r else 0))


def cores():
    return int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))


def env_of(mode):
    n = cores()
    w, b = {"serial": (1, 1), "blas": (1, n), "workers": (n, 1), "part": (n, 1)}[mode]
    e = dict(os.environ, QKT_WORKERS=str(w), OMP_NUM_THREADS=str(b), OPENBLAS_NUM_THREADS=str(b),
             MKL_NUM_THREADS=str(b), MPLBACKEND="Agg")
    return e, w, b


def one(case, mode, points, scale, out, part=None, parts=None):
    """Run one case in this process (the environment is already that of the mode)."""
    import numpy as np
    import cases as CS
    N = max(2, int(round(CS.SIZE[case] * scale)))
    sel = list(range(len(points)))
    if part is not None:
        s = split(len(points), parts, part)
        sel = sel[s]
    t0 = time.perf_counter()
    point = CS.CASES[case](N)
    setup = time.perf_counter() - t0
    times, values = [], []
    for i in sel:
        t1 = time.perf_counter()
        v = CS.flat(point(points[i]))
        times.append(time.perf_counter() - t1)
        values.append(v)
        print(f"  {case} [{mode}] point {i} (T = {points[i]}): {times[-1]:.2f} s", flush=True)
    rec = dict(case=case, mode=mode, part=part, parts=parts, N=N, points=[points[i] for i in sel], index=sel,
               setup_s=setup, point_s=times, total_s=time.perf_counter() - t0, values=values,
               host=socket.gethostname(), workers=os.environ.get("QKT_WORKERS"),
               blas=os.environ.get("OMP_NUM_THREADS"), job=os.environ.get("SLURM_JOB_ID"),
               date=datetime.datetime.now().isoformat(timespec="seconds"),
               numpy=np.__version__)
    os.makedirs(out, exist_ok=True)
    name = f"{case}__{mode}" + (f"_{part}" if part is not None else "") + ".json"
    with open(os.path.join(out, name), "w") as f:
        json.dump(rec, f)
    print(f"{case} [{mode}{'' if part is None else f' {part + 1}/{parts}'}] N = {N}: setup {setup:.1f} s, "
          f"{len(sel)} points {sum(times):.1f} s", flush=True)


def main():
    import cases as CS
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="all")
    ap.add_argument("--modes", default="serial,blas,workers")
    ap.add_argument("--points", type=int, default=8, help="number of temperatures (of cases.POINTS)")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the k grid of every case")
    ap.add_argument("--part", type=int)
    ap.add_argument("--parts", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    names = list(CS.CASES) if a.cases == "all" else a.cases.split(",")
    pts = CS.POINTS[:a.points]
    if a.inner:                                   # one case, one mode, in this process
        one(names[0], a.modes, pts, a.scale, a.out, a.part, a.parts)
        return
    for mode in a.modes.split(","):
        e, w, b = env_of(mode)
        print(f"== mode {mode}: workers {w}, BLAS threads {b}, {datetime.datetime.now():%H:%M:%S}", flush=True)
        for c in names:
            cmd = [sys.executable, "-u", __file__, "--inner", "--cases", c, "--modes", mode, "--points",
                   str(a.points), "--scale", str(a.scale), "--out", a.out]
            if mode == "part":
                cmd += ["--part", str(a.part), "--parts", str(a.parts)]
            r = subprocess.run(cmd, env=e)
            if r.returncode:
                print(f"{c} [{mode}]: failed (exit {r.returncode})", flush=True)


if __name__ == "__main__":
    main()
