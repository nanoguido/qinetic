"""Markdown table of a timing run (benchmarks/perf/run.py), optionally against an earlier one.

    python3 benchmarks/perf/report.py results/perf/<tag> [--before results/perf/<baseline>] [-o table.md]

Columns: wall time of all points in one process with 1 core, with BLAS on 12 cores, with 12 workers, and split over
the nodes of the array (the slowest part: setup + its points), speed-up of the best over 1 core, and the largest
relative difference of the numbers from the 1-core run (every way of running must agree, rtol 1e-12)."""
import argparse
import glob
import json
import os

import numpy as np


def load(folder):
    runs = {}
    for p in glob.glob(os.path.join(folder, "*.json")):
        r = json.load(open(p))
        runs.setdefault(r["case"], {}).setdefault(r["mode"], []).append(r)
    return runs


def wall(rs):
    """(seconds, values in point order): one process, or the slowest of the parts."""
    if not rs:
        return None, None
    if rs[0]["mode"] == "part":
        if len(rs) < rs[0]["parts"]:
            return None, None
        vals = [v for r in sorted(rs, key=lambda r: r["part"]) for v in r["values"]]
        return max(r["total_s"] for r in rs), vals
    return rs[0]["total_s"], rs[0]["values"]


def reldiff(a, b):
    if a is None or b is None:
        return None
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return float("inf")
    x = np.concatenate([np.asarray(v, float) for v in a]) if a else np.zeros(0)
    y = np.concatenate([np.asarray(v, float) for v in b]) if b else np.zeros(0)
    scale = max(np.max(np.abs(x)) if x.size else 0.0, 1e-300)
    return float(np.max(np.abs(x - y)) / scale) if x.size else 0.0


def fmt(t):
    return "-" if t is None else (f"{t:.1f}" if t < 100 else f"{t:.0f}")


def table(folder, before=None):
    runs = load(folder)
    old = load(before) if before else {}
    modes = ("serial", "blas", "workers", "part")
    head = ["case", "N", "points", "1 core (s)", "BLAS x12 (s)", "12 workers (s)", "4 nodes (s)", "best speed-up",
            "max rel. diff"]
    if before:
        head.insert(4, "1 core before (s)")
        head.insert(-2, "speed-up vs before")
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for case in sorted(runs):
        w = {m: wall(runs[case].get(m, [])) for m in modes}
        ref = w["serial"][0]
        ts = [w[m][0] for m in modes if w[m][0]]
        best = min(ts) if ts else None
        diffs = [reldiff(w["serial"][1], w[m][1]) for m in modes[1:] if w[m][1] is not None]
        anyr = next(r for m in modes for r in runs[case].get(m, []))
        npts = len(anyr["points"]) if anyr["mode"] != "part" else sum(len(r["points"]) for r in runs[case]["part"])
        row = [case, str(anyr["N"]), str(npts), fmt(ref), fmt(w["blas"][0]), fmt(w["workers"][0]), fmt(w["part"][0]),
               f"{ref / best:.1f}x" if ref and best else "-",
               "-" if not diffs else f"{max(diffs):.1e}"]
        if before:
            ob = {m: wall(old.get(case, {}).get(m, [])) for m in modes}
            obest = min([ob[m][0] for m in modes if ob[m][0]] or [None]) if ob else None
            row.insert(4, fmt(ob["serial"][0]))
            row.insert(-2, f"{obest / best:.1f}x" if obest and best else "-")
            d = reldiff(ob["serial"][1], w["serial"][1])
            if d is not None:
                row[-1] += f" (vs before {d:.1e})"
        L.append("| " + " | ".join(row) + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--before")
    ap.add_argument("-o", "--output")
    a = ap.parse_args()
    t = table(a.folder, a.before)
    print(t)
    if a.output:
        with open(a.output, "w") as f:
            f.write(t + "\n")


if __name__ == "__main__":
    main()
