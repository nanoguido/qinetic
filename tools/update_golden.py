"""
Regenerate the quick-mode golden values of the tutorials (tutorials/NN_*/golden_quick.json) after an intended
change.  Run it where the tests run (the cluster), never on a laptop that should stay cool:

    python tools/update_golden.py                 # every tutorial that has golden values
    python tools/update_golden.py 36 38           # tutorials 36 and 38 (a new tutorial: name it)
    python tools/update_golden.py 47 -s check_phonon.py      # or: 47/check_phonon.py
    python tools/update_golden.py --check 36      # compare only (what the test suite does), nothing written

Each script runs in quick mode (QKT_QUICK=1) with single-threaded BLAS and QKT_WORKERS=1, as in the test suite,
and its Report rows are written to golden_quick.json.  Review the change with `git diff tutorials/*/golden_quick.json`
and say in the commit message why the numbers moved.
"""
import argparse
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tutorials"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import harness  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tutorials", nargs="*", help="numbers (36) or folder names; default: all")
    ap.add_argument("-s", "--script", action="append", help="only these scripts (check.py, check_*.py)")
    ap.add_argument("-j", "--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
                    help="scripts run at the same time (default: SLURM_CPUS_PER_TASK, else 1)")
    ap.add_argument("--check", action="store_true", help="compare with the stored values, write nothing")
    a = ap.parse_args(argv)

    def match(c, w):
        return c == w or c.split("_")[0] == w.zfill(2)

    jobs = []
    for c in harness.cases():
        for s in harness.scripts(c):
            if a.script and s not in a.script:
                continue
            if not a.tutorials and not os.path.exists(os.path.join(harness.HERE, c, "golden_quick.json")):
                continue                    # no arguments: the tutorials that have golden values (not yet converted:
                                            # name them explicitly)
            if a.tutorials and not any(match(c, t.split("/")[0]) and (t.count("/") == 0 or t.split("/")[1] in ("", s))
                                       for t in a.tutorials):
                continue
            jobs.append((c, s))
    if not jobs:
        ap.error("no tutorial script matches")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ["QKT_WORKERS"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")

    def one(job):
        c, s = job
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="qkt_golden_") as tmp:
            rc, text = harness.run(c, s, tmp, quick=True, update=not a.check, in_process=False)
        return c, s, rc, time.time() - t0, text

    fails = 0
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for c, s, rc, dt, text in ex.map(one, jobs):
            print(f"{'ok  ' if rc == 0 else 'FAIL'} {dt:7.1f} s  {c}/{s}", flush=True)
            if rc != 0:
                fails += 1
                print(text[-3000:], flush=True)
    print(f"\n{len(jobs) - fails} of {len(jobs)} scripts ok" + ("" if a.check else "; review: git diff tutorials/*/golden_quick.json"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
