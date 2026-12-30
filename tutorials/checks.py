"""
Shared helpers of the tutorial checks: every tutorial has a check.py that compares what `qkt` wrote with the
published numbers (or the paper's closed formulas, kept in benchmarks/<case>/reference.py) and prints a table.

    python check.py [results folder]       # exit code 0 when every comparison passes

Two modes:

* full mode (default): paper-level grids; every Report row is compared with the publication.  Optional, for users
  who want the fine results (minutes to an hour per tutorial).
* quick mode (QKT_QUICK=1): the same code paths on coarse grids (pick(full, quick) chooses the sizes, quick.toml
  in the tutorial folder shrinks the input file).  Coarse grids do not reproduce the paper, so each row is compared
  with the value stored by the same quick run in golden_quick.json (a regression test, seconds per tutorial).  The
  publication column is still printed, for information.  QKT_GOLDEN_UPDATE=1 rewrites golden_quick.json
  (tools/update_golden.py); the diff of the file shows what moved.
"""
import importlib.util
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

QUICK = os.environ.get("QKT_QUICK", "") == "1"
UPDATE_GOLDEN = os.environ.get("QKT_GOLDEN_UPDATE", "") == "1"
GOLDEN_FILE = "golden_quick.json"
GOLDEN_RTOL = 1e-8          # quick rows vs their stored value: same code, same grid, so only rounding can differ


def pick(full, quick):
    """`full` normally, `quick` in quick mode (QKT_QUICK=1): grid sizes, k/q points, frequencies, temperatures,
    time steps, iterations, samples.  Only sizes may change, never the code path."""
    return quick if QUICK else full


size = pick


def run_subscripts():
    """False when the test harness runs each check_*.py of a tutorial as its own test (QKT_SKIP_SUBSCRIPTS=1), so a
    check.py that calls its sub-scripts does not run them twice."""
    return os.environ.get("QKT_SKIP_SUBSCRIPTS", "") != "1"


def results_folder(default):
    return sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", default)


def reference(case):
    """The paper's formulas, as coded in benchmarks/<case>/reference.py."""
    path = os.path.join(ROOT, "benchmarks", case, "reference.py")
    spec = importlib.util.spec_from_file_location(f"{case}_reference", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def inputs(folder):
    """The input file of the run (qkt copies it into the results folder).  A tutorial folder in quick mode: input.toml
    merged with quick.toml, as the quick run."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    with open(os.path.join(folder, "input.toml"), "rb") as f:
        cfg = tomllib.load(f)
    over = os.path.join(folder, "quick.toml")
    if QUICK and os.path.isfile(over):            # a tutorial folder in quick mode: the same sizes as the quick run
        from harness import merge
        with open(over, "rb") as f:
            cfg = merge(cfg, tomllib.load(f))
    return cfg


def input_file(folder, workdir):
    """Path of the input file to run: folder/input.toml, or in quick mode (when folder has a quick.toml) the merged
    file written to workdir/input_quick.toml."""
    path = os.path.join(folder, "input.toml")
    if not (QUICK and os.path.isfile(os.path.join(folder, "quick.toml"))):
        return path
    from harness import dumps
    os.makedirs(workdir, exist_ok=True)
    dst = os.path.join(workdir, "input_quick.toml")
    with open(dst, "w") as f:
        f.write(dumps(inputs(folder)))
    return dst


def load(folder, name):
    with open(os.path.join(folder, name)) as f:
        return json.load(f)


def save_figure(fig, name, folder=None):
    """The tutorial's reference figure: docs/images/<name>.png (embedded in the README) and, when given, a copy in
    the results folder so users can put theirs next to it."""
    import matplotlib.pyplot as plt
    if QUICK:                     # coarse grids: never overwrite the reference figure
        plt.close(fig)
        return
    paths = [os.path.join(ROOT, "docs", "images", name + ".png")]
    if folder and os.path.isdir(folder):
        paths.append(os.path.join(folder, name + ".png"))
    for p in paths:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)


def style():
    """matplotlib with the Qinetic figure style; returns (plt, COLOR, INK, MUTED)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from qinetic.exporters.figures import COLOR, INK, MUTED
    return plt, COLOR, INK, MUTED


def _script():
    """(tutorial folder, script name) of the running check script."""
    path = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else os.path.join(os.getcwd(), "check.py")
    return os.path.dirname(path), os.path.basename(path)


def _jsonable(x):
    """A Report value as stored in golden_quick.json: bool, int, float (complex -> [re, im]) or str."""
    if isinstance(x, (bool, str)) or x is None:
        return x
    try:
        import numpy as np
        if isinstance(x, np.generic):
            x = x.item()
        elif isinstance(x, np.ndarray) and x.size == 1:
            x = x.item()
    except ImportError:
        pass
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return x
    if isinstance(x, complex):
        return [x.real, x.imag]
    try:
        return float(x)
    except (TypeError, ValueError):
        return str(x)


def _same(a, b, rtol, scale):
    """Golden comparison: exact for bool/int/str, rtol (relative to the stored value, or to `scale` for values that
    vanish) for floats; NaN equals NaN."""
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(_same(x, y, rtol, scale) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= rtol * max(abs(b), scale) + 1e-300
    return a == b


class _Golden:
    """golden_quick.json of a tutorial: {script name: {row label: value}}."""

    def __init__(self):
        self.folder, self.script = _script()
        self.path = os.path.join(self.folder, GOLDEN_FILE)
        self.stored = None
        if os.path.isfile(self.path):
            with open(self.path) as f:
                self.stored = json.load(f).get(self.script)
        self.rows, self.seen = {}, {}

    def key(self, what):
        n = self.seen.get(what, 0) + 1
        self.seen[what] = n
        return what if n == 1 else f"{what} #{n}"

    def write(self):
        """Replace this script's entry of golden_quick.json (file lock: sub-scripts may update in parallel)."""
        lock = self.path + ".lock"
        with open(lock, "w") as lf:
            try:
                import fcntl
                fcntl.flock(lf, fcntl.LOCK_EX)
            except ImportError:
                pass
            data = {}
            if os.path.isfile(self.path):
                with open(self.path) as f:
                    data = json.load(f)
            data[self.script] = self.rows
            data = {k: data[k] for k in sorted(data)}
            tmp = self.path + f".tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=1, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp, self.path)
        try:
            os.remove(lock)
        except OSError:
            pass


class Report:
    """Rows of (quantity, Qinetic, publication, verdict); finish() prints them and exits with 0 or 1.

    Quick mode (QKT_QUICK=1): the verdict of each row is the comparison with golden_quick.json (rtol GOLDEN_RTOL,
    or the `golden_rtol` given to close() where a computation is legitimately not bitwise reproducible); the
    publication verdict is printed for information only.  QKT_GOLDEN_UPDATE=1 stores the values instead."""

    def __init__(self, title):
        self.title, self.rows, self.ok = title, [], True
        self.golden = _Golden() if QUICK else None

    def close(self, what, ours, theirs, rtol=1e-6, atol=0.0, source="", golden_rtol=None, golden=True):
        good = abs(ours - theirs) <= atol + rtol * abs(theirs)
        try:                      # values that vanish are compared on the scale of the publication value
            scale = max(float(abs(theirs)), float(atol))
        except (TypeError, ValueError):
            scale = float(atol)
        self._row(what, f"{ours:.6g}", f"{theirs:.6g}", good, source, ours, golden_rtol, scale, golden)

    def equal(self, what, ours, theirs, source="", golden=True):
        self._row(what, str(ours), str(theirs), ours == theirs, source, ours if isinstance(ours, (bool, int, float, str))
                  else str(ours), None, 0.0, golden)

    def true(self, what, cond, detail="", source="", golden=True):
        """golden=False: a row that is not reproducible by construction (a wall-clock timing); in quick mode it is
        printed but neither stored nor compared."""
        self._row(what, detail, "", bool(cond), source, bool(cond), None, 0.0, golden)

    def _row(self, what, a, b, good, source, value=None, golden_rtol=None, scale=0.0, golden=True):
        good = bool(good)
        if self.golden is not None and not golden:
            self.rows.append((what, a, b, "not compared in quick mode; paper " + ("ok" if good else "differs"), source))
            return
        if self.golden is None:
            self.ok &= good
            self.rows.append((what, a, b, "ok" if good else "DIFFERS", source))
            return
        g = self.golden
        key = g.key(what)
        v = _jsonable(value)
        g.rows[key] = v
        paper = "paper ok" if good else "paper differs (coarse grid)"
        if UPDATE_GOLDEN:
            self.rows.append((what, a, b, "stored; " + paper, source))
            return
        if g.stored is None or key not in g.stored:
            self.ok = False
            self.rows.append((what, a, b, "NO GOLDEN VALUE (tools/update_golden.py)", source))
            return
        same = _same(v, g.stored[key], GOLDEN_RTOL if golden_rtol is None else golden_rtol, scale)
        self.ok &= same
        self.rows.append((what, a, b, ("ok" if same else f"DIFFERS from golden {g.stored[key]!r}") + "; " + paper,
                          source))

    def finish(self):
        if self.golden is not None and not UPDATE_GOLDEN and self.golden.stored:
            for key in self.golden.stored:
                if key not in self.golden.rows:
                    self.ok = False
                    self.rows.append((key, "-", "", "MISSING (row of golden_quick.json not produced)", ""))
        w = [max(len(r[i]) for r in self.rows + [("quantity", "Qinetic", "publication", "", "")]) for i in range(4)]
        mode = "" if self.golden is None else ("   [quick mode: golden values stored]" if UPDATE_GOLDEN
                                                else "   [quick mode: compared with golden_quick.json]")
        print(f"\n{self.title}{mode}\n")
        print(f"{'quantity':{w[0]}}  {'Qinetic':>{w[1]}}  {'publication':>{w[2]}}  check")
        for r in self.rows:
            print(f"{r[0]:{w[0]}}  {r[1]:>{w[1]}}  {r[2]:>{w[2]}}  {r[3]}" + (f"   ({r[4]})" if r[4] else ""))
        if self.golden is not None and UPDATE_GOLDEN:
            self.golden.write()
            print(f"\ngolden values written to {self.golden.path} [{self.golden.script}]")
            sys.exit(0)
        print("\nall checks pass" if self.ok else "\nSOME CHECKS DIFFER")
        sys.exit(0 if self.ok else 1)
