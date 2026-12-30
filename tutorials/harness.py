"""
Runs one tutorial check script the way its README documents it: qkt check, qkt bands (periodic models), qkt run
(when the input has a calculation table), then the script on the output folder.  Used by tests/test_tutorials.py
and tools/update_golden.py.

    quick=True   QKT_QUICK=1: tutorials/NN_*/quick.toml (if present) is merged into input.toml (same tables, smaller
                 sizes) and the script compares with golden_quick.json (seconds; the default test suite).
    quick=False  the paper-level run (minutes to an hour; pytest -m slow).
"""
import json
import math
import os
import subprocess
import sys

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

RUN_TABLES = ("bulk", "ribbon", "torus", "flake", "heater", "light", "pump", "finite", "transport", "josephson",
              "experiment", "viscosity", "bec", "collisions")

# sub-scripts that read files written by `qkt run` (the others compute everything themselves)
NEEDS_RUN = set()


def cases():
    """Tutorial folders with an input file."""
    return sorted(d for d in os.listdir(HERE) if os.path.isfile(os.path.join(HERE, d, "input.toml")))


def scripts(case):
    """check.py first, then the check_*.py sections of the tutorial."""
    names = sorted(f for f in os.listdir(os.path.join(HERE, case)) if f.startswith("check") and f.endswith(".py"))
    return sorted(names, key=lambda f: (f != "check.py", f))


# ------------------------------------------------------------------------------------------------ quick.toml merge
def merge(base, over):
    """Deep merge of tables; an array of tables in `over` is merged element by element (same length), any other
    value replaces the one of `base`."""
    out = dict(base)
    for k, v in over.items():
        b = out.get(k)
        if isinstance(v, dict) and isinstance(b, dict):
            out[k] = merge(b, v)
        elif (isinstance(v, list) and isinstance(b, list) and v and all(isinstance(x, dict) for x in v)
              and all(isinstance(x, dict) for x in b) and len(v) == len(b)):
            out[k] = [merge(x, y) for x, y in zip(b, v)]
        else:
            out[k] = v
    return out


def _value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(f"cannot write {type(v)} to TOML")


def _key(k):
    return k if k.replace("_", "").replace("-", "").isalnum() else json.dumps(k)


def _is_aot(v):
    return isinstance(v, list) and v and all(isinstance(x, dict) for x in v)


def _table(lines, path, d):
    scal = [(k, v) for k, v in d.items() if not isinstance(v, dict) and not _is_aot(v)]
    for k, v in scal:
        lines.append(f"{_key(k)} = {_value(v)}")
    for k, v in d.items():
        p = path + [_key(k)]
        if isinstance(v, dict):
            lines += ["", "[" + ".".join(p) + "]"]
            _table(lines, p, v)
        elif _is_aot(v):
            for x in v:
                lines += ["", "[[" + ".".join(p) + "]]"]
                _table(lines, p, x)


def dumps(cfg):
    """A dictionary read from TOML, written back as TOML (comments are lost)."""
    lines = []
    _table(lines, [], cfg)
    return "\n".join(lines).lstrip("\n") + "\n"


def input_file(case, workdir, quick):
    """The input file of the run: input.toml, or in quick mode input.toml merged with quick.toml (written to
    workdir)."""
    inp = os.path.join(HERE, case, "input.toml")
    over = os.path.join(HERE, case, "quick.toml")
    if not (quick and os.path.isfile(over)):
        return inp
    with open(inp, "rb") as f:
        cfg = tomllib.load(f)
    with open(over, "rb") as f:
        cfg = merge(cfg, tomllib.load(f))
    os.makedirs(workdir, exist_ok=True)
    path = os.path.join(workdir, "input.toml")
    with open(path, "w") as f:
        f.write(dumps(cfg))
    return path


# ------------------------------------------------------------------------------------------------------- the run
def env(quick, update=False):
    e = dict(os.environ)
    e["QKT_SKIP_SUBSCRIPTS"] = "1"
    e.setdefault("MPLBACKEND", "Agg")
    e["PYTHONPATH"] = os.path.join(ROOT, "src") + os.pathsep + e.get("PYTHONPATH", "")
    e.pop("QKT_QUICK", None)
    e.pop("QKT_GOLDEN_UPDATE", None)
    if quick:
        e["QKT_QUICK"] = "1"
        e.setdefault("QKT_WORKERS", "1")          # small grids: serial (pmap results equal the serial ones anyway)
        if update:
            e["QKT_GOLDEN_UPDATE"] = "1"
    return e


def run(case, script, workdir, quick=True, update=False, in_process=True):
    """qkt check / bands / run (check.py and the sub-scripts in NEEDS_RUN) and the script.  Returns
    (exit code, output text).  in_process=False runs qkt in a subprocess too."""
    out = os.path.join(workdir, "out")
    os.makedirs(out, exist_ok=True)
    e = env(quick, update)
    e["QKT_CACHE_DIR"] = os.path.join(workdir, "cache")
    log = []
    if script == "check.py" or (case, script) in NEEDS_RUN:
        inp = input_file(case, os.path.join(workdir, "input"), quick)
        with open(inp, "rb") as f:
            cfg = tomllib.load(f)
        # an input without a model (tutorial 53: only the paths of external files) is not given to qkt
        steps = [["check", inp]] if ("model" in cfg or "lattice" in cfg) else []
        if "lattice" in cfg:
            steps.append(["bands", inp, "-o", out])
        if any(t in cfg for t in RUN_TABLES):
            steps.append(["run", inp, "-o", out])
        for args in steps:
            if in_process:
                old = {k: os.environ.get(k) for k in ("QKT_QUICK", "QKT_CACHE_DIR")}
                os.environ["QKT_CACHE_DIR"] = e["QKT_CACHE_DIR"]
                try:
                    from qinetic.cli.main import main
                    rc = main(args)
                finally:
                    for k, v in old.items():
                        if v is None:
                            os.environ.pop(k, None)
                        else:
                            os.environ[k] = v
            else:
                p = subprocess.run([sys.executable, "-m", "qinetic.cli.main"] + args, env=e, capture_output=True,
                                   text=True, cwd=workdir)
                rc = p.returncode
                log.append(p.stdout[-2000:] + p.stderr[-2000:])
            if rc != 0:
                return rc, f"qkt {' '.join(args)} failed (exit {rc})\n" + "\n".join(log)
    p = subprocess.run([sys.executable, os.path.join(HERE, case, script), out], env=e, capture_output=True, text=True,
                       cwd=workdir)
    return p.returncode, p.stdout + p.stderr
