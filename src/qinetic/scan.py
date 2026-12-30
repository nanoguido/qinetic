"""
Scans and multi-node runs without MPI: one input file, cut into independent units that Slurm array tasks compute on
separate nodes, then joined by an assembly job into the usual outputs.

Units
  * temperatures (default): every temperature of [calculation] temperatures is one unit for the tables whose
    temperatures are independent ([bulk], [torus], [ribbon], [flake], [heater], [light], [ac]).  The assembly writes
    bulk.json, bulk_*.csv, figures, ... from the joined records with the same writers as a plain run, so the files
    equal those of `qkt run` (same numbers; the other tables are computed by the assembly job itself).
  * a parameter scan ([scan] table): every value of one input parameter (a dotted path, as in [pump] vary) is a
    full run; the assembly copies every point into <output>/scan/<NNN>_<path>=<value>/ and writes scan.json and, for
    every table common to all points, scan_<file>.csv with the parameter as the first column.

    [scan]
    parameter = "field.Bz"                  # dotted path into the input (list indices allowed: "interaction.0.J")
    values = {start = 0.0, stop = 0.2, num = 9}     # or a list; values may carry units ("2 T")

Every unit is stored in the results cache (qinetic.cache: hash of the unit's input and of the code), so
  * parts are independent: array task k computes units split(n_units, n_parts, k) (contiguous) and stores them;
  * a rerun or --resume computes only the units that are missing;
  * running the parts one after the other on one machine (no Slurm, or --split 1) gives the same files.

Command line (qkt run input.toml ...):
    --split N            N parts: a Slurm array (at most --max-nodes at a time, default 4) + an assembly job that
                         starts when every part succeeded (--dependency=afterok); without sbatch: serially here
    --resume             submit only the parts with missing units (and the assembly)
    --dry-run            print the batch scripts and the sbatch commands; submit nothing
    --local              compute the parts here, one after the other (no Slurm)
    --partition, --time, --mem, --cpus-per-task, --max-nodes     Slurm resources ([parallel] table: same names)
Internal (written into the batch scripts): --part K (one array task), --assemble.

The submitting command only writes and submits batch scripts; the work runs on the compute nodes, with
PYTHONPYCACHEPREFIX on node-local disk, QKT_WORKERS = SLURM_CPUS_PER_TASK and single-threaded BLAS per worker.
"""
import copy
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys

from . import cache as CA

TEMPERATURE_TABLES = ("bulk", "torus", "ribbon", "flake", "heater", "light", "ac")
CALCULATION_TABLES = ("bulk", "ribbon", "torus", "flake", "heater", "light", "pump", "finite", "transport",
                      "josephson", "hallbar", "viscosity", "bec", "collisions", "ac", "experiment")
DEFAULTS = dict(split=1, max_nodes=4, partition=None, time="04:00:00", mem="20G", cpus_per_task=12, workers=None,
                blas_threads=1, cache_dir=None)


def split(n_items, n_parts, part):
    """Contiguous slice of part `part` of n_items cut into n_parts (the first n_items % n_parts parts get one more):
    qinetic.parallel.split when available, the same rule otherwise."""
    try:
        from .parallel import split as _split
        return _split(n_items, n_parts, part)
    except ImportError:
        q, r = divmod(n_items, n_parts)
        a = part * q + min(part, r)
        return slice(a, a + q + (1 if part < r else 0))


def _registry():
    from .cli import runners as RN
    from .cli.run_ac import compute_ac, write_ac, merge_ac      # (qinetic.cli.run_ac is also a function name)
    cat = lambda parts: [x for p in parts for x in p]
    return {"bulk": (RN.compute_bulk, RN.write_bulk, cat), "torus": (RN.compute_torus, RN.write_torus, cat),
            "ribbon": (RN.compute_ribbon, RN.write_ribbon, cat), "flake": (RN.compute_flake, RN.write_flake, cat),
            "heater": (RN.compute_heater, RN.write_heater, cat), "light": (RN.compute_light, RN.write_light, cat),
            "ac": (compute_ac, write_ac, merge_ac)}


# ---------------------------------------------------------------- units
class Unit:
    def __init__(self, kind, label, cfg, value=None):
        self.kind, self.label, self.cfg, self.value = kind, label, cfg, value
        self.hash, self.payload = CA.key_of(cfg, kind=kind)

    def done(self, where=None):
        return CA.exists(self.hash, where)


def _values(spec):
    if isinstance(spec, dict):
        import numpy as np
        return [float(x) for x in np.linspace(float(spec["start"]), float(spec["stop"]), int(spec["num"]))]
    return list(spec) if isinstance(spec, (list, tuple)) else [spec]


def _slug(x):
    return re.sub(r"[^A-Za-z0-9.+=_-]+", "_", str(x))[:60]


def mode(cfg):
    return "scan" if "scan" in cfg and cfg["scan"].get("parameter", "temperature") not in ("temperature",
                                                                                        "temperatures") else "T"


def units(cfg, raw=None):
    """The independent units of a run (list of Unit), in output order."""
    from .inputs import config as C
    if mode(cfg) == "scan":
        from .cli.runners import _set_path
        from .inputs.validate import prepare
        sc = cfg["scan"]
        path, vals = sc["parameter"], _values(sc.get("values"))
        if not vals:
            raise C.ConfigError("[scan] values: give a list or {start, stop, num}")
        base = copy.deepcopy(raw if raw is not None else cfg)
        base.pop("scan", None)
        base.pop("parallel", None)
        out = []
        for i, v in enumerate(vals):
            r = copy.deepcopy(base)
            try:
                _set_path(r, path, v)
            except C.ConfigError:
                raise C.ConfigError(f"[scan] parameter: path {path!r} does not exist in the input")
            c, _ = prepare(r)
            c.get("output", {}).pop("folder", None)
            out.append(Unit("point", f"{i:03d}_{_slug(path)}={_slug(v)}", c, value=v))
        return out
    calc = cfg.get("calculation", {})
    Ts = C.temperatures(calc.get("temperatures", 1.0))
    tables = [t for t in TEMPERATURE_TABLES if t in cfg]
    if not tables:
        return []
    keep = {k: v for k, v in cfg.items() if k not in CALCULATION_TABLES or k in tables}
    keep.pop("scan", None)
    keep.pop("parallel", None)
    out = []
    for i, T in enumerate(Ts):
        c = copy.deepcopy(keep)
        c["calculation"] = dict(c.get("calculation", {}), temperatures=[T])
        c["output"] = dict(c.get("output", {}), plots=False)
        c["output"].pop("folder", None)
        out.append(Unit("T", f"T[{i}]={T:.6g} " + "+".join(tables), c, value=T))
    return out


def parts_of(n_units, n_parts):
    n_parts = max(1, min(int(n_parts), max(n_units, 1)))
    return [split(n_units, n_parts, k) for k in range(n_parts)]


def missing_parts(us, n_parts, where=None):
    return [k for k, s in enumerate(parts_of(len(us), n_parts)) if any(not u.done(where) for u in us[s])]


# ---------------------------------------------------------------- computing
def compute_unit(u, where=None, log=print):
    """Compute one unit and store it in the cache (nothing if it is there already)."""
    import time
    if u.done(where):
        log(f"[part] {u.label}: in the cache ({u.hash[:12]})")
        return False
    t0 = time.time()
    with CA.Writer(u.hash, u.payload, where, u.label) as tmp:
        if u.kind == "point":
            from .cli.main import cmd_run
            cmd_run(u.cfg, tmp)
            with open(os.path.join(tmp, "input.json"), "w") as f:
                json.dump(u.cfg, f, indent=1, default=str)
        else:
            import pickle
            from .inputs import config as C
            from .cli.main import run_temperatures
            model = C.model_from_config(u.cfg)
            C.check_stability(model)
            Ts = run_temperatures(u.cfg)
            reg = _registry()
            rec = {name: reg[name][0](model, u.cfg, Ts) for name in TEMPERATURE_TABLES if name in u.cfg}
            with open(os.path.join(tmp, "records.pkl"), "wb") as f:
                pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"[part] {u.label}: computed in {time.time() - t0:.1f} s -> cache {u.hash[:12]}")
    return True


def run_part(us, n_parts, k, where=None, log=print):
    sl = parts_of(len(us), n_parts)[k]
    log(f"[part {k + 1}/{len(parts_of(len(us), n_parts))}] units {sl.start}..{sl.stop - 1} of {len(us)}")
    for u in us[sl]:
        compute_unit(u, where, log)


def assemble(cfg, us, folder, where=None, log=print):
    """Join the units into the outputs of a plain run (temperatures) or into scan/ (parameter scan)."""
    from .inputs import config as C
    miss = [u.label for u in us if not u.done(where)]
    if miss:
        raise C.ConfigError(f"{len(miss)} of {len(us)} units are not computed: {', '.join(miss[:6])}"
                            + (" ..." if len(miss) > 6 else "") + "; run again with --resume")
    if us and us[0].kind == "point":
        return _assemble_scan(cfg, us, folder, where, log)
    from .cli.main import cmd_run
    import pickle
    if not us:
        return cmd_run(cfg, folder)
    recs = []
    for u in us:
        with open(os.path.join(CA.path(u.hash, where), "records.pkl"), "rb") as f:
            recs.append(pickle.load(f))
    reg = _registry()
    merged = {name: reg[name][2]([r[name] for r in recs]) for name in recs[0]}
    log(f"[assemble] {len(us)} temperature units joined: {', '.join(merged)}")
    return cmd_run(cfg, folder, precomputed=merged)


def _read_csv(p):
    """(comment lines, header, rows as text lists) of a CSV written by the exporters."""
    with open(p, newline="") as f:
        lines = f.read().splitlines()
    com = [x for x in lines if x.startswith("#")]
    body = [x for x in lines if not x.startswith("#")]
    rows = list(csv.reader(io.StringIO("\n".join(body))))
    return com, (rows[0] if rows else []), rows[1:]


def _assemble_scan(cfg, us, folder, where, log):
    path = cfg["scan"]["parameter"]
    base = os.path.join(folder, "scan")
    os.makedirs(base, exist_ok=True)
    index = []
    for u in us:
        dst = os.path.join(base, u.label)
        src = CA.path(u.hash, where)
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(src):
            if f in (CA.DONE, CA.KEY):
                continue
            s = os.path.join(src, f)
            (shutil.copytree(s, os.path.join(dst, f), dirs_exist_ok=True) if os.path.isdir(s)
             else shutil.copyfile(s, os.path.join(dst, f)))
        index.append(dict(index=len(index), value=u.value, folder=os.path.relpath(dst, folder), hash=u.hash))
    with open(os.path.join(folder, "scan.json"), "w") as f:
        json.dump(dict(parameter=path, points=index), f, indent=1, default=str)
    common = None
    for e in index:
        names = {x for x in os.listdir(os.path.join(folder, e["folder"])) if x.endswith(".csv")}
        common = names if common is None else common & names
    for name in sorted(common or ()):
        header, rows, com = None, [], []
        for e in index:
            c, h, rr = _read_csv(os.path.join(folder, e["folder"], name))
            if header is None:
                header, com = h, c
            elif h != header:
                header = None
                break
            rows += [[repr(e["value"]) if isinstance(e["value"], float) else str(e["value"])] + r for r in rr]
        if header is None:
            continue
        with open(os.path.join(folder, f"scan_{name}"), "w", newline="") as f:
            for c in com:
                f.write(c + "\n")
            w = csv.writer(f)
            w.writerow([path] + header)
            w.writerows(rows)
        log(f"[assemble] {len(index)} points -> scan_{name}")
    log(f"[assemble] scan of {path} over {len(index)} points -> {os.path.join(folder, 'scan.json')}, scan/")


# ---------------------------------------------------------------- Slurm
def settings(cfg, a=None):
    """Resources: command line flags over [parallel] over DEFAULTS."""
    s = dict(DEFAULTS)
    s.update({k: v for k, v in cfg.get("parallel", {}).items() if k in DEFAULTS})
    if a is not None:
        for k in DEFAULTS:
            v = getattr(a, k, None)
            if v is not None:
                s[k] = v
    return s


def _src_dir():
    return os.path.dirname(os.path.dirname(os.path.abspath(CA.__file__)))


def batch_script(kind, s, input_file, folder, n_parts, cache_dir, job_name):
    """Text of the batch script of the array tasks (kind 'part') or of the assembly job (kind 'assemble')."""
    folder, input_file, cache_dir = (os.path.abspath(x) for x in (folder, input_file, cache_dir))
    logs = os.path.join(folder, "slurm", "logs")
    out = f"{logs}/%x_%A_%a.out" if kind == "part" else f"{logs}/%x_%j.out"
    head = ["#!/bin/bash",
            f"# qkt run {os.path.basename(input_file)}: " + ("one part of the run (Slurm array task)" if kind == "part"
                                                             else "assembly of the parts into the outputs"),
            f"#SBATCH --job-name={job_name}{'' if kind == 'part' else '-asm'}"]
    if s.get("partition"):
        head.append(f"#SBATCH --partition={s['partition']}")
    head += ["#SBATCH --nodes=1", "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={int(s['cpus_per_task'])}",
             f"#SBATCH --mem={s['mem']}", f"#SBATCH --time={s['time']}", f"#SBATCH --output={out}", "",
             "set -euo pipefail", f"cd {_q(os.getcwd())}",
             "export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER          # bytecode on node-local disk",
             f"export PYTHONPATH={_q(_src_dir())}:${{PYTHONPATH:-}}",
             "export MPLBACKEND=Agg",
             f"export QKT_WORKERS=${{QKT_WORKERS:-{int(s['workers']) if s.get('workers') else '$SLURM_CPUS_PER_TASK'}}}",
             f"export OMP_NUM_THREADS={int(s['blas_threads'])} OPENBLAS_NUM_THREADS={int(s['blas_threads'])} "
             f"MKL_NUM_THREADS={int(s['blas_threads'])}   # BLAS threads per worker",
             f"export QKT_CACHE_DIR={_q(cache_dir)}",
             'echo "$(hostname) $(date) job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-}"']
    cmd = f"{_q(sys.executable)} -m qinetic.cli run {_q(input_file)} -o {_q(folder)} --split {n_parts}"
    cmd += " --part $SLURM_ARRAY_TASK_ID" if kind == "part" else " --assemble"
    return "\n".join(head + [cmd, 'echo "done $(date)"', ""])


def _q(x):
    x = str(x)
    return x if re.fullmatch(r"[A-Za-z0-9_./=:+@%-]+", x) else "'" + x.replace("'", "'\"'\"'") + "'"


def array_spec(idx, max_nodes):
    """'0-3%4' for consecutive indices, '1,4,7%4' otherwise."""
    idx = sorted(idx)
    body = f"{idx[0]}-{idx[-1]}" if idx == list(range(idx[0], idx[-1] + 1)) and len(idx) > 1 else ",".join(map(str, idx))
    return f"{body}%{int(max_nodes)}"


def submit(cfg, raw, a, folder, log=print):
    """Write the batch scripts into <folder>/slurm/ and submit the array and the assembly (afterok)."""
    s = settings(cfg, a)
    where = CA.root(s.get("cache_dir"))
    us = units(cfg, raw)
    n = max(1, int(s["split"]))
    if not us:
        todo = []
    else:
        todo = missing_parts(us, n, where) if a.resume else list(range(len(parts_of(len(us), n))))
    name = "qkt-" + _slug(os.path.splitext(os.path.basename(a.input))[0])[:20]
    scripts = {k: batch_script(k, s, a.input, folder, n, where, name) for k in ("part", "assemble")}
    paths = {k: os.path.join(folder, "slurm", f"{k}.sbatch") for k in scripts}
    sub_part = ["sbatch", "--parsable", f"--array={array_spec(todo, s['max_nodes'])}", paths["part"]] if todo else None
    sub_asm = ["sbatch", "--parsable", "--dependency=afterok:<array job>", paths["assemble"]]
    log(f"[split] {len(us)} units ({mode(cfg)}) in {len(parts_of(len(us), n)) if us else 0} parts; "
        f"parts to run: {todo if todo else 'none (every unit in the cache)'}; cache {where}")
    if a.dry_run:
        for k in ("part", "assemble"):
            log(f"----- {paths[k]}\n{scripts[k]}")
        if sub_part:
            log("$ " + " ".join(sub_part))
        log("$ " + " ".join(sub_asm if sub_part else sub_asm[:2] + sub_asm[3:]))
        return dict(scripts=scripts, commands=[sub_part, sub_asm], parts=todo)
    os.makedirs(os.path.join(folder, "slurm", "logs"), exist_ok=True)
    for k in scripts:
        with open(paths[k], "w") as f:
            f.write(scripts[k])
    jobs = {}
    if sub_part:
        jobs["array"] = _sbatch(sub_part)
        sub_asm[2] = f"--dependency=afterok:{jobs['array']}"
    else:
        sub_asm = sub_asm[:2] + sub_asm[3:]
    jobs["assemble"] = _sbatch(sub_asm)
    with open(os.path.join(folder, "slurm", "jobs.json"), "a") as f:
        f.write(json.dumps(dict(jobs, parts=todo, units=len(us), split=n)) + "\n")
    log(f"[split] submitted: array {jobs.get('array', '-')} ({array_spec(todo, s['max_nodes']) if todo else '-'}), "
        f"assembly {jobs['assemble']} (afterok); logs in {os.path.join(folder, 'slurm', 'logs')}")
    return jobs


def _sbatch(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed: {r.stderr.strip()}")
    return r.stdout.strip().split(";")[0]


def slurm_available():
    return shutil.which("sbatch") is not None


def _wants_slurm(a, cfg):
    n = max(1, int(settings(cfg, a)["split"]))
    return (n > 1 or a.dry_run or a.resume) and not a.local


def computes_here(a, cfg):
    """True when this command writes the outputs itself (local parts and assembly, or the assembly job)."""
    if a.part is not None:
        return False
    if a.assemble:
        return True
    return not (_wants_slurm(a, cfg) and (slurm_available() or a.dry_run))


def dispatch(a, cfg, raw, folder, log=print):
    """Entry point of `qkt run` with --split / --part / --assemble / --resume / --dry-run or a [scan] table.
    Returns 'done' when outputs were written here (the caller finishes meta.json), 'submitted' otherwise."""
    s = settings(cfg, a)
    where = CA.root(s.get("cache_dir"))
    n = max(1, int(s["split"]))
    if a.part is not None:
        run_part(units(cfg, raw), n, int(a.part), where, log)
        return "part"
    if a.assemble:
        assemble(cfg, units(cfg, raw), folder, where, log)
        return "done"
    want = _wants_slurm(a, cfg)
    if want and (slurm_available() or a.dry_run):
        submit(cfg, raw, a, folder, log)
        return "submitted"
    if want:
        log("[split] no sbatch on this machine: the parts run here, one after the other")
    elif os.environ.get("SLURM_JOB_ID") is None and slurm_available() and n > 1:
        log("[split] note: --local computes on this host, outside a Slurm job")
    us = units(cfg, raw)
    for k in range(len(parts_of(len(us), n)) if us else 0):
        run_part(us, n, k, where, log)
    assemble(cfg, us, folder, where, log)
    return "done"


# ---------------------------------------------------------------- row blocks of a heavy operator
def array_task():
    """(k, n): this Slurm array task and the number of parts, from QKT_PART / QKT_PARTS or the Slurm variables;
    (None, None) outside an array."""
    k = os.environ.get("QKT_PART", os.environ.get("SLURM_ARRAY_TASK_ID"))
    n = os.environ.get("QKT_PARTS", os.environ.get("SLURM_ARRAY_TASK_COUNT"))
    return (None, None) if k is None or n is None else (int(k), int(n))


def row_blocks(fn, n_rows, n_parts, key, part=None, where=None, label="rows", log=print):
    """Rows of a heavy matrix computed in n_parts contiguous blocks, each stored in the cache.

        K = scan.row_blocks(lambda rows: hc.process_matrix(st, T, 0.3, rows=rows), st.P, 4, key=dict(T=T, N=N))

    fn(slice) returns the rows of that slice (axis 0).  With part = k (or QKT_PART / an array task of QKT_PARTS
    tasks) only block k is computed and stored and None is returned; otherwise every block is loaded from the cache
    (missing blocks computed here) and the rows are concatenated: the same matrix as fn(slice(0, n_rows))."""
    import numpy as np
    if part is None:
        k, n = array_task()
        part = k if n == n_parts else None
    hs = [CA.key_of(None, kind="rows", label=label, key=key, n_rows=n_rows, n_parts=n_parts, block=b)
          for b in range(n_parts)]
    blocks = [split(n_rows, n_parts, b) for b in range(n_parts)]
    todo = [part] if part is not None else range(n_parts)
    for b in todo:
        h, payload = hs[b]
        if not CA.exists(h, where):
            CA.save(h, fn(blocks[b]), payload, where, f"{label} block {b + 1}/{n_parts}")
            log(f"[rows] {label}: block {b + 1}/{n_parts} ({blocks[b].start}..{blocks[b].stop - 1}) stored")
    if part is not None:
        return None
    return np.concatenate([CA.load(h, where) for h, _ in hs], axis=0)
