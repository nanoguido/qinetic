"""Multi-node runs without MPI (qinetic.scan) and the results cache (qinetic.cache): a run cut into parts and joined
gives the files of a plain run (rtol 1e-12), parameter scans, resume from the cache, concurrent writers, the batch
scripts of --dry-run, and row blocks of a heavy matrix."""
import csv
import json
import multiprocessing as mp
import os

import numpy as np
import pytest

from qinetic import cache as CA
from qinetic import scan as SC
from qinetic.cli.main import main

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")

AC = """
[ac]
N = 10
omega = [0.0, 0.5, 1.5]
gamma = 0.1
orders = [1, 2]
"""

TORUS = """
[torus]
Ny = 12
Nkx = 8
tau = [1.0]
"""


def _input(tmp_path, extra="", temps="[0.5, 0.8, 1.1, 1.4, 1.7]", name="x.toml", plots="true"):
    src = open(os.path.join(EX, "afm_honeycomb.toml")).read()
    src = src.replace("temperatures = { start = 0.2, stop = 2.0, num = 10 }", f"temperatures = {temps}")
    src = src.replace("N = 120", "N = 12").replace('folder = "results/afm_honeycomb"\n', "")
    src = src.replace("plots = true", f"plots = {plots}")
    assert "N = 12" in src and temps in src
    f = tmp_path / name
    f.write_text(src + extra)
    return str(f)


def _close(a, b, path="", rtol=1e-12):
    """Recursive comparison of two JSON documents: numbers to rtol, everything else equal."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        for k in a:
            _close(a[k], b[k], f"{path}.{k}", rtol)
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _close(x, y, f"{path}[{i}]", rtol)
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        assert np.isclose(a, b, rtol=rtol, atol=0.0) or a == b, (path, a, b)
    else:
        assert a == b, path


def _num(x):
    try:
        return float(x)
    except ValueError:
        return x


def _csv(p):
    """(header, rows) of a CSV; cells as floats where they are numbers."""
    rows = [r for r in csv.reader(open(p)) if r and not r[0].startswith("#")]
    return rows[0], [[_num(x) for x in r] for r in rows[1:]]


def _same_outputs(d1, d2):
    f1 = sorted(f for f in os.listdir(d1) if f.endswith((".json", ".csv", ".png")) and f != "meta.json")
    f2 = sorted(f for f in os.listdir(d2) if f.endswith((".json", ".csv", ".png")) and f != "meta.json")
    assert f1 == f2
    for f in f1:
        if f.endswith(".json"):
            _close(json.load(open(os.path.join(d1, f))), json.load(open(os.path.join(d2, f))), f)
        elif f.endswith(".csv"):
            h1, r1 = _csv(os.path.join(d1, f))
            h2, r2 = _csv(os.path.join(d2, f))
            assert h1 == h2 and len(r1) == len(r2), f
            _close(r1, r2, f)
    return f1


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = str(tmp_path / "cache")
    monkeypatch.setenv("QKT_CACHE_DIR", d)
    return d


def test_split_equals_single_run(tmp_path, cache_dir, capsys):
    """Temperatures split over 3 parts ([bulk], [torus], [ac]), run here one after the other and assembled: every
    file of the plain run, with the same numbers (rtol 1e-12)."""
    f = _input(tmp_path, AC + TORUS)
    assert main(["run", f, "-o", str(tmp_path / "single")]) == 0
    assert main(["run", f, "-o", str(tmp_path / "split"), "--split", "3", "--local"]) == 0
    files = _same_outputs(str(tmp_path / "single"), str(tmp_path / "split"))
    assert {"bulk.json", "torus.json", "ac.json", "ac.csv", "bulk_heat_gradient.csv"} <= set(files)
    assert any(x.endswith(".png") for x in files)
    out = capsys.readouterr().out
    assert out.count("computed in") == 5                      # one unit per temperature
    # again: everything from the cache, same files
    assert main(["run", f, "-o", str(tmp_path / "again"), "--split", "2", "--local"]) == 0
    assert capsys.readouterr().out.count("in the cache") == 5
    _same_outputs(str(tmp_path / "single"), str(tmp_path / "again"))


def test_resume_recomputes_only_missing_units(tmp_path, cache_dir, capsys):
    f = _input(tmp_path, temps="[0.5, 0.9, 1.3, 1.7]", plots="false")
    assert main(["run", f, "-o", str(tmp_path / "a"), "--split", "4", "--local"]) == 0
    es = CA.entries(cache_dir)
    assert len(es) == 4
    CA.clear(cache_dir, prefix=es[1]["hash"])
    capsys.readouterr()
    from qinetic.inputs import config as C
    from qinetic.inputs.validate import prepare
    cfg, _ = prepare(C.load_raw(f))
    us = SC.units(cfg)
    assert SC.missing_parts(us, 4, cache_dir) == [[u.hash for u in us].index(es[1]["hash"])]
    assert main(["run", f, "-o", str(tmp_path / "b"), "--split", "4", "--local"]) == 0
    out = capsys.readouterr().out
    assert out.count("computed in") == 1 and out.count("in the cache") == 3
    _same_outputs(str(tmp_path / "a"), str(tmp_path / "b"))


def test_parameter_scan_points_equal_single_runs(tmp_path, cache_dir):
    """[scan] over field.Bz: every point equals a plain run with that field; scan_*.csv has the field first."""
    scan = '\n[scan]\nparameter = "field.Bz"\nvalues = [0.0, 0.1]\n'
    f = _input(tmp_path, scan, temps="[0.6, 1.2]", plots="false")
    assert main(["run", f, "-o", str(tmp_path / "s"), "--split", "2", "--local"]) == 0
    idx = json.load(open(tmp_path / "s" / "scan.json"))
    assert idx["parameter"] == "field.Bz" and [p["value"] for p in idx["points"]] == [0.0, 0.1]
    g = _input(tmp_path, temps="[0.6, 1.2]", name="y.toml", plots="false")
    txt = open(g).read().replace("Bz = 0.0", "Bz = 0.1")
    open(g, "w").write(txt)
    assert main(["run", g, "-o", str(tmp_path / "p1")]) == 0
    _close(json.load(open(tmp_path / "p1" / "bulk.json")),
           json.load(open(tmp_path / "s" / idx["points"][1]["folder"] / "bulk.json")))
    h, rows = _csv(tmp_path / "s" / "scan_bulk_heat_gradient.csv")
    assert h[0] == "field.Bz" and [r[0] for r in rows] == [0.0, 0.0, 0.1, 0.1]


def test_dry_run_prints_the_batch_scripts(tmp_path, cache_dir, capsys):
    f = _input(tmp_path)
    o = tmp_path / "o"
    assert main(["run", f, "-o", str(o), "--split", "4", "--dry-run", "--partition", "th1", "--time", "01:30:00",
                 "--max-nodes", "2"]) == 0
    out = capsys.readouterr().out
    for s in ("#SBATCH --partition=th1", "#SBATCH --time=01:30:00", "#SBATCH --cpus-per-task=12",
              "--array=0-3%2", "--dependency=afterok:", "export PYTHONPYCACHEPREFIX=/tmp/pyc_$USER",
              "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
              "QKT_WORKERS=${QKT_WORKERS:-$SLURM_CPUS_PER_TASK}", "--split 4 --part $SLURM_ARRAY_TASK_ID",
              "--split 4 --assemble", f"QKT_CACHE_DIR={cache_dir}"):
        assert s in out, s
    assert not o.exists()                                      # nothing written, nothing submitted
    assert "computed in" not in out


def test_resume_dry_run_lists_only_missing_parts(tmp_path, cache_dir, capsys):
    f = _input(tmp_path, temps="[0.5, 0.9, 1.3, 1.7]", plots="false")
    for k in (0, 2):                                          # two array tasks finished
        assert main(["run", f, "-o", str(tmp_path / "o"), "--split", "4", "--part", str(k)]) == 0
    capsys.readouterr()
    assert main(["run", f, "-o", str(tmp_path / "o"), "--split", "4", "--resume", "--dry-run"]) == 0
    assert "--array=1,3%4" in capsys.readouterr().out
    assert SC.array_spec([0, 1, 2], 4) == "0-2%4" and SC.array_spec([5], 3) == "5%3"


def test_split_slices_cover_every_item():
    for n in (0, 1, 5, 12, 13):
        for p in (1, 2, 4, 7):
            s = [SC.split(n, p, k) for k in range(p)]
            assert sum(x.stop - x.start for x in s) == n
            assert all(a.stop == b.start for a, b in zip(s, s[1:]))


# ---------------------------------------------------------------- cache
def test_cache_hit_miss_and_cli(tmp_path, cache_dir, capsys):
    calls = []
    f = lambda: calls.append(1) or np.arange(4.0)
    cfg = {"model": {"S": 1.0}, "output": {"folder": "a"}}
    assert np.array_equal(CA.memo(f, cfg, T=0.5), np.arange(4.0)) and len(calls) == 1
    CA.memo(f, dict(cfg, output={"folder": "elsewhere"}), T=0.5)       # [output] folder is not part of the key
    assert len(calls) == 1
    CA.memo(f, cfg, T=0.6)                                              # another temperature: a miss
    CA.memo(f, {"model": {"S": 0.5}}, T=0.5)                            # another input: a miss
    assert len(calls) == 3 and len(CA.entries()) == 3
    assert main(["cache", "ls"]) == 0
    assert "3 entries" in capsys.readouterr().out
    assert main(["cache", "clear"]) == 0
    assert CA.entries() == []


def _writer(args):
    where, i = args
    h, payload = CA.key_of({"x": i % 2})
    CA.save(h, np.full(1000, i % 2, float), payload, where, label=f"w{i}")
    return h


def test_concurrent_writers_one_complete_entry_per_key(tmp_path):
    """Twelve processes write two keys at the same moment: two complete entries, no leftovers."""
    where = str(tmp_path / "c")
    with mp.get_context("fork").Pool(6) as pool:
        hs = pool.map(_writer, [(where, i) for i in range(12)])
    assert len(set(hs)) == 2
    assert sorted(os.listdir(where)) == sorted(set(hs))                 # no .tmp folders left
    for h in set(hs):
        assert CA.exists(h, where)
        v = CA.load(h, where)
        assert v.shape == (1000,) and len(set(v)) == 1


def test_incomplete_entry_is_not_a_hit(tmp_path):
    where = str(tmp_path / "c")
    h, payload = CA.key_of({"y": 1})
    with pytest.raises(ZeroDivisionError):
        with CA.Writer(h, payload, where) as tmp:
            open(os.path.join(tmp, "result.pkl"), "w").write("partial")
            1 / 0
    assert not CA.exists(h, where) and os.listdir(where) == []


def test_row_blocks_equal_the_full_matrix(tmp_path):
    where = str(tmp_path / "c")
    A = np.random.default_rng(1).normal(size=(11, 5))
    calls = []
    fn = lambda s: calls.append(s) or A[s] * 2.0
    assert SC.row_blocks(fn, 11, 3, key="A", part=1, where=where, log=lambda m: None) is None
    assert len(calls) == 1 and calls[0] == SC.split(11, 3, 1)
    B = SC.row_blocks(fn, 11, 3, key="A", where=where, log=lambda m: None)
    assert len(calls) == 3 and np.array_equal(B, 2.0 * A)
