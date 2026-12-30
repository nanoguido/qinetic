"""Every tutorial runs as documented, and its numbers do not move.

For each tutorials/NN_*/check*.py: qkt check, qkt bands (periodic models), qkt run (when the input has a calculation
table), then the script on the output folder (tutorials/harness.py).

* test_tutorial_quick (default suite): quick mode, QKT_QUICK=1.  Coarse grids (tutorials/NN_*/quick.toml and
  pick(full, quick) in the scripts) and a regression check against tutorials/NN_*/golden_quick.json.  Seconds per
  tutorial; it says that nothing is broken, not that the paper is reproduced.
* test_tutorial_paper (pytest -m slow): the paper-level run compared with the publications.  Optional, minutes to an
  hour per tutorial; run it on the cluster when you want the fine results.

One test per script, so pytest-xdist spreads the scripts of one tutorial over several workers."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TUT = os.path.join(HERE, "..", "tutorials")
sys.path.insert(0, TUT)
import harness  # noqa: E402

CASES = harness.cases()
SCRIPTS = [(c, s) for c in CASES for s in harness.scripts(c)]
IDS = [f"{c}/{s}" for c, s in SCRIPTS]

# tutorials not yet converted to quick mode (owned by agents still at work); empty this set once they have
# golden_quick.json
NOT_YET_QUICK = {"47_microscopic_lifetimes", "53_fleur_wannier_bridge"}


def _run(case, script, tmp_path, quick):
    rc, text = harness.run(case, script, str(tmp_path), quick=quick)
    print(text[-4000:])
    assert rc == 0, text[-4000:]


@pytest.mark.parametrize("case,script", SCRIPTS, ids=IDS)
def test_tutorial_quick(case, script, tmp_path):
    if case in NOT_YET_QUICK and not os.path.isfile(os.path.join(TUT, case, "golden_quick.json")):
        pytest.skip(f"{case}: not converted to quick mode yet (no golden_quick.json)")
    _run(case, script, tmp_path, quick=True)


@pytest.mark.slow
@pytest.mark.parametrize("case,script", SCRIPTS, ids=IDS)
def test_tutorial_paper(case, script, tmp_path):
    _run(case, script, tmp_path, quick=False)


def test_every_tutorial_is_complete():
    for case in CASES:
        for f in ("input.toml", "README.md", "check.py"):
            assert os.path.isfile(os.path.join(TUT, case, f)), f"{case}: missing {f}"
        if case not in NOT_YET_QUICK:
            assert os.path.isfile(os.path.join(TUT, case, "golden_quick.json")), \
                f"{case}: missing golden_quick.json (python tools/update_golden.py {case[:2]})"


def test_toml_round_trip():
    """quick.toml merge: the merged file is valid TOML and the merge keeps untouched keys."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    cfg = {"a": 1, "lattice": {"type": "honeycomb", "a": 1.5}, "interaction": [{"type": "heisenberg", "J": 1.0},
           {"type": "dmi", "D": 0.1, "bonds": [[0, 1, 0, 0, 1.0]]}], "bulk": {"N": 200, "T": [0.1, 0.2],
           "tab": {"x": "1 meV", "y": float("inf")}}}
    over = {"bulk": {"N": 12}, "interaction": [{}, {"D": 0.2}]}
    m = harness.merge(cfg, over)
    back = tomllib.loads(harness.dumps(m))
    assert back["bulk"] == {"N": 12, "T": [0.1, 0.2], "tab": {"x": "1 meV", "y": float("inf")}}
    assert back["interaction"][1]["D"] == 0.2 and back["interaction"][1]["bonds"] == [[0, 1, 0, 0, 1.0]]
    assert back["lattice"] == cfg["lattice"] and back["a"] == 1


def test_golden_report(tmp_path):
    """Report in quick mode: QKT_GOLDEN_UPDATE=1 stores the rows, the next run compares with them (rtol 1e-8), a
    moved value, a missing row or a missing golden file fails; golden=False rows are not compared."""
    import json
    import subprocess
    script = tmp_path / "check.py"

    def write(x, extra=""):
        script.write_text(
            f"import sys\nsys.path.insert(0, {TUT!r})\nfrom checks import Report, pick\nr = Report('t')\n"
            f"r.close('a', {x!r} * pick(2.0, 1.0), 1.0, rtol=1e-12)\nr.close('a', 0.0, 0.0)\n"
            f"r.equal('n', pick(3, 2), 3)\nr.true('timing', {x!r} > 0.5, golden=False)\n{extra}r.finish()\n")

    def run(update=False):
        env = dict(os.environ, QKT_QUICK="1", PYTHONPATH=os.path.join(TUT, "..", "src"))
        env.pop("QKT_GOLDEN_UPDATE", None)
        if update:
            env["QKT_GOLDEN_UPDATE"] = "1"
        return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True).returncode

    write(1.5)
    assert run() == 1                                   # no golden_quick.json yet
    assert run(update=True) == 0
    g = json.loads((tmp_path / "golden_quick.json").read_text())["check.py"]
    assert g == {"a": 1.5, "a #2": 0.0, "n": 2}
    assert run() == 0                                   # paper differs (1.5 vs 1), golden agrees
    write(1.5 * (1 + 1e-10))
    assert run() == 0                                   # within rtol 1e-8
    write(1.5 * (1 + 1e-6))
    assert run() == 1                                   # moved
    write(0.2)                                          # new values stored (the timing row is not stored)
    assert run(update=True) == 0 and run() == 0
    assert "timing" not in json.loads((tmp_path / "golden_quick.json").read_text())["check.py"]
    write(0.2, extra="r.close('b', 1.0, 1.0)\n")
    assert run() == 1                                   # a row without golden value
