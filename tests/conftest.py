import os
import pytest
from qinetic import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples")


@pytest.fixture(scope="session")
def afm_cfg():
    return C.load(os.path.join(EX, "afm_honeycomb.toml"))


def afm_model(cfg, Bz=0.0, u=0.0):
    """Paper AFM with optional field Bz and strain u on the bonds along y."""
    cfg = dict(cfg)
    cfg["field"] = {"Bz": Bz}
    ints = list(cfg["interaction"])
    if u:
        ints.append({"type": "heisenberg", "J": u, "shell": 1, "direction": [0.0, 1.0]})
    cfg["interaction"] = ints
    return C.model_from_config(cfg)


# ------------------------------------------------------------------------------------------- default test selection
def pytest_collection_modifyitems(config, items):
    """Tests marked slow (paper-level runs, minutes to an hour) run only when asked for: `pytest -m slow` (or any
    -m expression).  The default `pytest` is the fast suite, which includes every tutorial in quick mode."""
    if config.getoption("markexpr", ""):
        return
    keep, drop = [], []
    for it in items:
        (drop if it.get_closest_marker("slow") else keep).append(it)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


def pytest_itemcollected(item):
    """pytest-xdist with --dist loadgroup: every test file is one group (as --dist loadfile, so module fixtures are
    built once), except tests/test_tutorials.py, whose scripts are spread one by one over the workers."""
    if item.get_closest_marker("xdist_group") is None and not item.nodeid.startswith("tests/test_tutorials.py") \
            and "test_tutorials.py::" not in item.nodeid:
        item.add_marker(pytest.mark.xdist_group(item.nodeid.split("::")[0]))
