"""The [viscosity], [bec] and [collisions] tables of `qkt run` give the same numbers as the Python API
(engines/viscosity.py, analysis/bec.py, engines/interspecies.py) on small grids."""
import json
import os

import numpy as np

from qinetic.cli.main import main
from qinetic.inputs import config as C

HC = """
[model]
name = "honeycomb FM"
S = 1.0
[lattice]
a1 = [1.7320508075688772, 0.0]
a2 = [-0.8660254037844386, 1.5]
sites = [[0.0, 0.0], [0.0, -1.0]]
spins = [1, 1]
[[interaction]]
type = "heisenberg"
J = -1.0
shell = 1
[[interaction]]
type = "dmi"
D = 0.1
shell = 2
[anisotropy]
K = -0.02
[calculation]
temperatures = [0.02, 0.04]
"""

SQ = """
[model]
name = "square FM"
S = 1.0
[lattice]
a1 = [1.0, 0.0]
a2 = [0.0, 1.0]
sites = [[0.0, 0.0]]
spins = [1]
[[interaction]]
type = "heisenberg"
J = {J}
shell = 1
[anisotropy]
K = {K}
[field]
Bz = {B}
"""


def _run(tmp_path, text):
    inp = tmp_path / "input.toml"
    inp.write_text(text)
    out = str(tmp_path / "out")
    assert main(["run", str(inp), "-o", out]) == 0
    return out, C.load_raw(str(inp))


def test_viscosity_table(tmp_path):
    from qinetic.engines import viscosity as V
    from qinetic.engines.kinetic import QKTGrid
    out, cfg = _run(tmp_path, HC + """
[viscosity]
tau = 2.0
N = 90
n_radial = 20
n_angle = 24
zeta = [0.0, 1.0]
""")
    res = json.load(open(os.path.join(out, "viscosity.json")))
    assert os.path.isfile(os.path.join(out, "viscosity.csv")) and os.path.isfile(os.path.join(out, "viscosity.png"))
    m = C.model_from_config(cfg)
    g = QKTGrid(m, N=90)
    grid = dict(n_radial=20, n_angle=24)
    for row in res["rows"]:
        T = row["T"]
        ci = V.isotropic_coefficients(V.intrinsic_tensor(g, T))
        cr = V.isotropic_coefficients(V.rta_tensor(g, T, 2.0))
        assert np.isclose(row["intrinsic_eta_H"], ci["eta_H"], rtol=1e-10)
        assert np.isclose(row["rta_eta"], cr["eta"], rtol=1e-10)
        assert np.isclose(row["eta"], V.shear_viscosity(T, 1.0, 1.0, 0.02, c_L=4 / 9, **grid)[0], rtol=1e-6)
        assert np.isclose(row["zeta_B"], V.bulk_viscosity(T, 1.0, 1.0, 0.02, 1 / 12, c_L=4 / 9, **grid)[0], rtol=1e-6)
        assert np.isclose(row["eta_R"], V.rotational_viscosity_honeycomb(T, 1.0, 1.0, 0.02, 0.1, **grid)[0], rtol=1e-6)
    assert res["magnetic_point_group"]["odd"] == ["eta_A", "eta_H"]
    assert len(res["F_table"]["zeta"]) == 2


def test_bec_table(tmp_path):
    from qinetic.analysis import bec as B
    out, cfg = _run(tmp_path, SQ.format(J=-1.0, K=0.05, B=0.2) + """
[bec]
temperatures = [0.5]
N = 40
delta = [0.05]
density = [0.3]
[bec.josephson]
n_left = 6
link = 0.05
Lambda = 2.0
z0 = 0.05
points = 400
""")
    res = json.load(open(os.path.join(out, "bec.json")))
    m = C.model_from_config(cfg)
    gas = B.MagnonGas(m, 40)
    assert np.isclose(res["per_T"][0]["density_at_delta"][0], gas.density_below(0.05, 0.5), rtol=1e-12)
    assert np.isclose(res["per_T"][0]["condensate"][0]["fraction"], gas.condensate(0.3, 0.5)["fraction"], rtol=1e-10)
    wl = B.weak_link_chain(m, 6, 6, link=0.05)
    tm, _ = B.two_mode_from_lattice(wl["H"], wl["left"], B.hartree_U_from_anisotropy(0.05))
    jo = res["josephson"]
    assert np.isclose(jo["K"], tm.K, rtol=1e-12) and np.isclose(jo["Lambda"], 2.0, rtol=1e-12)
    assert np.isclose(jo["oscillation_frequency"], tm.plasma_frequency(jo["NT"]), rtol=1e-2)


def test_collisions_table(tmp_path):
    from qinetic.engines import interspecies as IS
    from qinetic.models import partners as PT
    out, cfg = _run(tmp_path, SQ.format(J=-0.2, K=0.0, B=0.02) + """
[collisions]
partner = "electrons"
t = 1.0
mu = -3.0
J_sd = 0.05
temperatures = [0.02]
points = [[1.0616, 0.0]]
N_rate = 80
adaptive = 0.5
N = 12
T_drag = 0.1
""")
    res = json.load(open(os.path.join(out, "collisions.json")))
    m = C.model_from_config(cfg)
    el, res_sz, v = PT.sd_electrons(m, t=1.0, mu=-3.0, J_sd=0.05, S=1.0)
    r = IS.carrier_rate_at(el, [1.0616, 0.0], 0, IS.Bands(m, 80), v, 0.02, sigma=1e-4, resolve=res_sz, adaptive=0.5)
    assert np.isclose(res["rates"]["total"][0][0], r["total"], rtol=1e-12)
    d = res["drag"]
    assert np.isclose(d["drag"], d["drag_reverse"], rtol=1e-8)                 # Onsager
    assert d["asymmetry"] < 1e-14 and d["min_eigenvalue"] > -1e-12


AFM = """
[model]
name = "Neel honeycomb AFM"
S = 1.0
[lattice]
a1 = [1.7320508075688772, 0.0]
a2 = [0.8660254037844386, 1.5]
sites = [[0.0, 0.0], [0.0, -1.0]]
spins = [1, -1]
[[interaction]]
type = "heisenberg"
J = 1.0
shell = 1
[anisotropy]
K = -0.01
[field]
Bz = 0.1
"""


def test_collisions_table_antiferromagnet(tmp_path):
    """[collisions] with a Neel antiferromagnet (reduced (a, b^dag) basis): phonon partner with Bogoliubov carriers
    (pair channel reported), electron partner with the magnons converted to the BdG basis."""
    from qinetic.engines import interspecies as IS
    from qinetic.models import partners as PT, vertices as V
    out, cfg = _run(tmp_path, AFM + """
[collisions]
partner = "phonons"
k_L = 1.5
k_T = 0.3
dJ = 0.3
temperatures = [1.0]
points = [[0.6, 0.0]]
N_rate = 60
sigma_rate = 0.02
N = 8
T_drag = 0.3
""")
    res = json.load(open(os.path.join(out, "collisions.json")))
    m = C.model_from_config(cfg)
    ph = PT.lattice_phonons(m, k_L=1.5, k_T=0.3)
    r = IS.carrier_rate_at(m, [0.6, 0.0], 0, IS.Bands(ph, 60), PT.striction_vertex(m, ph, 0.3, 1.0), 1.0, sigma=0.02)
    assert np.isclose(res["rates"]["total"][0][0], r["total"], rtol=1e-12)
    assert np.isclose(res["rates"]["pair"][0][0], r["pair"], rtol=1e-12) and r["pair"] > 0
    d = res["drag"]
    assert np.isclose(d["drag"], d["drag_reverse"], rtol=1e-8)
    assert d["asymmetry"] < 1e-14 and d["min_eigenvalue"] > -1e-12

    out2 = str(tmp_path / "out_el")
    inp = tmp_path / "el.toml"
    inp.write_text(AFM + """
[collisions]
partner = "electrons"
t = 1.0
mu = -2.5
J_sd = 0.2
temperatures = [0.3]
N = 8
T_drag = 0.3
""")
    assert main(["run", str(inp), "-o", out2]) == 0
    d = json.load(open(os.path.join(out2, "collisions.json")))["drag"]
    assert np.isclose(d["drag"], d["drag_reverse"], rtol=1e-8)
    assert d["asymmetry"] < 1e-14 and d["min_eigenvalue"] > -1e-12
    assert V.nambu_doubled(m).bdg
