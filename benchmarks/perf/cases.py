"""Timing cases: one representative calculation per heavy engine.  Each case has a setup (model, states, grids:
done once per process) and a list of points (temperatures) computed one after the other; the points are what the
4-node runs share out (benchmarks/perf/run.py --part k --parts 4).

    case                 engine                                   one point
    lifetimes_full       lifetimes.Lifetimes (impurities, Gilbert,  full (non-RTA) heat conductivity of the
                         normal processes)                          Neel honeycomb AFM on a grid
    four_magnon_afm      magnon_interactions.AntiferromagnetQuartic  four-magnon collision operator (all processes)
    three_phonon         phonon_scattering                           full Boltzmann lattice conductivity (N, U,
                                                                     Tamura, boundary)
    extrinsic            extrinsic_nonlinear.ExtrinsicNonlinear      second-order heat coefficients (Born, full)
    ac_response          ac_response                                 sigma(omega) of a Haldane metal + 2nd order
    time_dependent       time_dependent.NonlinearBoltzmann           four-magnon thermalization of a pumped gas

Sizes: SIZE[case] (k grid N), multiplied by --scale (default 1).  Every point returns its numbers (flattened), so
run.py can check that every way of running gives the same results."""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIZE = dict(lifetimes_full=44, four_magnon_afm=10, three_phonon=32, extrinsic=13, ac_response=180, time_dependent=26)
POINTS = [0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.45]          # temperatures (J / k_B)


def flat(x):
    """Every number of a nested result (dicts by sorted key, arrays raveled, complex as re, im)."""
    if isinstance(x, dict):
        return [v for k in sorted(x, key=str) if k != "run" for v in flat(x[k])]
    if isinstance(x, (list, tuple)):
        return [v for y in x for v in flat(y)]
    a = np.asarray(x)
    if a.dtype == object:
        return [v for y in a.ravel() for v in flat(y)]
    if np.iscomplexobj(a):
        return list(np.c_[a.real.ravel(), a.imag.ravel()].ravel())
    if a.dtype.kind in "fiu":
        return [float(v) for v in a.ravel()]
    return []


def _afm(bdg=False):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    from qinetic.inputs import config as C
    with open(os.path.join(ROOT, "tutorials", "47_microscopic_lifetimes", "input.toml"), "rb") as f:
        cfg = tomllib.load(f)
    cfg["model"] = dict(cfg["model"], bdg=bdg)
    return C.model_from_config(cfg)


# ---------------------------------------------------------------- lifetimes, full operator
def lifetimes_full(N):
    from qinetic.engines import impurity as IM
    from qinetic.engines import lifetimes as LT
    model = _afm()
    st = LT.grid_states(model, N, (0.0, np.inf), 0.3)

    def point(T):
        imps = IM.site_impurities(model, 0.02, 0.5)
        ch = {f"impurity {i}": c for i, c in enumerate(imps)}
        ch.update(gilbert=LT.GilbertDamping(0.01), normal=LT.NormalProcesses(0.5, T))
        life = LT.Lifetimes(st, ch, T=T)
        return life.conductivity(T, "heat", full=True)
    return point


# ---------------------------------------------------------------- four magnons, Neel honeycomb AFM
def four_magnon_afm(N):
    from qinetic.engines import lifetimes as LT
    from qinetic.engines import magnon_interactions as MI
    cfg = {"model": {"S": 1.0, "quantum_anisotropy": True},
           "lattice": {"a1": [np.sqrt(3), 0.0], "a2": [np.sqrt(3) / 2, 1.5], "sites": [[0.0, 0.0], [0.0, -1.0]],
                       "names": ["A", "B"], "spins": [1, -1]},
           "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": 0.3, "shell": 2}],
           "anisotropy": {"K": -0.1}, "field": {"Bz": 0.0}}
    hc = MI.AntiferromagnetQuartic.from_config(cfg)
    st = LT.grid_states(hc.quadratic_model(), N, (0, np.inf), 0.3, shift=0.5)
    return lambda T: hc.process_matrix(st, T, 0.3)


# ---------------------------------------------------------------- three phonons
def three_phonon(N):
    from qinetic.engines import phonon_scattering as PS
    from qinetic.models.lattice import preset
    from qinetic.models.phonons import build_phonons, spring_block
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    d = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    st = PS.grid_states(d, N, sigma=0.3)
    tr = PS.ThreePhononTriples(st, d, PS.cubic_bonds(d.lattice, {1: 6.0, 2: 3.0}))

    def point(T):
        chs = {"normal": PS.ThreePhononChannel(tr, processes="normal"),
               "umklapp": PS.ThreePhononChannel(tr, processes="umklapp"),
               "isotopes": PS.TamuraChannel(d, 0.05), "boundary": PS.BoundaryScattering(50.0)}
        return PS.thermal_conductivity(st, chs, 2.0 * T, "full")
    return point


# ---------------------------------------------------------------- extrinsic second order
def extrinsic(N):
    from qinetic.engines import extrinsic_nonlinear as EX
    from qinetic.engines import impurity as IM
    from qinetic.engines.kinetic import QKTGrid
    model = _afm()
    g = QKTGrid(model, N=N)
    ex = EX.ExtrinsicNonlinear(EX.Bands.from_grid(g), IM.site_impurities(model, 0.02, 0.4, 0.4), 0.3, n_cauchy=10)
    return lambda T: ex.coefficients([T], ("heat",), ("full",))["full"]


# ---------------------------------------------------------------- finite frequency
def ac_response(N):
    from qinetic.engines import ac_response as AC
    from qinetic.engines.kinetic import QKTGrid
    from qinetic.inputs import config as C
    t2 = 0.1
    cfg = {"model": {"name": "Haldane metal", "hamiltonian": "quadratic", "statistics": "fermi", "mu": 0.9},
           "lattice": {"type": "honeycomb"},
           "onsite": [{"site": 0, "eps": 0.2}, {"site": 1, "eps": -0.2}],
           "hopping": [{"bonds": [[0, 1, 0, 0, -1.0], [0, 1, -1, 1, -1.0], [0, 1, 0, 1, -1.0]]},
                       {"bonds": [[0, 0, 1, 0, 0.0, t2], [0, 0, -1, 1, 0.0, t2], [0, 0, 0, -1, 0.0, t2],
                                  [1, 1, 1, 0, 0.0, -t2], [1, 1, -1, 1, 0.0, -t2], [1, 1, 0, -1, 0.0, -t2]]}],
           "charges": {"charge": [1, 1]}}
    g = QKTGrid(C.model_from_config(cfg), N=N)
    w = np.linspace(0.0, 6.0, 241)

    def point(T):
        T = 0.1 * T
        lin = AC.linear_ac(g, w, T, 4.0, "charge", "electric", gamma=0.1)["sigma"]
        sec = [AC.second_order_ac_tensor(g, x, T, 4.0, "charge", drive="electric", gamma=0.1)["2w"]
               for x in w[::40]]
        return [lin, sec]
    return point


# ---------------------------------------------------------------- time-dependent kinetics
def time_dependent(N):
    from qinetic.engines import channels as CH
    from qinetic.engines import lifetimes as LT
    from qinetic.engines import magnon_interactions as MI
    from qinetic.engines import time_dependent as TD
    fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
    st = LT.grid_states(CH.ferromagnet_model(fm), N, (0.0, 1.6), 0.2, shift=0.5, pad=0.0)
    t = np.linspace(0.0, 600.0, 13)

    def point(T):
        T = 0.4 * T
        n0 = MI.bose(st.E, T) + 0.4 * np.exp(-0.5 * ((st.E - 1.0) / 0.1) ** 2)
        Tp, mup = TD.thermal_fit(st.E, n0, 1.0)
        nb = TD.NonlinearBoltzmann(st.E, np.ones(st.P), st.m)
        nb.add(TD.four_magnon_processes(fm, st, scale=50.0, balance_T=Tp))
        return nb.evolve(n0, t, rtol=1e-10)[-1]
    return point


CASES = dict(lifetimes_full=lifetimes_full, four_magnon_afm=four_magnon_afm, three_phonon=three_phonon,
             extrinsic=extrinsic, ac_response=ac_response, time_dependent=time_dependent)
