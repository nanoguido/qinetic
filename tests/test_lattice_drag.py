"""Phonon drag with lattice phonons (engines.electron_phonon.LatticeDrag2D, phonon_scattering.collision_matrix):
reduction to the continuum PhononDrag2D, momentum conservation, Onsager/Kelvin, Herring's T^3 law with the LA branch
of a force-constant lattice, decoupling of the flexural (ZA) modes at linear order, Dirac electrons (graphene:
T^3 n^(-1/2)), three-phonon (normal/umklapp) phonon relaxation on a Brillouin-zone grid and magnons with an
exchange-striction coupling."""
import numpy as np
import pytest

from qinetic.engines import electron_phonon as EP
from qinetic.engines import phonon_scattering as PS
from qinetic.engines.lifetimes import ConstantRate
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block

M, MU, C, RHO, DP = 0.5, 1.0, 0.02, 1.0, 0.05                       # as test_frohlich_drag: k_F = 1, T_BG = 0.04
TBG = 2 * C * np.sqrt(2 * M * MU)


def continuum_pair(T, gamma_e, gamma_b, n_phi=8):
    pd = EP.PhononDrag2D(M, MU, C, T, gamma_e=gamma_e, gamma_b=gamma_b, D=DP, density=RHO)
    cont = EP.ContinuumPhonons(C, density=RHO)
    st = EP.polar_phonon_states(cont, pd.h / C, pd.n_p, n_phi=n_phi)
    ch = {"boundary": ConstantRate(gamma_b)} if gamma_b else None
    ld = EP.LatticeDrag2D(EP.ParabolicBand(M, MU), st, EP.LatticeDeformationPotential(cont, DP), T,
                          phonon_channels=ch, gamma_e=gamma_e)
    return pd, ld


@pytest.mark.parametrize("gamma_e, gamma_b", [(1e-4, 1e-4), (1e2, 1e-3), (1e-3, 0.0)])
def test_reduces_to_continuum_phonon_drag(gamma_e, gamma_b):
    """One linear LA branch with the same coupling: the full 2D (q, phi) problem equals the l = 1 reduced operator
    of PhononDrag2D to rounding (the angular sums of cos^2 are exact on the polar grid)."""
    T = 0.05 * TBG
    pd, ld = continuum_pair(T, gamma_e, gamma_b)
    a, b = pd.transport(), ld.transport()
    assert np.allclose(b["L"], a["L"], rtol=1e-9, atol=1e-12 * np.abs(a["L"]).max())
    for key in ("sigma", "S_drag", "S_diff", "Pi_drag", "kappa"):
        assert np.isclose(b[key], a[key], rtol=1e-9), key
    assert np.isclose(ld.herring(), pd.herring(), rtol=1e-9)
    g = ld.phonon_decay_rate().reshape(pd.n_p, -1)
    assert np.allclose(g, pd.phonon_decay_rate()[:, None], rtol=1e-9, atol=1e-15)
    assert np.allclose(b["sigma_t"], b["sigma"] * np.eye(2), rtol=1e-9, atol=1e-12 * b["sigma"])   # isotropic
    P = np.zeros((ld.ne + ld.n_p, pd.n_e + pd.n_p))                   # projection on the l = 1 (cos) sector
    P[np.arange(pd.n_e) * ld.H, np.arange(pd.n_e)] = 1.0
    phi = np.arctan2(ld.ph.k[:, 1], ld.ph.k[:, 0])
    P[ld.ne + np.arange(ld.n_p), pd.n_e + np.arange(ld.n_p) // 8] = np.cos(phi)
    assert np.allclose(P.T @ ld.operator() @ P, pd.operator(), rtol=0, atol=1e-12 * np.abs(pd.operator()).max())
    cl = ld.transport(clamped=True)
    assert np.isclose(cl["sigma"], pd.transport(clamped=True)["sigma"], rtol=1e-9)


def _triangular(k1=1.0, directions="xy", kappa=None):
    lat = preset("triangular")
    blocks = [(i, j, a, b, spring_block(d, kL=k1)) for (i, j, a, b, d) in lat.shell(1)]
    return PS.Dynamics(build_phonons(lat, [1.0], blocks, directions=directions))


def _sound(dyn):
    om = dyn.modes(np.array([[1e-4, 0.0], [0.0, 1e-4]]))[0] / 1e-4
    return om[0, -1], om[0, 0]                                       # c_L, c_T


@pytest.fixture(scope="module")
def tri():
    dyn = _triangular()
    return dyn, _sound(dyn)


def test_operator_structure_lattice_and_dirac(tri):
    dyn, (cL, cT) = tri
    T = 0.02
    st = EP.polar_phonon_states(dyn, T / (4 * cL), 60, n_phi=12)
    ld = EP.LatticeDrag2D(EP.DiracBand(20.0, 5.0), st, EP.LatticeDeformationPotential(dyn, 0.3), T,
                          phonon_channels={"b": PS.BoundaryScattering(500.0)}, gamma_e=1e-3, harmonics=2)
    Cm = ld.operator()
    assert np.allclose(Cm, Cm.T, rtol=0, atol=1e-13 * np.abs(Cm).max())
    ev = np.linalg.eigvalsh(Cm)
    assert ev.min() > -1e-11 * ev.max()
    for ax in (0, 1):                                                # momentum conservation (k-linear final states)
        x = ld.drift(ax)
        assert np.linalg.norm(Cm @ x) < 1e-10 * np.linalg.norm(Cm) * np.linalg.norm(x)
    tr = ld.transport()
    assert np.allclose(tr["L6"], tr["L6"].T, rtol=1e-9, atol=1e-13 * np.abs(tr["L6"]).max())   # Onsager
    assert np.isclose(ld.peltier_drag(), T * ld.seebeck_drag(), rtol=1e-8)                    # Kelvin
    assert np.isclose(tr["Pi_drag"], T * tr["S_drag"], rtol=1e-9)
    assert tr["S_drag"] > 0
    assert np.allclose(tr["sigma_t"], tr["sigma"] * np.eye(2), rtol=1e-6, atol=1e-9 * tr["sigma"])  # C6 lattice


def test_lattice_la_branch_herring_t3_law(tri):
    """Force-constant triangular lattice, polar phonon grid, boundary scattering, weak coupling: S_drag (fast
    electrons) = pi^2 m D^2 tau_b T^3 / (30 n rho v_F c_L^3) with the lattice's long-wave c_L and rho = M / A_c."""
    dyn, (cL, cT) = tri
    me, kF, D, Lb = 0.01, 0.5, 0.1, 1000.0
    band = EP.ParabolicBand(me, kF ** 2 / (2 * me))
    rho = 1.0 / dyn.lattice.cell_area
    S, ref = [], []
    for T in (0.01, 0.02):
        st = EP.polar_phonon_states(dyn, T / (4 * cL), 100, n_phi=12)
        ld = EP.LatticeDrag2D(band, st, EP.LatticeDeformationPotential(dyn, D), T,
                              phonon_channels={"b": PS.BoundaryScattering(Lb)}, gamma_e=1e2)
        S.append(ld.transport()["S_drag"])
        assert np.isclose(S[-1], ld.herring(), rtol=1e-5)
        ref.append(EP.drag_thermopower_low_T(T, band, D, rho, cL, Lb / cL))
        assert np.isclose(S[-1], ref[-1], rtol=1e-2), (T, S[-1] / ref[-1])
    assert abs(np.log(S[1] / S[0]) / np.log(2) - 3) < 0.02


def test_flexural_modes_do_not_couple_at_linear_order():
    """Flat sheet (z -> -z): ZA modes have q . e = 0, g = 0 exactly; with boundary scattering the drag of the xyz
    model equals the in-plane (xy) model."""
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    d3 = PS.Dynamics(build_phonons(lat, [1.0], blocks + PS.flexural_blocks(lat, 0.3), directions="xyz"))
    d2 = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    T, cL = 0.02, np.sqrt(3.0)
    band = EP.ParabolicBand(0.02, 0.5 ** 2 / 0.04)
    out = []
    for dyn in (d3, d2):
        st = EP.polar_phonon_states(dyn, T / (4 * cL), 60, n_phi=12)
        cp = EP.LatticeDeformationPotential(dyn, 0.2)
        if dyn is d3:
            zw = np.sum(np.abs(cp.source.unflatten(st.u)[..., 2]) ** 2, axis=-1)
            g2 = cp.g2(st)
            assert np.any(zw > 0.999)
            assert np.max(g2[zw > 0.999]) <= 1e-14 * np.max(g2)
        ld = EP.LatticeDrag2D(band, st, cp, T, phonon_channels={"b": PS.BoundaryScattering(300.0)}, gamma_e=1e-2)
        out.append(ld.transport())
    assert np.isclose(out[0]["S_drag"], out[1]["S_drag"], rtol=1e-9)
    assert np.isclose(out[0]["sigma"], out[1]["sigma"], rtol=1e-9)


def test_dirac_t3_and_inverse_sqrt_density():
    """Chiral Dirac band + LA continuum + boundaries, weak coupling: Herring's S ~ T^3 n^(-1/2) closed form."""
    c, rho, D, vF, Lb = 0.02, 1.0, 0.002, 1.0, 200.0              # gamma_pe / gamma_b ~ 5e-3, T ~ 0.01 T_BG
    cont = EP.ContinuumPhonons(c, density=rho)
    S = {}
    for mu in (0.5, 1.0):
        band = EP.DiracBand(vF, mu)
        for T in (2e-4, 4e-4):
            st = EP.polar_phonon_states(cont, T / (4 * c), 100, n_phi=8)
            ld = EP.LatticeDrag2D(band, st, EP.LatticeDeformationPotential(cont, D), T,
                                  phonon_channels={"b": ConstantRate(c / Lb)}, gamma_e=1.0, degeneracy=4)
            S[mu, T] = ld.herring()
            ref = EP.drag_thermopower_low_T(T, band, D, rho, c, Lb / c, degeneracy=4)
            assert np.isclose(S[mu, T], ref, rtol=1e-2), (mu, T, S[mu, T] / ref)
    assert abs(np.log(S[1.0, 4e-4] / S[1.0, 2e-4]) / np.log(2) - 3) < 0.03
    assert np.isclose(S[0.5, 2e-4] / S[1.0, 2e-4], 2.0, rtol=2e-2)              # S ~ 1/k_F ~ n^(-1/2)


@pytest.fixture(scope="module")
def grid_problem():
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=2.0)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=1.0)) for (i, j, a, b, d) in lat.shell(2)]
    dyn = PS.Dynamics(build_phonons(lat, [1.0], blocks, directions="xy"))
    st = PS.grid_states(dyn, 9, sigma=0.3)
    ch = PS.three_phonon_channels(st, dyn, PS.cubic_bonds(lat, {1: 6.0, 2: 3.0}))
    return dyn, st, ch


def test_collision_matrix_forms(grid_problem):
    dyn, st, ch = grid_problem
    T = 0.8
    b = PS.BoundaryScattering(20.0)
    full_b = PS.collision_matrix(st, {"b": b}, T, "full")
    assert np.allclose(full_b, PS.collision_matrix(st, {"b": b}, T, "rta"), rtol=1e-12)
    chs = dict(ch, b=b)
    S = PS.collision_matrix(st, chs, T, "full")
    assert np.allclose(S, S.T, rtol=0, atol=1e-12 * np.abs(S).max())
    Nn = PS.collision_matrix(st, {"normal": ch["normal"]}, T, "full")
    assert np.linalg.norm(Nn @ st.q) < 1e-8 * np.linalg.norm(Nn) * np.linalg.norm(st.q)   # normal: momentum
    Cal = PS.collision_matrix(st, chs, T, "callaway")
    assert np.allclose(Cal, Cal.T, rtol=0, atol=1e-12 * np.abs(Cal).max())
    rates = {n: c.at(T).rates(st) if hasattr(c, "at") else c.rates(st) for n, c in chs.items()}
    nb = 1 / np.expm1(st.E / T)
    mwR = st.m * nb * (1 + nb) * (rates["umklapp"] + rates["b"])
    assert np.allclose(Cal @ st.q, mwR[:, None] * st.q, rtol=1e-8, atol=1e-10 * np.abs(Cal @ st.q).max())


def test_umklapp_limits_drag_on_a_zone_grid(grid_problem):
    """Brillouin-zone grid with the full three-phonon operator: umklapp processes take phonon momentum away and
    reduce S_drag; normal processes alone with boundaries give the larger drag; momentum conservation of C."""
    dyn, st, ch = grid_problem
    T = 0.8
    band = EP.ParabolicBand(0.1, 1.0 ** 2 / 0.2)
    cp = EP.LatticeDeformationPotential(dyn, 0.5)
    b = PS.BoundaryScattering(30.0)
    res = {}
    for name, chs, meth in (("normal", {"normal": ch["normal"], "b": b}, "full"),
                            ("all", dict(ch, b=b), "full"), ("callaway", dict(ch, b=b), "callaway")):
        ld = EP.LatticeDrag2D(band, st, cp, T, phonon_channels=chs, gamma_e=0.05, method=meth, window=20.0)
        res[name] = ld.transport()
        assert np.allclose(res[name]["L6"], res[name]["L6"].T, rtol=1e-8, atol=1e-12 * np.abs(res[name]["L6"]).max())
    x = ld.drift(0)
    Cm = ld.operator()
    assert np.linalg.norm(Cm @ x) < 1e-10 * np.linalg.norm(Cm) * np.linalg.norm(x)
    assert 0 < res["all"]["S_drag"] < res["normal"]["S_drag"]
    assert res["callaway"]["S_drag"] > 0


def test_magnon_phonon_drag_exchange_striction():
    """Thermal magnons (Bose, gap) dragged by LA phonons through exchange striction: symmetric positive operator,
    momentum conservation, Onsager and Kelvin."""
    c, T = 0.05, 0.1
    cont = EP.ContinuumPhonons(c, density=1.0)
    band = EP.ParabolicBand(1.0, 0.0, gap=0.05, stats="bose")
    st = EP.polar_phonon_states(cont, T / (4 * c), 80, n_phi=8)
    ld = EP.LatticeDrag2D(band, st, EP.ExchangeStriction(cont, beta=2.0, mass=1.0), T,
                          phonon_channels={"b": ConstantRate(1e-3)}, gamma_e=1e-3, window=20.0)
    Cm = ld.operator()
    assert np.allclose(Cm, Cm.T, rtol=0, atol=1e-13 * np.abs(Cm).max())
    assert np.linalg.eigvalsh(Cm).min() > -1e-11 * np.abs(Cm).max()
    x = ld.drift(0)
    assert np.linalg.norm(Cm @ x) < 1e-10 * np.linalg.norm(Cm) * np.linalg.norm(x)
    tr = ld.transport()
    assert np.allclose(tr["L6"], tr["L6"].T, rtol=1e-9, atol=1e-13 * np.abs(tr["L6"]).max())
    assert np.isclose(ld.peltier_drag(), T * ld.seebeck_drag(), rtol=1e-8)
    assert tr["S_drag"] > 0
