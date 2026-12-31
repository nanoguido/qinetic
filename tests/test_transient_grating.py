"""Transient gratings with the space-time Boltzmann equation (experiments/transient_grating.py): closed forms
(Fuchs-Sondheimer limits, Maznev suppression A(q Lambda) of a ballistic group in a diffusive reservoir, the gray
diffusion pole), the Fourier limit of the silicon phonon grating, and parallel = serial."""
import math

import numpy as np
import pytest

from qinetic.engines import spacetime as STB
from qinetic.experiments import transient_grating as TG, three_omega as TO


def test_fuchs_sondheimer_limits():
    """S(delta) -> 1 - 3 / (8 delta) for thick films, (3/4) delta [ln(1/delta) + 0.4228] for thin ones
    (Sondheimer, Adv. Phys. 1, 1 (1952), Eqs. for k >> 1 and k << 1); continuous at the switch delta = 50."""
    assert TG.fuchs_sondheimer(200.0) == pytest.approx(1 - 3 / 1600, rel=1e-12)
    d = 1e-3
    assert TG.fuchs_sondheimer(d) == pytest.approx(0.75 * d * (math.log(1 / d) + 0.4228), rel=2e-3)
    assert TG.fuchs_sondheimer(50.0 * (1 - 1e-12)) == pytest.approx(TG.fuchs_sondheimer(50.0 * (1 + 1e-12)), rel=1e-12)
    s = TG.fuchs_sondheimer(np.logspace(-4, 3, 40))
    assert np.all(np.diff(s) > 0) and np.all((s > 0) & (s < 1))


def test_maznev_suppression():
    x = np.array([1e-4, 0.5, 2.0, 1e3])
    A = TG.maznev_suppression(x)
    assert A[0] == pytest.approx(1.0, abs=1e-8)
    assert A[1] == pytest.approx(3 / 0.25 * (1 - math.atan(0.5) / 0.5), rel=1e-12)
    assert A[3] == pytest.approx(3 / x[3] ** 2 * (1 - math.pi / 2 / x[3] + 1 / x[3] ** 2), rel=1e-9)   # arctan x = pi/2 - 1/x + ..


def test_two_group_is_maznev_closed_form():
    """Ballistic group (C_b = 1e-4, Lambda_b = 1) in a diffusive reservoir (C_r = 1, Lambda_r = 1e-3):
    kappa_eff = kappa_r + kappa_b A(q Lambda_b) (Maznev, Johnson and Nelson, PRB 84, 195206 (2011))."""
    stb, w = TG.two_group_kappa(1.0, 1e-3, 1e-4, 1.0, n_angles=48)
    q = np.array([0.1, 0.3, 1.0, 3.0, 10.0])
    e = stb.effective_diffusion(w, w, q)
    ref = (1e-3 / 3 + 1e-4 / 3 * TG.maznev_suppression(q)) / w.sum()
    assert np.max(np.abs(e["D_eff"] / ref - 1)) < 1e-3


def test_gray_trace_decays_at_the_diffusion_pole():
    """Gray 3D energy-conserving medium: the fitted decay of the grating trace is the pole gamma (1 - x cot x)
    (tutorial 64) for q v / gamma < 1, and D q^2 for q -> 0."""
    st = STB.isotropic_states(np.array([1.0]), np.array([1.0]), lambda k: 0 * k, lambda k: 1 + 0 * k, 48, 3)
    w = st["measure"] / st["measure"].sum()
    stb = STB.SpaceTimeBoltzmann(STB.conserving_relaxation(w, 1.0, "number"), w, st["v"])
    for x in (0.05, 0.3):
        t = np.linspace(0, 4 / (x ** 2 / 3), 400)
        tr, _ = TG.grating_trace(stb, w, w, x, t)
        assert tr[0] == pytest.approx(1.0, rel=1e-10)
        assert TG.fit_decay(t, tr) == pytest.approx(1 - x / math.tan(x), rel=2e-3)


def test_silicon_fourier_limit_and_suppression():
    """MHS silicon (three_omega.SILICON), bulk: the relaxon diffusivity times C is kappa_RTA; long gratings recover
    it, short ones fall below (Johnson et al., PRL 110, 025901 (2013)); the membrane lowers the long-period value."""
    pg = TG.phonon_grating(T=300.0, n_k=12, n_angles=6)
    D = pg.solver.relaxon_diffusion()["D"] * 1e-3                   # um^2/ns -> m^2/s
    assert D * pg.C == pytest.approx(pg.kappa_rta, rel=1e-8)
    k, _ = pg.kappa_eff(np.array([1e-6, 5e-6, 1e-3]))
    assert k[2] == pytest.approx(pg.kappa_rta, rel=2e-3)
    assert k[0] < k[1] < k[2]
    pm = TG.phonon_grating(T=300.0, membrane=400e-9, n_k=12, n_angles=6)
    assert pm.kappa_rta < 0.9 * pg.kappa_rta
    cf = sum(a for a, _ in TO.kappa_branches_closed_form(TO.SILICON, 300.0, n=12, method="rta"))
    assert pg.kappa_rta == pytest.approx(cf, rel=1e-10)              # same midpoint radial grid


def test_grating_decay_parallel_equals_serial():
    pg = TG.phonon_grating(T=300.0, n_k=8, n_angles=4)
    L = np.array([2e-6, 5e-6, 1e-5])
    a = TG.grating_decay(pg.solver, pg.w, pg.w, L, 1e-6, 1e-9, workers=1)
    b = TG.grating_decay(pg.solver, pg.w, pg.w, L, 1e-6, 1e-9, workers=3)
    for key in ("D_eff", "rate_static", "rate_fit"):
        assert np.array_equal(a[key], b[key])
