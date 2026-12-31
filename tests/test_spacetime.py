"""engines.spacetime: the space-time (q, omega) Boltzmann equation.
Closed forms of the gray (single-rate) conserving relaxation-time model in 2D and 3D (the 3D form is Eqs. 7-8 of
C. Hua and A. J. Minnich, PRB 89, 094302 (2014)), the q -> 0 limit against time_dependent.LinearBoltzmann and
lifetimes, the Einstein relation of the relaxon diffusion constant, the exact pencil profile against the FFT, the
three solution methods against each other, and identical results for 1 and 4 workers."""
import numpy as np
import pytest

from qinetic.engines import lifetimes as LT
from qinetic.engines import spacetime as STB
from qinetic.engines import time_dependent as TD

V0, GAM, GR = 1.3, 0.7, 0.05          # speed, conserving rate, number-relaxing rate


def gray_states(dim, n):
    """One shell of an isotropic band with speed V0, measure normalized to 1."""
    st = STB.isotropic_states(np.array([1.0]), np.array([1.0]), lambda k: 0 * k, lambda k: V0 + 0 * k, n, dim)
    w = st["measure"] / st["measure"].sum()
    return st, w


def gray_operator(w, gr=GR):
    return STB.conserving_relaxation(w, GAM, "number") + np.diag(w * gr)


def gray_closed(dim, q, omega, gr=GR):
    """chi = F / (1 - GAM F), a = GAM + gr - i omega, b = q V0; F the angular average of 1/(a + i b cos)."""
    a = GAM + gr - 1j * omega
    b = q * V0
    if dim == 2:
        F = 1.0 / (a * np.sqrt(1.0 + (b / a) ** 2))
    else:
        F = np.where(b == 0, 1.0 / a, np.arctan(b / a) / np.where(b == 0, 1.0, b))
    return F / (1.0 - GAM * F)


@pytest.mark.parametrize("method", ["relaxon", "pencil", "direct"])
def test_gray_2d_closed_form(method):
    st, w = gray_states(2, 192)
    stb = STB.SpaceTimeBoltzmann(gray_operator(w), w, st["v"], workers=1)
    q = np.array([0.0, 0.05, 0.3, 1.0, 3.0])
    om = np.array([0.0, 0.2]) if method != "pencil" else np.array([0.2])
    chi = stb.response(w, w, q, om, method=method)
    ref = np.array([[gray_closed(2, qq, ww) for ww in om] for qq in q])
    assert np.allclose(chi, ref, rtol=1e-9, atol=0.0)


def test_gray_3d_hua_minnich():
    """Conserving gray model (no number relaxation): chi(q, omega) = tau A / (1 - A), A = (i / 2 Kn)
    log((omega tau + Kn + i) / (omega tau - Kn + i)) (Hua and Minnich 2014, Eqs. 7-8, gray limit)."""
    st, w = gray_states(3, 128)
    stb = STB.SpaceTimeBoltzmann(gray_operator(w, 0.0), w, st["v"], workers=1)
    tau = 1.0 / GAM
    for Kn in (0.1, 1.0, 3.0):
        q = Kn / (V0 * tau)
        for om in (0.05, 0.5, 2.0):
            A = 1j / (2 * Kn) * np.log((om * tau + Kn + 1j) / (om * tau - Kn + 1j))
            chi = stb.response(w, w, [q], [om], method="relaxon")[0, 0]
            assert abs(chi / (tau * A / (1 - A)) - 1) < 1e-8
            assert abs(chi / gray_closed(3, q, om, 0.0) - 1) < 1e-8


def test_relaxation_length_and_profile():
    """2D gray model with number relaxation: the static pole q = i / lambda, lambda = V0 / sqrt(GR (2 GAM + GR)),
    is the longest pencil length; the exact profile equals the FFT one and integrates to chi(0, 0)."""
    st, w = gray_states(2, 128)
    stb = STB.SpaceTimeBoltzmann(gray_operator(w), w, st["v"], workers=1)
    lam = V0 / np.sqrt(GR * (2 * GAM + GR))
    rl = stb.relaxation_lengths(w, w)
    assert abs(rl["longest"] / lam - 1) < 1e-9
    d = stb.relaxon_diffusion()
    assert abs(d["Gamma"] / GR - 1) < 1e-9
    assert abs(d["length"] / lam - 1) < 0.05            # diffusive estimate sqrt(D / Gamma)
    L, N = 60 * lam, 8192
    x, g = stb.profile_1d_fft(w, w, L, N)
    gx, loc = stb.profile_1d(w, w, x)
    assert loc == 0.0
    far = (np.abs(x) > 0.5 * lam) & (np.abs(x) < 6 * lam)
    # inverse DFT of the exact chi(q_m): the truncated Fourier series of a profile with a cusp at x = 0, error
    # ~ (q_max x)^-2 away from the source
    assert np.max(np.abs(g[far] / gx[far] - 1)) < 1e-3
    chi0 = stb.response(w, w, [0.0], [0.0])[0, 0].real
    assert abs(np.sum(g) * L / N / chi0 - 1) < 1e-10
    assert abs(chi0 - 1.0 / GR) < 1e-9 / GR                # number relaxes only by GR


def _conserving_random(P=40, seed=3):
    """Random W, C >= 0 with the single zero mode phi = 1 (number), velocities in +-v pairs (no drift)."""
    rng = np.random.default_rng(seed)
    W = rng.uniform(0.5, 2.0, P // 2)
    W = np.r_[W, W]
    v = rng.standard_normal((P // 2, 2))
    v = np.r_[v, -v]
    u = np.sqrt(W) / np.linalg.norm(np.sqrt(W))
    B = rng.standard_normal((P, P))
    A = B @ B.T / P + 0.3 * np.eye(P)
    Q = np.eye(P) - np.outer(u, u)
    A = Q @ A @ Q
    C = np.sqrt(W)[:, None] * A * np.sqrt(W)[None, :]
    return C, W, v


def test_q0_limit_and_einstein_relation():
    C, W, v = _conserving_random()
    stb = STB.SpaceTimeBoltzmann(C, W, v, workers=1)
    lb = TD.LinearBoltzmann(C, W, mode="eigen")
    om = np.array([0.1, 0.4, 2.0])
    for b, o in ((W, W), (W * v[:, 0], W * v[:, 0]), (W * (1 + v[:, 1] ** 2), W)):
        assert np.allclose(stb.response(o, b, [0.0], om)[0], lb.ac(o, b, om), rtol=1e-11, atol=1e-14)
    sigma = lb.dc(W * v[:, 0], W * v[:, 0])                 # number conductivity
    D = stb.relaxon_diffusion([1.0, 0.0])
    assert D["Gamma"] == 0.0 and abs(D["drift"]) < 1e-12
    assert abs(D["D"] / (sigma / W.sum()) - 1) < 1e-10     # Einstein: D = sigma / chi
    sm = stb.slowest_mode([1e-3, 1e-2], [1.0, 0.0])
    assert np.all(np.abs(sm["D"] / D["D"] - 1) < 1e-3)
    q = np.array([[0.3, 0.1], [0.0, 1.0]])
    a = stb.response(W, W, q, [0.0, 0.3], method="relaxon")
    b = stb.response(W, W, q, [0.0, 0.3], method="direct")
    assert np.allclose(a, b, rtol=1e-9)


def test_workers_identical():
    C, W, v = _conserving_random(P=60, seed=5)
    C = C + np.diag(0.01 * W)
    qx = np.linspace(-1.0, 1.0, 7)
    q = np.stack(np.meshgrid(qx, qx, indexing="ij"), -1).reshape(-1, 2)
    om = [0.0, 0.5]
    for method in ("relaxon", "direct"):
        a = STB.SpaceTimeBoltzmann(C, W, v, workers=1).response(W, W, q, om, method=method)
        b = STB.SpaceTimeBoltzmann(C, W, v, workers=4).response(W, W, q, om, method=method)
        assert np.array_equal(a, b)
    a = STB.SpaceTimeBoltzmann(C, W, v, workers=1).response(W, W, qx, [0.1, 0.2, 0.3], method="pencil")
    b = STB.SpaceTimeBoltzmann(C, W, v, workers=4).response(W, W, qx, [0.1, 0.2, 0.3], method="pencil")
    assert np.array_equal(a, b)


def test_conserved_static_profile_raises():
    st, w = gray_states(2, 32)
    stb = STB.SpaceTimeBoltzmann(gray_operator(w, 0.0), w, st["v"], workers=1)
    with pytest.raises(ValueError):
        stb.relaxation_lengths()
    assert np.isinf(stb.response(w, w, [0.0], [0.0], method="relaxon")[0, 0])


def test_lifetimes_magnons_q0_and_2d_profile():
    """Square-lattice ferromagnet magnons, Gilbert damping + Callaway normal processes + a constant rate: q -> 0
    current response = Lifetimes.conductivity; 2D point-source profile: sum rule and the C4 symmetry."""
    from qinetic.engines import channels as CH
    from qinetic.engines import magnon_interactions as MI
    fm = MI.FerromagnetQuartic.square(S=1.0, J=1.0, h=0.1)
    model = CH.ferromagnet_model(fm)
    T = 0.4
    st = LT.grid_states(model, 12, (0.0, 2.5), 0.2, shift=0.5, pad=0.0)
    life = LT.Lifetimes(st, {"normal": LT.NormalProcesses(0.3, T), "R": LT.ConstantRate(0.02),
                             "gilbert": LT.GilbertDamping(0.01)}, T=T)
    stb = STB.SpaceTimeBoltzmann.from_lifetimes(life, workers=1)
    vec = STB.lifetimes_vectors(life)
    b, o = vec["number_current"]
    chi = stb.response(o[0], b[0], [0.0], [0.0])[0, 0]
    assert abs(chi.real / life.conductivity(T, "number")[0, 0] - 1) < 1e-6
    bn, on = vec["number"]
    x, y, rho = stb.profile_2d_fft(on, bn, 40.0, 32)
    chi0 = stb.response(on, bn, [0.0], [0.0])[0, 0].real
    assert abs(rho.sum() * (40.0 / 32) ** 2 / chi0 - 1) < 1e-10
    assert np.allclose(rho, rho.T, rtol=1e-8, atol=1e-12 * np.abs(rho).max())


def test_effective_diffusion_gray_3d():
    """Conserving 3D gray model: chi(q, 0) = F / (1 - gamma F) gives D_eff / D = 3 (x / arctan x - 1) / x^2,
    x = q v / gamma."""
    st, w = gray_states(3, 128)
    stb = STB.SpaceTimeBoltzmann(gray_operator(w, 0.0), w, st["v"], workers=1)
    x = np.array([1e-3, 0.3, 1.0, 3.0])
    e = stb.effective_diffusion(w, w, x * GAM / V0)
    D = V0 ** 2 / (3 * GAM)
    assert e["Gamma"] == 0.0
    assert np.allclose(e["D_eff"] / D, 3 * (x / np.arctan(x) - 1) / x ** 2, rtol=1e-6)
