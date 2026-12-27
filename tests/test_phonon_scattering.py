"""Phonon lifetimes (engines.phonon_scattering): Tamura mass disorder, Casimir boundary scattering, three-phonon
normal/umklapp scattering and the lattice thermal conductivity (RTA, Callaway, full linearized Boltzmann).
Model: in-plane phonons of the square lattice with nearest (k1 = 2) and next-nearest (k2 = 1) central springs,
m = 1: isotropic long-wavelength elasticity, c_L = sqrt(k1 + k2) = sqrt 3, c_T = sqrt(k2) = 1."""
import warnings

import numpy as np
import pytest

from qinetic.engines import phonon_scattering as PS
from qinetic.engines.lifetimes import Lifetimes
from qinetic.models.lattice import preset
from qinetic.models.phonons import build_phonons, spring_block

CL, CT = np.sqrt(3.0), 1.0


def _model(k1=2.0, k2=1.0):
    lat = preset("square")
    blocks = [(i, j, a, b, spring_block(d, kL=k1)) for (i, j, a, b, d) in lat.shell(1)] + \
             [(i, j, a, b, spring_block(d, kL=k2)) for (i, j, a, b, d) in lat.shell(2)]
    return build_phonons(lat, [1.0], blocks, directions="xy")


@pytest.fixture(scope="module")
def dyn():
    return PS.Dynamics(_model())


@pytest.fixture(scope="module")
def small():
    """N = 9 grid with its three-phonon triples (cubic constants 6 and 3 on the two shells)."""
    d = PS.Dynamics(_model())
    st = PS.grid_states(d, 9, sigma=0.3)
    bonds = PS.cubic_bonds(d.lattice, {1: 6.0, 2: 3.0})
    return d, st, bonds, PS.ThreePhononTriples(st, d, bonds)


def test_dynamics_matches_the_bdg_model(dyn):
    m = _model()
    rng = np.random.default_rng(1)
    for k in rng.uniform(-np.pi, np.pi, (5, 2)):
        ref = np.sort(np.linalg.eigvals(m.species.metric @ m.H(k)).real)[m.dim // 2:]
        assert np.allclose(dyn.modes(k)[0][0], ref, atol=1e-10)
    om, _, v = dyn.modes(np.array([[1e-4, 0.0], [0.0, 1e-4], [1e-4 / np.sqrt(2), 1e-4 / np.sqrt(2)]]))
    assert np.allclose(om / 1e-4, [[CT, CL]] * 3, rtol=1e-6)                # isotropic sound velocities
    assert np.allclose(np.linalg.norm(v, axis=2), [[CT, CL]] * 3, rtol=1e-6)


def test_fold_and_bonds(dyn):
    assert np.allclose(dyn.fold([[1.5 * np.pi, 0.2]]), [[-0.5 * np.pi, 0.2]])
    bonds = PS.cubic_bonds(dyn.lattice, {1: 1.0, 2: 0.5})
    assert len(bonds) == 4                                                   # 2 nearest + 2 next-nearest, once


def test_tamura_grid_c4_identity(dyn):
    """On the C4-symmetric grid, sum_l' m' w' e'e'^dag delta(w - w') is proportional to 1: the Tamura rate is
    (pi/4) g w A_c sum_l' m' w' delta(w - w') for every mode (exact)."""
    st = PS.grid_states(dyn, 24, sigma=0.15)
    g = 0.03
    r = PS.TamuraChannel(dyn, g).rates(st)
    K = st.kernel()
    ref = 0.25 * np.pi * g * st.E * st.cell_area * (K @ (st.m * st.E))
    assert np.allclose(r, ref, rtol=1e-10)
    assert np.allclose(PS.TamuraChannel(dyn, g, chunk=37).rates(st), r, rtol=1e-12)


def test_tamura_shell_rayleigh_law(dyn):
    """Exact shells: 1/tau = (pi/4) g w^2 DOS(w) at any w (C4), and (g A_c / 8) w^3 (1/c_L^2 + 1/c_T^2) at low w."""
    g = 0.05
    for w in (0.01, 0.5, 1.0):
        st = PS.shell_states(dyn, w, [0, 1], n_phi=128)
        r = PS.TamuraChannel(dyn, g).rates(st)
        dos = st.cell_area * st.m.sum()
        assert np.allclose(r, 0.25 * np.pi * g * w ** 2 * dos, rtol=1e-9)
        if w < 0.05:
            assert np.allclose(r, PS.tamura_debye_2d(w, g, 1.0, [CL, CT]), rtol=1e-4)


def test_isotope_g():
    assert PS.isotope_g([28, 29, 30], [1, 0, 0]) == 0.0
    assert np.isclose(PS.isotope_g([1.0, 3.0], [0.5, 0.5]), 0.25)


def test_casimir_t2_law(dyn):
    for T in (0.005, 0.01):
        st = PS.box_states(dyn, K=20 * T / CT, n=240)
        for p in (0.0, 0.5):
            ch = PS.BoundaryScattering(100.0, specularity=p)
            k = PS.thermal_conductivity(st, {"b": ch}, T, "rta")
            assert np.isclose(k[0, 0], PS.casimir_kappa_2d(T, 100.0, [CL, CT], p), rtol=2e-3)
            assert np.isclose(k[0, 0], k[1, 1], rtol=1e-10) and abs(k[0, 1]) < 1e-12 * k[0, 0]


def test_diagonal_channels_full_is_rta(dyn):
    st = PS.grid_states(dyn, 11, sigma=0.3)
    ch = {"b": PS.BoundaryScattering(30.0, 0.2)}
    for T in (0.3, 3.0):
        assert np.allclose(PS.thermal_conductivity(st, ch, T, "full"), PS.thermal_conductivity(st, ch, T, "rta"),
                           rtol=1e-10)


def test_cubic_vertex_against_real_space(dyn):
    """Psi from the Fourier formula = (1/N) sum over a periodic N x N supercell of sum_b lambda s1 s2 s3, with s_i the
    bond stretches of the plane-wave displacements u_i(R) = e_i e^{i k_i.R} / sqrt(m)."""
    bonds = PS.cubic_bonds(dyn.lattice, {1: 6.0, 2: -3.0})
    N = 7
    b1, b2 = dyn.lattice.b1, dyn.lattice.b2
    ks = [(2 * b1 + 3 * b2) / N, (-5 * b1 + 1 * b2) / N]
    ks.append(-(ks[0] + ks[1]) + b1)                                         # k1 + k2 + k3 = G (umklapp)
    br = (0, 1, 1)
    Rs = np.array([[i, j] for i in range(N) for j in range(N)], float)
    fields = []
    for kq, s in zip(ks, br):
        e = dyn.modes(kq)[1][0][:, s]
        fields.append(lambda n, e=e, kq=kq: e[None, :] * np.exp(1j * (n @ kq))[:, None])
    tot = 0.0
    for i, j, n1, n2, lam in bonds:
        d = dyn.lattice.bond_vector(i, j, n1, n2); eb = d / np.linalg.norm(d)
        s = [(u(Rs + [n1, n2]) - u(Rs)) @ eb for u in fields]
        tot += lam * np.sum(s[0] * s[1] * s[2])
    assert np.isclose(PS.cubic_vertex(dyn, bonds, ks, br), tot / N ** 2, rtol=1e-10)


def test_three_phonon_operator_structure(small):
    d, st, bonds, tr = small
    assert tr.umklapp.any() and (~tr.umklapp).any()
    T = 1.5
    for proc in ("normal", "umklapp", "all"):
        C = tr.matrix(T, proc)
        Om = tr.matrix(T, proc, symmetric=True)
        assert np.allclose(Om, Om.T, atol=1e-12 * np.abs(Om).max())
        assert np.linalg.eigvalsh(Om).min() > -1e-10 * np.abs(Om).max()
        assert np.allclose(np.diag(C), tr.rates(T, proc), rtol=1e-12)
        S = PS._similarity(st, T)
        assert np.allclose(S[:, None] * C / S[None, :], Om, atol=1e-12 * np.abs(Om).max())
    # normal processes conserve crystal momentum: C_N q = 0; umklapp processes do not
    CN, CU = tr.matrix(T, "normal"), tr.matrix(T, "umklapp")
    q = st.q[:, 0]
    assert np.linalg.norm(CN @ q) < 1e-12 * np.linalg.norm(CN) * np.linalg.norm(q)
    assert np.linalg.norm(CU @ q) > 1e-3 * np.linalg.norm(CU) * np.linalg.norm(q)
    assert np.allclose(tr.rates(T, "all"), tr.rates(T, "normal") + tr.rates(T, "umklapp"))


def test_sinh_weights_are_the_bose_factors_on_shell():
    """Chaput's 1/sinh weights equal the golden-rule Bose factors when w_a = w_b + w_c:
    2 s_a / (2 s_b 2 s_c) = 1 + n_b + n_c and 2 s_b / (2 s_a 2 s_c) = n_c - n_a  (s = sinh(w/2T))."""
    T, wb, wc = 0.7, 0.4, 1.3
    wa = wb + wc
    n = lambda w: 1.0 / np.expm1(w / T)
    ls = lambda w: PS._log2sinh(w / T)
    assert np.isclose(np.exp(ls(wa) - ls(wb) - ls(wc)), 1 + n(wb) + n(wc), rtol=1e-13)
    assert np.isclose(np.exp(ls(wb) - ls(wa) - ls(wc)), n(wc) - n(wa), rtol=1e-13)


def test_single_mode_rate_against_golden_rule(small):
    """1/tau of single modes by a direct sum over k' and branches (golden rule of Togo et al. 2015, with the 1/sinh
    form of the Bose factors), the vertex computed mode by mode with cubic_vertex: checks the triple bookkeeping,
    momentum conservation and the prefactor pi/8N.  A coalescence with an equal phonon (k' = k, s' = s) counts
    twice (it changes n_k by two)."""
    d, st, bonds, tr = small
    T, sig = 1.3, st.sigma
    N = st.N
    rates = tr.rates(T)
    ls = lambda w: PS._log2sinh(w / T)
    gauss = lambda x: np.exp(-0.5 * (x / sig) ** 2) / (np.sqrt(2 * np.pi) * sig) if abs(x) < 5 * sig else 0.0
    for l in (3, 40, 101):
        k, s, w = st.k[l], st.band[l], st.E[l]
        tot = 0.0
        for i1 in range(N):
            for i2 in range(N):
                kp = (i1 * d.lattice.b1 + i2 * d.lattice.b2) / N
                for kq, sign in ((k - kp, -1), (k + kp, +1)):
                    if np.linalg.norm(d.fold(kp)) < 1e-9 or np.linalg.norm(d.fold(kq)) < 1e-9:
                        continue
                    wp, wq = d.modes(kp)[0][0], d.modes(kq)[0][0]
                    same = np.linalg.norm(d.fold(kp - k)) < 1e-9
                    for t in range(2):
                        for u in range(2):
                            if sign < 0:          # decay k -> k' + k''
                                dl = gauss(w - wp[t] - wq[u])
                                fac = np.exp(ls(w) - ls(wp[t]) - ls(wq[u]))                 # 1 + n' + n''
                                conj = (False, True, True)
                            else:                 # coalescence k + k' -> k''
                                dl = gauss(w + wp[t] - wq[u])
                                fac = 2 * np.exp(ls(w) - ls(wp[t]) - ls(wq[u]))             # 2 (n' - n'')
                                fac *= 2 if (same and t == s) else 1
                                conj = (False, False, True)
                            if dl == 0.0:
                                continue
                            psi = PS.cubic_vertex(d, bonds, [k, kp, kq], [s, t, u], conj)
                            tot += np.abs(psi) ** 2 / (w * wp[t] * wq[u]) * fac * dl
        ref = np.pi / (8 * N * N) * tot
        assert np.isclose(rates[l], ref, rtol=1e-10), (l, rates[l], ref)


def test_conductivity_identities(small):
    d, st, bonds, tr = small
    T = 1.0
    chs = {"normal": PS.ThreePhononChannel(tr, processes="normal"),
           "umklapp": PS.ThreePhononChannel(tr, processes="umklapp"),
           "isotopes": PS.TamuraChannel(d, 0.05), "boundary": PS.BoundaryScattering(50.0)}
    rta = PS.thermal_conductivity(st, chs, T, "rta")
    full = PS.thermal_conductivity(st, chs, T, "full")
    cal = PS.thermal_conductivity(st, chs, T, "callaway")
    assert np.allclose(rta, rta.T) and np.isclose(rta[0, 0], rta[1, 1])
    assert np.isclose(full[0, 0], full[1, 1], rtol=1e-8)
    # Lifetimes (Matthiessen sum, RTA) gives the same tensor
    lt = Lifetimes(st, {n: (c.at(T) if hasattr(c, "at") else c) for n, c in chs.items()})
    assert np.allclose(lt.conductivity(T, "heat", full=False), rta, rtol=1e-12)
    # variational lower bound (Ziman): kappa_full >= (b.z)^2 / z.Om.z with the RTA trial z = D^-1 b
    S = PS._similarity(st, T)
    Om = PS.symmetric_operator(st, chs, T)
    b = S * st.E / T * st.v[:, 0]
    z = b / np.diag(Om)
    assert full[0, 0] >= np.mean(st.m) * (b @ z) ** 2 / (z @ Om @ z) * (1 - 1e-10)
    assert np.isclose(np.mean(st.m) * b @ np.linalg.solve(Om, b), full[0, 0], rtol=1e-8)
    # Callaway without normal processes is the RTA
    noN = {n: c for n, c in chs.items() if n != "normal"}
    assert np.allclose(PS.thermal_conductivity(st, noN, T, "callaway"), PS.thermal_conductivity(st, noN, T, "rta"))
    # normal processes are resistive in the RTA only: full and Callaway exceed it
    assert full[0, 0] > rta[0, 0] and cal[0, 0] > rta[0, 0]
    # dominant normal processes: drift limits.  Callaway -> the resistive rates acting on the drift (diagonal);
    # full -> the drift with the full resistive operator (q.Omega_R.q): different, Callaway drops the momentum the
    # resistive processes give back to the drift
    R = {n: c for n, c in chs.items() if n != "normal"}
    for s in (1e4, 1e6):
        big = dict(chs, normal=PS.ThreePhononChannel(tr, processes="normal", scale=s))
        kf = PS.thermal_conductivity(st, big, T, "full")[0, 0]
        kc = PS.thermal_conductivity(st, big, T, "callaway")[0, 0]
        print(s, kf, PS.drift_conductivity(st, R, T)[0, 0], kc, PS.drift_conductivity(st, R, T, False)[0, 0])
    assert np.isclose(kc, PS.drift_conductivity(st, R, T, offdiagonal=False)[0, 0], rtol=1e-4)
    assert np.isclose(kf, PS.drift_conductivity(st, R, T)[0, 0], rtol=1e-4)
    # normal processes alone conserve the heat current: kappa is infinite
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isinf(PS.thermal_conductivity(st, {"normal": chs["normal"]}, T, "full")[0, 0])


def test_classical_limit_one_over_T(small):
    """T >> omega_max: n -> T/w, rates ~ T, C -> 1, kappa ~ 1/T (RTA and full)."""
    d, st, bonds, tr = small
    ch = {"all": PS.ThreePhononChannel(tr)}
    assert np.all(tr.rates(40.0) > 0)
    for method in ("rta", "full"):
        k40, k80 = (PS.thermal_conductivity(st, ch, T, method)[0, 0] * T for T in (40.0, 80.0))
        assert np.isclose(k40, k80, rtol=2e-3), (method, k40, k80)
