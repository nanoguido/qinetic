"""Orbital torque of a p-orbital ferromagnet with exchange and atomic spin-orbit coupling lambda L.S
(qinetic.engines.orbital_torque): lambda = 0 gives no torque (exactly), the torque is linear and odd in lambda at
small lambda (Go and Lee, PRR 2, 013177 (2020)), the large-lambda j = 1/2 doublet is the spin Rashba ferromagnet
of engines.torques with alpha' = 2 alpha/3, Delta' = -Delta/3 (closed forms of Manchon and Zhang 2008 and
Kurebayashi et al. 2014), the orbital-to-spin conversion tends to the Lande ratios c_S/c_L with the sign of <L.S>
(Lee et al., Nat. Commun. 12, 6710 (2021)), and the bilayer phenomenology.  Small grids; curves in tutorial 51."""
import math

import numpy as np
import pytest

from qinetic.engines import orbital_torque as OT
from qinetic.engines import torques as TQ

A, D, T = 0.3, 0.5, 0.01
Z = (0.0, 0.0, 1.0)


def _cont(lam, EF, kF, nk=3000, nphi=8, Delta=D):
    make = lambda m: OT.orbital_ferromagnet(A, Delta, lam, m)
    return OT.orbital_torque(make, Z, TQ.polar_grid(kF + 0.5, nk, nphi), EF, T, Delta)


def test_operators():
    L, sig, Ls = OT.p_spin_operators()
    for a in range(3):                                         # [L_x, L_y] = i L_z, [s_x, s_y] = i s_z
        b, c = (a + 1) % 3, (a + 2) % 3
        assert np.allclose(L[a] @ L[b] - L[b] @ L[a], 1j * L[c])
        assert np.allclose(sig[a] @ sig[b] - sig[b] @ sig[a], 2j * sig[c])
        assert np.allclose(L[a] @ sig[b], sig[b] @ L[a])
    ev = np.sort(np.linalg.eigvalsh(Ls))                        # L.sigma = 2 L.S: -2 (j = 1/2) x 2, +1 (j = 3/2) x 4
    assert np.allclose(ev, [-2, -2, 1, 1, 1, 1])
    assert OT.lande_conversion(1, 0.5) == pytest.approx((-0.25, -1.0))
    assert OT.lande_conversion(1, 1.5) == pytest.approx((0.5, 0.5))
    assert OT.lande_conversion(2, 2.5)[0] == pytest.approx(0.25)


def test_no_spin_orbit_no_torque():
    """lambda = 0: delta<sigma> = 0 exactly; the orbital Edelstein accumulation is 2 x (-e m alpha / 2 pi)."""
    R = _cont(0.0, 2.0, 1.8)
    for part in ("boltzmann", "intrinsic"):
        assert np.max(np.abs(R[f"dsigma_{part}"])) < 1e-12
        assert np.max(np.abs(R[part])) < 1e-12
    assert R["dL_boltzmann"][1] == pytest.approx(-2 * 0.5 * A / (2 * math.pi), rel=2e-4)
    lat = lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, 0.0, m)
    Rl = OT.orbital_torque(lat, Z, TQ.bz_grid(lat(Z), 40), -2.0, 0.05, D)
    assert np.max(np.abs(Rl["boltzmann"])) < 1e-12 and np.max(np.abs(Rl["intrinsic"])) < 1e-12
    assert abs(Rl["dL_boltzmann"][1]) > 1e-3


def test_first_order_in_lambda_lattice():
    """Lattice, mu = 0.5: the Boltzmann spin density at first order = (lambda/Delta) x spin polarization of the
    orbital Edelstein accumulation (first_order_spin_density); the damping-like torque is linear and odd."""
    make = lambda lam: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m))
    g = TQ.bz_grid(make(0.0)(Z), 120)
    R = {l: OT.orbital_torque(make(l), Z, g, 0.5, 0.03, D) for l in (1e-3, 2e-3, -1e-3)}
    cf = OT.first_order_spin_density(OT.orbital_rashba_lattice(1.0, A), g, 0.5, 0.03, D, 1e-3)
    odd = 0.5 * (R[1e-3]["dsigma_boltzmann"][1] - R[-1e-3]["dsigma_boltzmann"][1])
    assert odd == pytest.approx(cf["dsigma"][1], rel=1e-3)
    assert TQ.torque_components(cf["torque"], Z)[0] == pytest.approx(R[1e-3]["boltzmann_FL_DL"][0], rel=2e-2)
    dl = {l: R[l]["intrinsic_FL_DL"][1] for l in R}
    assert dl[2e-3] / dl[1e-3] == pytest.approx(2.0, rel=1e-2)
    assert dl[-1e-3] / dl[1e-3] == pytest.approx(-1.0, rel=1e-2)


def test_continuum_orbital_rashba_cancels_first_order():
    """Continuum: the orbital Edelstein effect is filling independent, the two spin sectors cancel at first order
    and both torques start at lambda^2 (even in lambda)."""
    r1, r2, rm = (_cont(l, 2.0, 1.8) for l in (2e-3, 4e-3, -2e-3))
    cf = OT.first_order_spin_density(TQ.orbital_rashba(A), TQ.polar_grid(2.3, 3000, 8), 2.0, T, D, 2e-3)
    assert np.max(np.abs(cf["dL_up"] - cf["dL_down"])) < 1e-3 * abs(cf["dL_up"][1])
    for part, c in (("boltzmann", 0), ("intrinsic", 1)):
        t1, t2, tm = (r[f"{part}_FL_DL"][c] for r in (r1, r2, rm))
        assert t2 / t1 == pytest.approx(4.0, rel=1e-2)
        assert tm / t1 == pytest.approx(1.0, rel=1e-2)


def test_doublet_limit_is_the_spin_rashba_ferromagnet():
    """lambda >> alpha k_F, Delta with E_F in j = 1/2: torques -> Rashba closed forms (alpha' = 2 alpha/3,
    Delta' = -Delta/3); damping-like directly, field-like and eta_LS after removing the 1/lambda correction
    (2 X(2 lambda) - X(lambda)); <L.S> -> -1."""
    res = {}
    for lam in (15.0, 30.0):
        cf = OT.doublet_limit(A, D, lam, 2.0 - 2 * lam)
        kF = TQ.rashba_closed_forms(cf["alpha_eff"], cf["Delta_eff"], cf["EF_eff"])["k_minus"]
        res[lam] = (_cont(lam, 2.0 - 2 * lam, kF), cf, kF)
    (R1, cf, _), (R2, _, kF) = res[15.0], res[30.0]
    assert R2["intrinsic_FL_DL"][1] == pytest.approx(cf["tau_DL"], rel=2e-3)
    fl = 2 * R2["boltzmann_FL_DL"][0] - R1["boltzmann_FL_DL"][0]
    assert fl == pytest.approx(cf["tau_FL"], rel=3e-3)
    assert 2 * R2["eta_LS_boltzmann"] - R1["eta_LS_boltzmann"] == pytest.approx(-0.25, abs=3e-3)
    assert R2["eta_LS_intrinsic"] == pytest.approx(-0.25, abs=1e-3)
    make = lambda m: OT.orbital_ferromagnet(A, D, 30.0, m)
    assert OT.fermi_surface_LS(make(Z), TQ.polar_grid(kF + 0.5, 3000, 8), 2.0 - 60.0, T) == pytest.approx(-1, abs=0.02)


def test_quartet_conversion_has_the_sign_of_LS():
    """Lattice, lambda = 10 t, Fermi level at the bottom of the j = 3/2 quartet (doublet filled): eta_LS -> +1/2
    and <L.S> -> +1/2 (more than half filled shell: positive conversion, as for Ni, Co, Fe)."""
    make = lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, 10.0, m)
    g = TQ.bz_grid(make(Z), 120)
    mu = TQ.chemical_potential(make(Z), g, 2.5, 0.05)
    R = OT.orbital_torque(make, Z, g, mu, 0.05, D)
    assert R["eta_LS_boltzmann"] == pytest.approx(0.5, abs=0.05)
    assert OT.fermi_surface_LS(make(Z), g, mu, 0.05) == pytest.approx(0.5, abs=0.05)


def test_bilayer_phenomenology():
    fac = OT.orbital_hall_profile(1.0, 1.0, 3.0, 2.0)["factor"]
    assert fac == pytest.approx(OT.thickness_factor(3.0, 2.0), rel=1e-10)
    Cs = OT.conversion_threshold(-0.3, 1.0, 4.0, 1.0, 2.0)
    assert OT.net_torque_conductivity(-0.3, 1.0, Cs, 4.0, 1.0, 2.0)["net"] == pytest.approx(0.0, abs=1e-14)
    assert OT.net_torque_conductivity(-0.3, 1.0, 2 * Cs, 4.0, 1.0, 2.0)["net"] > 0
    assert OT.net_torque_conductivity(-0.3, 1.0, 0.5 * Cs, 4.0, 1.0, 2.0)["net"] < 0
    assert OT.conversion_depth(0.2, 50.0, 5.0) == pytest.approx(0.2)


def test_d_shell_operators_and_lande():
    L = OT.orbital_operators(2)
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        assert np.allclose(L[a] @ L[b] - L[b] @ L[a], 1j * L[c])
        assert np.max(np.abs(L[a].real)) < 1e-14                 # real orbitals: purely imaginary L
    assert np.allclose(sum(M @ M for M in L), 6 * np.eye(5))
    ev = np.sort(np.linalg.eigvalsh(OT.spin_orbital_operators(2)[2]))
    assert np.allclose(ev, [-3] * 4 + [2] * 6)                   # 2 L.S: j = 3/2 (-3), j = 5/2 (+2)
    assert OT.lande_conversion(2, 1.5) == pytest.approx((-1 / 6, -1.5))
    assert OT.lande_conversion(2, 2.5) == pytest.approx((0.25, 1.0))
    assert np.sum(OT.cubic_crystal_field(1.0)) == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("l, cf", [(1, None), (2, None)])
def test_first_order_intrinsic_closed_form(l, cf):
    """Interband (damping-like) spin density at first order in lambda = closed form on the spinless model."""
    mk = lambda lam: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m, l=l, crystal_field=cf))
    g = TQ.bz_grid(mk(0.0)(Z), 100)
    lam = 1e-4
    rp, rm = (OT.orbital_torque(mk(s * lam), Z, g, 0.5, 0.03, D) for s in (1, -1))
    odd = 0.5 * (rp["dsigma_intrinsic"] - rm["dsigma_intrinsic"])
    fo = OT.first_order_intrinsic(OT.orbital_rashba_lattice(1.0, A, l, cf), g, 0.5, 0.03, D, lam)
    assert fo["dsigma"][0] == pytest.approx(odd[0], rel=1e-4)
    assert abs(fo["dsigma"][1]) < 1e-10 * abs(odd[0]) and abs(fo["dsigma"][2]) < 1e-10 * abs(odd[0])


def test_first_order_intrinsic_vanishes_in_the_continuum():
    fo = OT.first_order_intrinsic(TQ.orbital_rashba(A), TQ.polar_grid(2.3, 2000, 8), 2.0, T, D, 1e-3)
    ref = OT.first_order_intrinsic(OT.orbital_rashba_lattice(1.0, A), TQ.bz_grid(OT.orbital_rashba_lattice(1.0, A), 60),
                                   0.5, 0.03, D, 1e-3)["dsigma"][0]
    assert np.max(np.abs(fo["dsigma"])) < 1e-12 * abs(ref)


@pytest.mark.parametrize("n_el, eta, LS", [(1.0, -1 / 6, -1.5), (5.5, 0.25, 1.0)])
def test_d_shell_strong_soc_lande_limits(n_el, eta, LS):
    make = lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, 20.0, m, l=2)
    g = TQ.bz_grid(make(Z), 80)
    mu = TQ.chemical_potential(make(Z), g, n_el, 0.03, lo=-120.0, hi=120.0)
    R = OT.orbital_torque(make, Z, g, mu, 0.03, D)
    assert R["eta_LS_intrinsic"] == pytest.approx(eta, abs=2e-3)
    assert OT.fermi_surface_LS(make(Z), g, mu, 0.03) == pytest.approx(LS, abs=2e-3)


def test_first_order_intrinsic_with_crystal_field():
    """d shell with a cubic crystal field (10Dq = 0.4): the closed form holds; the deviation of the odd part at finite
    lambda is the third order, ~ (lambda / x_min)^2 with x_min the smallest spin-flip denominator e_l' - e_l +- 2 Delta
    on the grid (~1e-3 here), so it falls as lambda^2 (1e-4: 3e-5, 1e-6: 3e-9)."""
    mk = lambda lam: (lambda m: OT.orbital_ferromagnet_lattice(1.0, A, D, lam, m, l=2, crystal_field=0.4))
    g = TQ.bz_grid(mk(0.0)(Z), 100)
    orb = OT.orbital_rashba_lattice(1.0, A, 2, 0.4)
    devs = []
    for lam in (1e-5, 1e-6):
        rp, rm = (OT.orbital_torque(mk(s * lam), Z, g, 0.5, 0.03, D) for s in (1, -1))
        odd = 0.5 * (rp["dsigma_intrinsic"] - rm["dsigma_intrinsic"])
        fo = OT.first_order_intrinsic(orb, g, 0.5, 0.03, D, lam)
        devs.append(odd[0] / fo["dsigma"][0] - 1)
    assert abs(devs[1]) < 1e-7
    assert devs[0] / devs[1] == pytest.approx(100.0, rel=0.05)
