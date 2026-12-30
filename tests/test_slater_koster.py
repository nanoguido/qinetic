"""engines.slater_koster: Slater-Koster table, Hermiticity and symmetry of the bcc/fcc models, L.S spectrum, and the
spin moments of Shi and Papaconstantopoulos, PRB 70, 205101 (2004), Table III."""
import numpy as np
import pytest

from qinetic.engines import slater_koster as SK
from qinetic.engines import torques as TQ


def test_slater_koster_table():
    rng = np.random.default_rng(1)
    for _ in range(5):
        n = rng.normal(size=3); n /= np.linalg.norm(n); l, m, nn = n
        V = {k: rng.normal() for k in SK.ETA}
        M = SK.sk_matrix(n, V)
        ref = {(4, 4): 3 * l * l * m * m * V["dds"] + (l * l + m * m - 4 * l * l * m * m) * V["ddp"]
               + (nn * nn + l * l * m * m) * V["ddd"],
               (4, 5): 3 * l * m * m * nn * V["dds"] + l * nn * (1 - 4 * m * m) * V["ddp"] + l * nn * (m * m - 1) * V["ddd"],
               (5, 7): 1.5 * m * nn * (l * l - m * m) * V["dds"] - m * nn * (1 + 2 * (l * l - m * m)) * V["ddp"]
               + m * nn * (1 + (l * l - m * m) / 2) * V["ddd"],
               (8, 8): (nn * nn - (l * l + m * m) / 2) ** 2 * V["dds"] + 3 * nn * nn * (l * l + m * m) * V["ddp"]
               + 0.75 * (l * l + m * m) ** 2 * V["ddd"],
               (1, 4): np.sqrt(3) * l * l * m * V["pds"] + m * (1 - 2 * l * l) * V["pdp"],
               (0, 8): (nn * nn - (l * l + m * m) / 2) * V["sds"],
               (1, 2): l * m * (V["pps"] - V["ppp"])}
        for (i, j), v in ref.items():
            assert M[i, j] == pytest.approx(v, abs=1e-14)
        assert np.allclose(SK.sk_matrix(-n, V), M.T)                  # E_ab(-n) = E_ba(n)


def test_models_hermitian_cubic_and_LS_spectrum():
    L, S, LS = SK.operators()
    w = np.linalg.eigvalsh(LS)
    # s: 0 (x2), p: -1 (x2), +1/2 (x4), d: -3/2 (x4), +1 (x6)
    assert np.allclose(np.sort(w), np.sort([0] * 2 + [-1] * 2 + [0.5] * 4 + [-1.5] * 4 + [1.0] * 6))
    for el in ("Fe", "Ni"):
        mod = SK.ferromagnet(el)
        k = np.random.default_rng(2).normal(size=(4, 3))
        H = mod.H(k)
        assert np.allclose(H, np.conj(np.swapaxes(H, -1, -2)))
        ch = SK.spin_channel_model(el, "up")
        kk = k[0]
        # cubic symmetry of the spin channel: E(kx, ky, kz) = E(ky, kz, kx) = E(-kx, ky, kz)
        e0 = np.linalg.eigvalsh(ch.H(kk))
        assert np.allclose(np.linalg.eigvalsh(ch.H(kk[[1, 2, 0]])), e0)
        assert np.allclose(np.linalg.eigvalsh(ch.H(kk * [-1, 1, 1])), e0)
    assert len(SK.neighbour_shells("bcc", 1.0, 3)[0][1]) == 8 and len(SK.neighbour_shells("fcc", 1.0, 2)[0][1]) == 12


@pytest.mark.parametrize("el", ["Fe", "Ni"])
def test_spin_moments_and_orbital_conversion(el):
    sm = SK.spin_moments(el, 16, T=0.005)
    assert sm["moment"] == pytest.approx(SK.SHI2004[el]["moment"][0], rel=0.05)
    mod = SK.ferromagnet(el)
    g = TQ.bz_grid(mod, 10)
    mu = SK.fermi_level(mod, g, SK.SHI2004[el]["n_el"], 0.03)
    o = SK.observables(mod, g, mu, 0.03)
    assert o["spin_moment"] == pytest.approx(sm["moment"], rel=0.05)
    assert o["orbital_moment"] > 0 and o["eta_LS"] > 0
    o0 = SK.observables(SK.ferromagnet(el, 0.0), g, SK.fermi_level(SK.ferromagnet(el, 0.0), g, SK.SHI2004[el]["n_el"],
                                                                     0.03), 0.03)
    assert abs(o0["orbital_moment"]) < 1e-10 and abs(o0["chi_SL"]) < 1e-10     # no SOC: no orbital moment, no conversion
