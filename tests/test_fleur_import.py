"""FLEUR wannierlib import (inputs.fleur) and the Wannier-interpolated anomalous Hall conductivity
(engines.wannier_berry) on the small synthetic folders written by tutorials/53_fleur_wannier_bridge/data/make_fixture.py."""
import gzip
import importlib.util
import os

import numpy as np
import pytest

from qinetic.engines import wannier_berry as WB
from qinetic.inputs import fleur as FL
from qinetic.inputs import wannier90 as W90

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "tutorials", "53_fleur_wannier_bridge", "data")
spec = importlib.util.spec_from_file_location("make_fixture", os.path.join(DATA, "make_fixture.py"))
MK = importlib.util.module_from_spec(spec); spec.loader.exec_module(MK)
E2_H = 1.602176634e-19 ** 2 / 6.62607015e-34                      # e^2/h, S


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    d = tmp_path_factory.mktemp("fleur")
    MK.write_all(str(d))
    return str(d / "spinor"), str(d / "collinear")


def qwz_k(k):
    """Unrotated layered QWZ H(k), k reduced (nk, 3)."""
    p = MK.QWZ
    x = 2 * np.pi * np.atleast_2d(k)
    d = [p["t"] * np.sin(x[:, 0]), p["t"] * np.sin(x[:, 1]), p["t"] * (p["m"] + np.cos(x[:, 0]) + np.cos(x[:, 1]))]
    e0 = p["tz"] * np.cos(x[:, 2]) + p["t2"] * np.cos(2 * x[:, 0])
    return (d[0][:, None, None] * MK.SX + d[1][:, None, None] * MK.SY + d[2][:, None, None] * MK.SZ
            + e0[:, None, None] * MK.I2)


def test_committed_fixture_is_current(folders):
    """The files in data/ are those the generator writes (compare numbers, so formatting may change freely)."""
    for sub in ("spinor", "collinear"):
        a = FL.load(os.path.join(DATA, sub))
        b = FL.load(os.path.join(os.path.dirname(folders[0]), sub))
        assert np.allclose(a.H_R, b.H_R, atol=1e-9) and np.allclose(a.A_R, b.A_R, atol=1e-7)


def test_spinor_readers(folders):
    m = FL.load(folders[0])
    assert m.nw == 2 and m.meta["channels"] == 1
    assert np.allclose(m.cell, MK.CELL_T)
    k = np.random.default_rng(1).random((40, 3))
    Vd = MK.V.conj().T
    assert np.allclose(m.hamiltonian(k), Vd @ qwz_k(k) @ MK.V, atol=1e-9)      # degeneracies divided out
    for which in ("H", "A", "spin", "orbital", "spin_orbit"):
        assert m.hermiticity(which)[0] < 1e-9
    assert np.allclose(m.centres(), m.meta["centres"], atol=1e-10)              # r.dat diagonal = out.xml
    assert np.allclose(m.centres().sum(0), MK.TAU.sum(0))                         # basis rotation keeps the trace
    S = m.operator("spin", k[:3])[0]
    for a, s in enumerate((MK.SX, MK.SY, MK.SZ)):
        assert np.allclose(S[a], Vd @ s @ MK.V)
    assert np.allclose(m.operator("orbital", k[:1])[0, 2], Vd @ MK.L0[2] @ MK.V)
    soc = m.operator("spin_orbit", k[:1])[0, 0]                                 # Hartree -> eV
    assert np.allclose(soc, MK.SOC0 * FL.HARTREE * Vd @ MK.SZ @ MK.V, rtol=0, atol=FL.HARTREE * 1e-8)  # f20.8
    assert abs(m.meta["fermi_energy"] - MK.EF_T) < 1e-9


def test_gzip_and_layouts(folders, tmp_path):
    with gzip.open(os.path.join(folders[0], "rssocmat.1.gz"), "rt") as f:
        first = f.readline().split()
    assert len(first) == 9                                                        # R m n s s' Re Im
    ir, O = FL.read_spinor2x2(os.path.join(folders[0], "rssocmat.1"))            # .gz found automatically
    assert O.shape[1:] == (2, 2, 2, 2) and np.count_nonzero(np.abs(O[:, 1:, :]) > 0) == 0
    # a gzip-compressed hr.dat is read by the Wannier90 reader too
    src = os.path.join(folders[0], "WF1_hr.dat")
    with open(src, "rb") as f, gzip.open(str(tmp_path / "x_hr.dat.gz"), "wb") as g:
        g.write(f.read())
    H1, nw = W90.read_hr(str(tmp_path / "x_hr.dat"))
    H2, _ = W90.read_hr(src)
    assert nw == 2 and all(np.allclose(H1[R], H2[R]) for R in H2)
    A = W90.read_r(os.path.join(folders[0], "WF1_r.dat"))
    assert np.allclose(A[(0, 0, 0)].transpose(0, 1, 2), FL.read_vector(os.path.join(folders[0], "WF1_r.dat"))[1][
        FL.load(folders[0]).index((0, 0, 0))])


def test_collinear_two_channels_and_soc(folders):
    m = FL.load(folders[1])
    p = MK.COL
    assert m.nw == 2 and m.meta["channels"] == 2
    assert np.allclose(m.cell, MK.CELL_C, atol=1e-10)                           # inp.xml, Bohr -> Angstrom
    k = np.random.default_rng(2).random((30, 3))
    eps = -2 * p["t"] * np.cos(2 * np.pi * k).sum(1)
    H = m.hamiltonian(k)
    assert np.allclose(H[:, 0, 0], eps - p["dx"]) and np.allclose(H[:, 1, 1], eps + p["dx"])
    assert np.allclose(H[:, 0, 1], 0)
    assert np.allclose(m.centres()[1], [0.1, 0, 0])
    S = m.operator("spin", k)
    assert np.allclose(S[:, 2], MK.SZ) and np.allclose(S[:, 0], MK.SX)
    hs = m.with_soc()
    assert hs.hermiticity("H")[0] < 1e-12
    x = 2 * np.pi * k
    lam = p["lam"] * FL.HARTREE
    # i lam (sx dy - sy dx) summed over +-x, +-y: -2 lam (sx sin ky - sy sin kx)
    off = -2 * lam * (np.sin(x[:, 1]) * MK.SX[0, 1] - np.sin(x[:, 0]) * MK.SY[0, 1])
    E = np.linalg.eigvalsh(hs.hamiltonian(k))
    ref = eps[:, None] + np.c_[-np.sqrt(p["dx"] ** 2 + abs(off) ** 2), np.sqrt(p["dx"] ** 2 + abs(off) ** 2)]
    assert np.allclose(E, ref, atol=1e-12)


def fhs_chern(N=40):
    """Chern number C = (1/2pi) int Omega_z, Omega = curl A, A = i<u|grad u>, of the lower QWZ band (kz = 0), from
    the Fukui-Hatsugai-Suzuki plaquette phases: <u(k)|u(k+d)> = exp(-i A.d), so each counter-clockwise plaquette
    phase is -Omega d^2."""
    g = np.arange(N) / N
    kx, ky = np.meshgrid(g, g, indexing="ij")
    k = np.stack([kx.ravel(), ky.ravel(), 0 * kx.ravel()], 1)
    u = np.linalg.eigh(qwz_k(k))[1][:, :, 0].reshape(N, N, 2)
    link = lambda a, b: np.sum(a.conj() * b, -1)                               # noqa: E731
    u1, u2 = np.roll(u, -1, 0), np.roll(u, -1, 1)
    u12 = np.roll(u1, -1, 1)
    F = np.angle(link(u, u1) * link(u1, u12) * link(u12, u2) * link(u2, u))
    return -F.sum() / (2 * np.pi)


def test_ahc_quantized_insulator(folders):
    """E_F in the gap: sigma_xy = -(e^2/h) C / c (Wannier90 sign), C from an independent FHS lattice computation."""
    m = FL.load(folders[0])
    C = fhs_chern()
    assert abs(C - round(C)) < 1e-8 and round(C) != 0
    E = m.bands(np.random.default_rng(3).random((2000, 3)))
    assert E[:, 0].max() < 0 < E[:, 1].min()
    res = WB.anomalous_hall(m, (36, 36, 2), [0.0], workers=1)
    ref = -E2_H * round(C) / (MK.CELL_T[2, 2] * 1e-8)
    assert res["sigma"][0, 2] == pytest.approx(ref, rel=1e-4)
    assert abs(res["sigma"][0, 0]) < 1e-6 * abs(ref) and abs(res["sigma"][0, 1]) < 1e-6 * abs(ref)


def test_ahc_full_position_matrix_is_gauge_covariant(folders):
    """A metal (E_F in a band): the rotated model with its off-diagonal A(R) gives the conductivity of the unrotated
    model with A = diag(tau) (the tight-binding position operator), term J0+J1+J2 by term; dropping the
    off-diagonal part of A changes it."""
    rot = FL.load(folders[0])
    irvec, deg, Hr, A, _ = MK.spinor_model()
    H = {tuple(R): MK.V @ M @ MK.V.conj().T / d for R, M, d in zip(irvec, Hr, deg)}
    plain = FL.WannierModel(irvec, MK.CELL_T, np.array([H[tuple(R)] for R in irvec]), name="plain")
    plain.A_R = np.zeros_like(rot.A_R)
    i0 = plain.index((0, 0, 0))
    for a in range(3):
        plain.A_R[i0, a] = np.diag(MK.TAU[:, a])
    efs = [-0.6, 0.7731]                         # not on a mesh eigenvalue (the occupation would hinge on rounding)
    r1 = WB.anomalous_hall(rot, 12, efs, workers=1)
    r2 = WB.anomalous_hall(plain, 12, efs, workers=1)
    assert np.allclose(r1["sigma"], r2["sigma"], rtol=1e-9, atol=1e-9)
    assert np.max(np.abs(r1["sigma"][:, 2])) > 10.0
    r3 = WB.anomalous_hall(rot.with_position("centres"), 12, efs, workers=1)
    assert not np.allclose(r3["sigma"], r1["sigma"], rtol=1e-3)


def test_ahc_parallel_equals_serial(folders):
    m = FL.load(folders[0])
    a = WB.anomalous_hall(m, 10, [-0.6, 0.0, 0.8], workers=1, chunk=97)
    b = WB.anomalous_hall(m, 10, [-0.6, 0.0, 0.8], workers=4, chunk=97)
    assert np.allclose(a["sigma"], b["sigma"], rtol=1e-12, atol=0)


def test_bloch_table_bridge(folders):
    m = FL.load(folders[0])
    tb = m.to_bloch_table()
    kf = np.random.default_rng(4).random((20, 3))
    kc = kf @ m.recip
    assert np.allclose(np.linalg.eigvalsh(tb.H(kc)), m.bands(kf), atol=1e-10)
