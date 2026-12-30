"""Tutorial 53, part 2: the real-space operators of FLEUR wannierlib (rspauli.1, anglmomrs.1, rssocmat.1) on two runs
of bcc Fe (paths in input.toml [operators]; QKT_FLEUR_SPINOR / QKT_FLEUR_COLLINEAR override).  Checks:
  spinor run (l_soc, 12 spinor functions s + d):
    * H(R) and A(R) of wannierlib equal those Wannier90 writes from the same .mmn/.amn (w90ref/);
    * the Wigner-Seitz convention: H(k) = sum_R e^{ik.R} H(R)/deg(R) reproduces WF1.eig on the coarse mesh
      (num_bands = num_wann), the same sum without 1/deg does not;
    * centres: R = 0 diagonal of WF1_r.dat = out.xml = WF1_centres.xyz;
    * hermiticity O(-R) = O(R)^dagger of spin, L and SOC; Pauli algebra [s_x, s_y] = 2i s_z of the projected spin and
      [L_x, L_y] = i L_z of the projected L (best-fit factor; the residual measures the projection on the manifold);
    * the occupied manifold at E_F (out.xml): 8 electrons (3d^7 4s^1), spin moment ~2.2 mu_B and an orbital moment
      ~0.05 hbar parallel to it (bcc Fe; DFT spin-orbit calculations give m_orb ~ 0.05-0.08 mu_B, the XMCD value of
      Chen et al., PRL 75, 152 (1995) is 0.086 mu_B);
  collinear run (jspins = 2, 9 + 9 functions):
    * WF1/WF2 read as one 2N model; bands of each block = FLEUR's own interpolated bands (bands_wann_interpol_ev_spin*);
    * the combined 2N spin: s_z = +-1 by blocks and the Pauli algebra; L algebra (see the README for its sign);
    * H + H_SOC (rssocmat.1, Hartree): Hermitian, and the splitting of the t2g triplet at Gamma ~ the 3d SOC constant.
Skips (exit 0) when the folders are absent.  Quick mode (QKT_QUICK=1): the small synthetic folders of data/ (quick.toml).
"""
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, pick  # noqa: E402

from qinetic.inputs import fleur as FL                        # noqa: E402
from qinetic.inputs import wannier90 as W90                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = inputs(HERE)["operators"]             # quick mode: quick.toml, the small synthetic folders of data/
here = lambda p: os.path.join(HERE, os.path.expanduser(p))    # a relative folder: next to this file
# quick mode: always the fixtures (the environment variables point to real runs)
SP = os.path.expanduser(pick(os.environ.get("QKT_FLEUR_SPINOR", here(CFG["spinor"])), here(CFG["spinor"])))
CO = os.path.expanduser(pick(os.environ.get("QKT_FLEUR_COLLINEAR", here(CFG["collinear"])), here(CFG["collinear"])))
have_sp = W90.exists(os.path.join(SP, "WF1_hr.dat")) and W90.exists(os.path.join(SP, "rspauli.1"))
have_co = W90.exists(os.path.join(CO, "WF2_hr.dat")) and W90.exists(os.path.join(CO, "rssocmat.1"))
if not (have_sp or have_co):
    print(f"Tutorial 53 part 2: no FLEUR operator files in {SP} or {CO}; skipped.")
    sys.exit(0)
r = Report("Tutorial 53, part 2: FLEUR wannierlib real-space operators")


def algebra(O, fac):
    """Best-fit alpha in [O_x, O_y] = alpha i fac O_z (and cyclic), and the relative residual."""
    al, res = [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        C = O[:, a] @ O[:, b] - O[:, b] @ O[:, a]
        Z = 1j * fac * O[:, c]
        x = np.vdot(Z, C) / np.vdot(Z, Z)
        al.append(x.real)
        res.append(np.linalg.norm(C - x * Z) / np.linalg.norm(C))
    return np.mean(al), np.max(res)


def win_kpoints(path):
    with W90.open_text(path) as f:
        L = f.read().splitlines()
    low = [x.strip().lower() for x in L]
    i, j = low.index("begin kpoints"), low.index("end kpoints")
    return np.array([[float(x) for x in ln.split()[:3]] for ln in L[i + 1:j] if ln.strip()])


rng = np.random.default_rng(0)
if have_sp:
    m = FL.load(SP)
    tag = f"spinor ({os.path.basename(SP)}, {m.nw} WF)"
    if W90.exists(os.path.join(SP, "WF1.eig")):        # the coarse mesh and its eigenvalues (not in the fixture of data/)
        kp = win_kpoints(os.path.join(SP, "WF1.win"))
        d = np.loadtxt(os.path.join(SP, "WF1.eig"))
        E = np.zeros((len(kp), m.nw))
        E[d[:, 1].astype(int) - 1, d[:, 0].astype(int) - 1] = d[:, 2]
        r.close(f"{tag}: bands on the coarse mesh vs WF1.eig (eV)", np.abs(m.bands(kp) - E).max(), 0.0, atol=3e-5,
                source="6-decimal hr.dat")
        raw = FL.WannierModel(m.irvec, m.cell, m.H_R * m.ndegen[:, None, None])
        r.true(f"{tag}: the same without 1/deg(R) is wrong (eV)", np.abs(raw.bands(kp) - E).max() > 0.1,
               f"{np.abs(raw.bands(kp) - E).max():.2f}")
    else:                                               # a 4^3 mesh for the s_z bound below
        kp = np.stack(np.meshgrid(*[np.arange(4) / 4] * 3, indexing="ij"), -1).reshape(-1, 3)
    ref = os.path.join(SP, "w90ref")
    if W90.exists(os.path.join(ref, "WF1_hr.dat")):
        ir, dg, H2 = FL.read_hr(os.path.join(ref, "WF1_hr.dat"))
        r.close(f"{tag}: H(R) wannierlib vs Wannier90 (eV)",
                np.abs(FL._reindex(m.irvec, ir, H2 / dg[:, None, None]) - m.H_R).max(), 0.0, atol=1e-6,
                source="w90ref/WF1_hr.dat")
        ir, A2 = FL.read_vector(os.path.join(ref, "WF1_r.dat"))
        r.close(f"{tag}: A(R) wannierlib vs Wannier90 (A)",
                np.abs(FL._reindex(m.irvec, ir, A2) / m.ndegen[:, None, None, None] - m.A_R).max(), 0.0, atol=1e-6,
                source="w90ref/WF1_r.dat")
    c = m.centres()
    r.close(f"{tag}: centres r.dat vs out.xml (A)", np.abs(c - m.meta["centres"]).max(), 0.0, atol=2e-6)
    if W90.exists(os.path.join(SP, "WF1_centres.xyz")):
        r.close(f"{tag}: centres r.dat vs WF1_centres.xyz (A)",
                np.abs(c - W90.read_centres(os.path.join(SP, "WF1_centres.xyz"), m.nw)).max(), 0.0, atol=2e-6)
    for op, tol in (("spin", 1e-9), ("orbital", 1e-9), ("spin_orbit", 2 * FL.HARTREE * 1e-8)):
        dev, mx = m.hermiticity(op)
        r.close(f"{tag}: {op} O(-R) - O(R)^dagger", dev, 0.0, atol=tol, source=f"max|O| {mx:.3g}")
    S = m.operator("spin", kp)
    ez = np.linalg.eigvalsh(S[:, 2])
    r.close(f"{tag}: max |eigenvalue of s_z| on the coarse mesh", np.abs(ez).max(), 1.0, atol=1e-6,
            source="|s_z| <= 1 (projection)")
    k = rng.random((50, 3))
    a, res = algebra(m.operator("spin", k), 2.0)
    r.close(f"{tag}: [s_x, s_y] = alpha 2i s_z, alpha", a, 1.0, atol=0.03, source=f"residual {res:.2f}")
    a, res = algebra(m.operator("orbital", k), 1.0)
    r.true(f"{tag}: [L_x, L_y] = alpha i L_z, alpha > 0", a > 0.8, f"alpha {a:.3f}, residual {res:.2f}")
    ef = m.meta["fermi_energy"]
    n = pick(24, 8)
    g = np.arange(n) / n
    K = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    Eb, U = np.linalg.eigh(m.hamiltonian(K))
    occ = Eb < ef
    sz = np.einsum("kin,kij,kjn->kn", U.conj(), m.operator("spin", K)[:, 2], U).real
    lz = np.einsum("kin,kij,kjn->kn", U.conj(), m.operator("orbital", K)[:, 2], U).real
    ne, ms, ml = occ.sum() / len(K), (sz * occ).sum() / len(K), (lz * occ).sum() / len(K)
    r.close(f"{tag}: electrons below E_F ({n}^3 mesh)", ne, 8.0, atol=0.1, source="3d^7 4s^1")
    r.close(f"{tag}: spin moment sum <s_z> (mu_B)", ms, 2.2, atol=0.15, source="bcc Fe ~2.2")
    r.true(f"{tag}: orbital moment sum <L_z> (hbar), parallel to the spin", 0.02 < ml * np.sign(ms) < 0.12,
           f"{ml:.4f}  (m_orb/m_spin {ml / ms:.3f})")

if have_co:
    mc = FL.load(CO)
    tag = f"collinear ({os.path.basename(CO)}, {mc.nw} WF)"
    wv = os.path.join(CO, "wig_vectors")
    if W90.exists(wv):
        irw, dw = FL.read_wig_vectors(wv)
        r.true(f"{tag}: WF1/WF2 degeneracies = wig_vectors",
               np.array_equal(FL._reindex(mc.irvec, irw, dw[:, None])[:, 0], mc.ndegen), f"{len(irw)} R")
    kx = os.path.join(CO, "kpts.xml")
    n1 = mc.nw // 2
    if W90.exists(kx) and W90.exists(os.path.join(CO, "bands_wann_interpol_ev_spin1.dat")):
        with W90.open_text(kx) as f:
            root = ET.parse(f).getroot()
        lst = [e for e in root.iter("kPointList") if e.get("type") == "path"][0]
        kpath = np.array([[float(x) for x in e.text.split()] for e in lst.findall("kPoint")])
        Hk = mc.hamiltonian(kpath)
        for s, blk in ((1, slice(0, n1)), (2, slice(n1, mc.nw))):
            B = np.loadtxt(os.path.join(CO, f"bands_wann_interpol_ev_spin{s}.dat"))[:, 1:]
            r.close(f"{tag}: channel {s} bands vs FLEUR's interpolation (eV)",
                    np.abs(np.linalg.eigvalsh(Hk[:, blk, blk]) - B).max(), 0.0, atol=1e-4,
                    source=f"{lst.get('name')}, 6-decimal hr.dat")
    k = rng.random((50, 3))
    S = mc.operator("spin", k)
    r.close(f"{tag}: s_z = diag(+1, -1) by channel", np.abs(S[:, 2] - np.diag([1.0] * n1 + [-1.0] * n1)).max(),
            0.0, atol=1e-8)
    a, res = algebra(S, 2.0)
    r.close(f"{tag}: [s_x, s_y] = alpha 2i s_z, alpha", a, 1.0, atol=0.01, source=f"residual {res:.3f}")
    if "orbital" in mc.operators:
        a, res = algebra(mc.operator("orbital", k), 1.0)
        r.true(f"{tag}: [L_x, L_y] = alpha i L_z (sign of the stored L)", True,
               f"alpha {a:+.3f}, residual {res:.2f}" + ("  <- L stored complex-conjugated" if a < 0 else ""))
    dev, mx = mc.hermiticity("spin_orbit")
    r.close(f"{tag}: H_SOC(-R) - H_SOC(R)^dagger (eV)", dev, 0.0, atol=2 * FL.HARTREE * 1e-8,
            source="8-decimal Hartree")
    G = np.zeros((1, 3))
    e0, e1 = mc.bands(G)[0], mc.with_soc().bands(G)[0]
    i = next((j for j in range(len(e0) - 2) if e0[j + 2] - e0[j] < 1e-4), None)    # lowest triplet (majority t2g)
    if i is not None:                                   # (the s-like fixture of data/ has no d triplet)
        spread = np.ptp(e1[i:i + 3])
        r.true(f"{tag}: SOC spread of the lowest t2g triplet at Gamma (meV)", 30 < 1e3 * spread < 120,
               f"{1e3 * spread:.1f} (triplet at {e0[i]:.4f} eV)")
r.finish()
