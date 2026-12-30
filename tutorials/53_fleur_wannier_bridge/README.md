# 53 · FLEUR wannierlib → Qinetic: anomalous Hall conductivity of bcc Fe

**Goal:** read a FLEUR Wannierisation, with the full position matrix and the spin, orbital and spin–orbit operators, and
compute the intrinsic anomalous Hall conductivity of bcc Fe. Then compare it point by point with an independent
calculation on the same files.

**Physics.** FLEUR's wannierlib writes real-space matrices O_mn(R) = ⟨m0|O|nR⟩ between Wannier functions. With the
Hamiltonian H(R) **and** the position matrix A(R) = ⟨m0|**r**|nR⟩, the Berry curvature follows by Wannier interpolation
(Wang, Yates, Souza and Vanderbilt 2006):

Ω = Ω̄ (curl of A) − [D, A] terms − i[D, D],  D_nm = (∂H)_nm / (E_m − E_n),

summed over occupied–empty pairs. The three terms are Wannier90's J0, J1, J2. σ_xy = −(e²/ħ) ∫ Ω_z d³k/(2π)³, the
Wannier90 sign. A tight-binding model keeps only the centres (the R = 0 diagonal of A). The off-diagonal A is the
part this tutorial measures.

**References:**
* X. Wang, J. R. Yates, I. Souza and D. Vanderbilt, PRB **74**, 195118 (2006) (interpolation; Fe: ≈ 756 S/cm)
* Y. Yao *et al.*, PRL **92**, 037204 (2004) (first-principles Kubo; Fe: ≈ 751 S/cm)
* D. Ceresoli *et al.*, PRB **74**, 024408 (2006); J. Lopez *et al.*, PRB **85**, 014435 (2012) (the trace formulas of
  postw90's berry.F90)
* A. A. Mostofi *et al.*, Comput. Phys. Commun. **185**, 2309 (2014) (Wannier90 file formats)

## FLEUR settings

In `inp.xml`, inside `<wannierlib>`:

```xml
<operators>
   <hamiltonian rs="T"/>        <!-- WF1_hr.dat, eV -->
   <position rs="T"/>           <!-- WF1_r.dat, Å: needed for the A terms -->
   <spin rs="T"/>               <!-- rspauli.1 -->
   <orbital rs="T"/>            <!-- anglmomrs.1 -->
   <spinOrbit rs="T"/>          <!-- rssocmat.1, Hartree -->
</operators>
```

* **SOC run** (`l_soc` or `l_noco`): one set WF1_* of spinor functions (18 for Fe s, p, d).
* **Collinear run** (`jspins="2"`): WF1_* and WF2_* for the two channels. Qinetic reads them as one 2N model (1..N =
  channel 1), the basis of FLEUR's combined rspauli.1, anglmomrs.1 and rssocmat.1. `model.with_soc()` adds H_SOC.

## Run

```bash
python tutorials/53_fleur_wannier_bridge/check.py results/tutorial_53 ~/runs/febcc_ahc   # 12 cores: ~25 min
python tutorials/53_fleur_wannier_bridge/check_operators.py                              # ~1 min
QKT_FLEUR_DIR=/path/to/run python tutorials/53_fleur_wannier_bridge/check.py
```

The FLEUR files are not in the repository (WF1_hr.dat is 71 MB, WF1_r.dat 140 MB). Without them both checks say so
and exit. The k sum runs on `qinetic.parallel` (workers from `SLURM_CPUS_PER_TASK`, one BLAS thread each); results
do not depend on the number of workers. Run it through Slurm, not on a laptop.

## Input

```python
from qinetic.inputs import fleur as FL
from qinetic.engines import wannier_berry as WB

fe = FL.load("~/runs/febcc_ahc")          # H(R), A(R), operators; .gz files are read too
fe.centres()                              # R = 0 diagonal of WF1_r.dat (Å)
fe.operator("spin", k)                    # O(k) in the Wannier gauge, k in reduced coordinates
res = WB.anomalous_hall(fe, 50, ef + dE)  # S/cm, all Fermi energies in one pass
fe.with_position("centres")               # tight-binding approximation of the position operator
fe.to_bloch_table()                       # the 3D BlochTable of tutorials 43 and 45
```

`input.toml` holds the paths, the mesh, the sweep and the optional finer meshes. The degeneracies of `hr.dat` divide
every operator once, at load time. The small folders in `data/` (written by `data/make_fixture.py`) are synthetic and
feed `tests/test_fleur_import.py`.

![σ_xy(E_F) of bcc Fe from the FLEUR Wannier functions: Qinetic (blue) on the reference sweep (gray); right, the change when A(R) is reduced to the centres or set to zero, and 100 × the difference to the reference](../../docs/images/tutorial_53_fe_ahc.png)

## Comparison (`check.py`)

bcc Fe, 18 spinor Wannier functions, 4409 R vectors, 50³ mesh, T = 0. The reference is `morb_curva_ahc.dat`, written
with the same files by an independent port of Wannier90's berry.F90.

| quantity | Qinetic | reference |
|---|---|---|
| σ_xy(E_F) (S/cm) | −854.7356 | −854.7327 |
| sweep −6…+4 eV, 101 points: max \|Δσ\| | 0.0047 S/cm | — |
| J0, J2 at E_F (Å²) | 1.81784·10⁻⁴, 0.412304 | equal to 10⁻⁵ |
| J1 at E_F (Å²) | 2.56367·10⁻³ | 2.56225·10⁻³ |
| σ_xy(E_F), 80³ mesh | −751.7098 | −751.7069 (malla_80.log) |
| centres: r.dat vs out.xml, WF1_centres.xyz | 5·10⁻⁷ Å | — |

**The 0.003 S/cm difference.** It sits entirely in J1. The file's A(R) is not exactly Hermitian (|A(R) − A(−R)†| up
to 4.6·10⁻³ Å). The trace form −2 Im Tr[A_x J⁺_y + J⁻_x A_y] picks up that anti-Hermitian part; the symmetric
form used here does not. With A(R) Hermitized, as postw90 does, both give J1 = 2.56367·10⁻³ Å².

**The position matrix.** At E_F:

| A(R) | σ_xy(E_F) (S/cm) |
|---|---|
| full (WF1_r.dat) | −854.74 |
| Hermitized | −854.74 |
| centres only (tight binding) | −857.36 |
| A = 0 | −849.08 |

The A terms are small here because Fe's d functions sit on the atom. They grow with off-site centres.

**Literature.** The sign is Wannier90's: FLEUR's spin axis (θ = 0) has the majority spin along +z, so the moment points
along −z and σ_xy < 0. The magnitude depends on the mesh: 854.7 (50³), 751.7 (80³) and 712.8 S/cm (100³, from
malla_100.log in the run folder). Published values are ≈ 751 S/cm (Yao et al.) and ≈ 756 S/cm (Wang et al., 125³ plus adaptive refinement); the
two calculations use different Wannierisations.

## Part 2: operators (`check_operators.py`)

| quantity | result | reference |
|---|---|---|
| tb_prueba3: H(R), A(R) of wannierlib | equal (0) | Wannier90 from the same .mmn |
| bands on the coarse mesh, H(R)/deg | 1·10⁻⁵ eV | WF1.eig |
| the same without 1/deg | 4.6 eV off | — |
| hermiticity of spin, L, SOC | 0, 0, 3·10⁻⁷ eV | 8-decimal Hartree |
| projected spin algebra [σ_x, σ_y] = α 2iσ_z | α = 0.99 | 1 |
| N, Σ⟨σ_z⟩, Σ⟨L_z⟩ below E_F | 8.05, 2.21, 0.050 | 3d⁷4s¹; Fe ≈ 2.2 μ_B; m_orb ∥ m_spin |
| col_hoy: bands of WF1, WF2 | 5·10⁻⁵ eV | FLEUR's own interpolation |
| 2N spin algebra | α = 1.000 | 1 |
| SOC splitting of the t2g triplet at Γ | ≈ 59 meV | ξ_3d of Fe |

**The orbital operator of the collinear run.** In `col_hoy` (FLEUR MaX 8.1 wannierlib), anglmomrs.1 obeys
[L_x, L_y] = −0.91 iL_z, while the spinor run gives +0.90 iL_z. The collinear file seems to hold L* (bra and ket
swapped); this is worth a look in `wgauge_anglmom_collinear`. Qinetic reads it as written.

## Known limitations

* **Orbital magnetization from bmn/cmn** is not computed here; the user's `morb.py` (a Wannier90 `berry.F90` port)
  does it from the same files.
* **rstorque.1** is read but not yet checked on data.
* **Collinear anglmomrs.1** is read as written (see above: its [L_x, L_y] has the opposite sign to the spinor run).
* **A(R) is not exactly Hermitian** in FLEUR output (up to ~5e-3 Å); the symmetric Wang et al. form is used, which
  explains the 0.003 S/cm difference with the −2 Im Tr form.

## Try next

* Your own FLEUR run: `FL.load(folder)`, then `WB.anomalous_hall(model, mesh, efs)`.
* A finer mesh: add `100` to `convergence_meshes` in `input.toml`.
* A collinear run with SOC: `FL.load(folder).with_soc()`, then the same sum.
