"""Tutorial 38: viscosity beyond the honeycomb ferromagnet, against G. Saez and R. E. Troncoso, "Viscosity of
two-dimensional magnon fluids" (in preparation) [ST], main text (MT) and supplemental material (SM), and closed forms
written here.  Checks:
  * bulk and rotational channels of the linearized Uehling-Uhlenbeck equation (Galerkin, l = 0, 4, 6): the SM tables
    of F_zeta, F_4, F_6 (all rows), F_zeta(0+, 0) = 8 exactly, F_zeta(z, -zeta) = F_zeta(z, zeta), the soft-magnon
    growth of zeta^2 F_zeta;
  * the sources of these channels read from the lowest band of the package's models: lambda_L = 1/16, 1/12, 1/12,
    1/24 (square, honeycomb, kagome, triangular), the honeycomb warping c_6 = 3/2560 - (9/64)(D/J)^2 (eta_R vanishes
    at |D|/J = 120^-1/2), the square warping t/24, c_L = 3/4 and 2 (kagome, triangular); the dilute ratios
    zeta_B/eta = t^2/18 and eta_R/eta = 0.0129 t^4 [1 - 120 (D/J)^2]^2, 0.0119 t^2 (SM);
  * the kagome ferromagnet of input.toml (`qkt run`, [viscosity]): Chern numbers (+1, 0, -1); Berry curvature
    Omega_1 = (2/9sqrt3)(D/J) k^2 near Gamma; intrinsic Hall viscosity (lattice Kubo bubble = Berry form) against
    eta_H^(0) = -(1/36sqrt3 pi)(D/J) t^3 Li_3(z) (MT, SM Sec. Kagome) as t, D -> 0; eta^A = -eta_H; the collisional
    eta, zeta_B, eta_R of the run against the Python API;
  * the Neel honeycomb antiferromagnet (Bogoliubov stress vertex): reduced (a_k, b^dag_-k) and full BdG bases agree;
    PT forbids every odd viscosity at B = 0 (MT: "a PT-symmetric antiferromagnet has none"); a field breaks PT and
    gives eta_H odd in B (Kubo bubble = Berry form); the relaxation-time shear viscosity against the relativistic
    continuum E = sqrt(Delta^2 + c^2 k^2), Delta^2 = A^2 - (3JS)^2, c = 3JS/sqrt2, as T -> 0.
Conventions: package J = -J_ms (ferromagnets), K = -kappa_z, D = -D_ms; hbar = k_B = 1, lengths in the
nearest-neighbour distance, viscosities per unit area.  Writes docs/images/tutorial_38_viscosity_afm_kagome.png."""
import os
import sys
import time

import numpy as np
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, inputs, results_folder, load, save_figure, style, pick  # noqa: E402

from qinetic.engines import viscosity as V                    # noqa: E402
from qinetic.engines.kinetic import QKTGrid, band_curvature   # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402
from qinetic import symmetry as SY                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_38")
cfg = inputs(HERE)
t0 = time.time()
r = Report("Tutorial 38: viscosity of the kagome FM and the Neel AFM; bulk and rotational viscosities")
GRID = pick(dict(n_radial=32, n_angle=48), dict(n_radial=10, n_angle=12))     # Galerkin grid (quick: coarse)


def fm(lattice, D=0.0, shell_D=None, K=-0.02, extra=None):
    """Nearest-neighbour ferromagnet (J_ms = 1, S = 1) on a preset lattice, with an optional DMI."""
    c = {"model": {"name": lattice, "S": 1.0}, "lattice": {"type": lattice, "spins": [1] * {"square": 1,
         "triangular": 1, "honeycomb": 2, "kagome": 3}[lattice]},
         "interaction": [{"type": "heisenberg", "J": -1.0, "shell": 1}], "anisotropy": {"K": K}}
    if D:
        c["interaction"].append({"type": "dmi", "D": D, "shell": shell_D})
    return C.model_from_config(c)


# ------------------------------------------------------------------ 1. Galerkin channels l = 0, 4, 6 (SM tables)
for name, l, tab in (("F_zeta", 0, V.SM_F_ZETA), ("F_4", 4, V.SM_F4), ("F_6", 6, V.SM_F6)):
    worst = 0.0
    for iz, z in enumerate(tab["z"]):
        G = V.MagnonGalerkin(z, l=l, **GRID, **({"x_max": 8.0} if l == 6 else {}))
        for zeta, ref in zip(tab["zeta"], tab["F"][iz]):
            dec = 3 if abs(ref) < 10 else 2                         # decimals printed in the SM
            worst = max(worst, abs(G.F(zeta) - ref) / (0.5 * 10.0 ** -dec + 2e-4 * abs(ref)))
    r.true(f"{name}(z, zeta): {len(tab['z'])} x {len(tab['zeta'])} table, worst |diff| / (rounding + 2e-4)",
           worst <= 1.0, f"{worst:.2f}", source=f"SM Table {name}")
Gb = V.MagnonGalerkin(0.0, l=0, **GRID)
r.close("F_zeta(0+, 0)", Gb.F(0.0), 8.0, rtol=2e-5, source="SM: exact, Maxwellian [x^4]_perp")
r.close("bulk channel: max |A^(1)| / max |A^(0)|", np.abs(Gb.A1).max() / np.abs(Gb.A0).max(), 0.0, atol=1e-9,
        source="SM: A^(1) = 0 (quadrature residual)")
# F(zeta) - F(-zeta) = 4 zeta b.A^-1 A1 A^-1 b: the quadrature residual of A1 times the condition number of A
r.close("F_zeta(0+, 1.3) / F_zeta(0+, -1.3) - 1", Gb.F(1.3) / Gb.F(-1.3) - 1, 0.0, atol=1e-7,
        source="SM: even in zeta")
for zeta, ref in ((4, 12.7), (8, 17.9), (16, 23.4)):
    r.close(f"zeta^2 F_zeta(0+, zeta), zeta = {zeta}", zeta ** 2 * Gb.F(zeta), ref, atol=0.06,
            source="SM Sec. Bulk (c): log growth")
G4, G6, G2 = (V.MagnonGalerkin(0.0, l=l, **GRID, **({"x_max": 8.0} if l == 6 else {})) for l in (4, 6, 2))
r.close("F_4(0+, 0)", G4.F(0.0), 6.857, atol=5e-4, source="SM: exact eigenfunction")
r.close("F_6(0+, 0)", G6.F(0.0), 185.79, atol=0.02, source="SM: 185.8")
r.true("F_6(zeta) != F_6(-zeta) (interference)", abs(G6.F(1.0) - G6.F(-1.0)) > 1.0,
       f"{G6.F(1.0):.2f} vs {G6.F(-1.0):.2f}", source="SM")

# ------------------------------------------------------------------ 2. sources from the lowest band
models = {"square": fm("square"), "honeycomb": fm("honeycomb"), "kagome": fm("kagome"), "triangular": fm("triangular")}
ex = {k: V.band_expansion(m) for k, m in models.items()}
for k in models:
    r.close(f"lambda_L, {k} (bulk source lambda_L t)", ex[k]["lambda_T"], V.LAMBDA_L[k], rtol=1e-7,
            source="MT Eq. (zetaB)")
for k, cL in (("kagome", 3 / 4), ("triangular", 2.0)):
    up = V.universal_parameters(models[k], 0.02, 1.0)
    r.close(f"c_L, {k}", up["eta0_over_T"] * 0.02 ** 2, cL, rtol=1e-6, source="MT Eq. (eta0)")
r.close("square: rotation source a_4 T (t/24)", ex["square"]["rotation"][4], 1 / 24, rtol=1e-7,
        source="SM Sec. rotational viscosity of the square lattice")
for D in (0.0, 0.05, 0.1):
    eh = V.band_expansion(fm("honeycomb", D, 2))
    r.close(f"honeycomb warping |c_6|, D = {D}", eh["harmonics"][6][0], abs(3 / 2560 - 9 / 64 * D ** 2), rtol=1e-6,
            source="SM: 3/2560 - (9/64)(D/J)^2")
D0 = 120 ** -0.5
r.close("honeycomb: eta_R = 0 at |D|/J = 120^-1/2", V.band_expansion(fm("honeycomb", D0, 2))["rotation"][6], 0.0,
        atol=1e-8, source="MT: warpings cancel")
F_eta, F_z, F_4, F_6 = G2.F(0.0), Gb.F(0.0), G4.F(0.0), G6.F(0.0)
r.close("dilute contact limit: zeta_B / eta / t^2 (honeycomb)", (1 / 12) ** 2 * F_z / F_eta, 1 / 18, rtol=1e-4,
        source="SM: t^2/18")
r.close("dilute contact limit: eta_R / eta / t^4 (honeycomb, D = 0)", (1 / 120) ** 2 * F_6 / F_eta, 0.0129,
        atol=1e-4, source="SM: 0.0129 [1 - 120 (D/J)^2]^2")
r.close("dilute contact limit: eta_R / eta / t^2 (square)", (1 / 24) ** 2 * F_4 / F_eta, 0.0119, atol=1e-4,
        source="SM: 0.0119")
a6k, a6t = ex["kagome"]["rotation"][6], ex["triangular"]["rotation"][6]
print(f"rotation sources (not computed in [ST], 'n.c.'): kagome a_6 T^2 = {a6k:.8f} t^2 (= 1/{1 / a6k:.2f}), "
      f"triangular {a6t:.8f} t^2 (= 1/{1 / a6t:.1f})")

# ------------------------------------------------------------------ 3. the kagome ferromagnet of input.toml
kag = C.model_from_config(cfg)
J, S = 1.0, cfg["model"]["S"]
kz = -cfg["anisotropy"]["K"]
D_pkg = cfg["interaction"][1]["D"]
from qinetic.cli.main import topology                         # noqa: E402
ch = topology(kag, N=pick(60, 24))["chern"]
r.equal("Chern numbers (lowest band first)", list(ch), [1, 0, -1], source="SM: (+1, 0, -1) for D_ms > 0")
D = abs(D_pkg) * ch[0]                                         # D_ms
Nk = cfg["viscosity"]["N"]
g = QKTGrid(kag, N=Nk)
Om, kf = band_curvature(g)[..., 0], V.folded_k(g)
kk = np.sum(kf ** 2, -1)
sel = (kk > 1e-6) & (kk < pick(0.0025, 0.04))                  # quick mode: coarse grid, k < 0.2
om2 = np.mean(Om[sel] / kk[sel])
r.close("Omega_1 / (D/J) k^2 near Gamma, D = 0.1 (k < 0.05)", om2 / D, 2 / (9 * np.sqrt(3)), rtol=0.02,
        source="SM: 2/9sqrt3 + O(D^2, k^2)")
Ts = cfg["calculation"]["temperatures"]
ratio = {}
for T in Ts:
    ek = V.intrinsic_tensor(g, T)
    c = V.isotropic_coefficients(ek)
    ratio[T] = c["eta_H"] / V.eta_H_intrinsic_kagome(T, J, S, D, np.exp(-kz / T))
    if T == Ts[0]:
        r.close("intrinsic: Kubo bubble / Berry form", c["eta_H"] / V.isotropic_coefficients(
            V.intrinsic_tensor_berry(g, T))["eta_H"], 1.0, rtol=1e-10, source="SM Sec. odd viscosity")
        r.close("intrinsic: eta^A + eta_H", (c["eta_A"] + c["eta_H"]) / c["eta_H"], 0.0, atol=1e-10,
                source="SM: eta^A(0) = -eta_H(0)")
        r.close("intrinsic: anisotropy residual (C_3)", V.anisotropy_residual(ek), 0.0, atol=1e-10, source="isotropic")
for T in Ts[:3]:
    r.true(f"intrinsic eta_H, lattice / closed form, t = {T}", 1.0 < ratio[T] < 1 + 0.02 + 3.0 * T,
           f"{ratio[T]:.4f}", source="MT: -(1/36sqrt3 pi)(D/J) t^3 Li_3(z) [1 + O(t, D^2)]")
lim_D01 = 2 * ratio[Ts[0]] - ratio[Ts[1]]                      # linear extrapolation t -> 0 (t = 0.005, 0.01)
gs = QKTGrid(fm("kagome", 0.02 * np.sign(D_pkg), 1), N=Nk)
rs = [V.isotropic_coefficients(V.intrinsic_tensor(gs, T))["eta_H"]
      / V.eta_H_intrinsic_kagome(T, J, S, 0.02 * np.sign(D), np.exp(-kz / T)) for T in (0.0025, 0.005)]
r.close("eta_H lattice / closed form, t -> 0, D = 0.02 J", 2 * rs[0] - rs[1], 1.0, atol=3e-3,
        source="MT closed form, exact as t, D -> 0")
r.close("eta_H lattice / closed form, t -> 0, D = 0.1 J (= the O(D^2) curvature factor)", lim_D01,
        om2 / D / (2 / (9 * np.sqrt(3))), rtol=5e-3, source="Omega_1 / [(2/9sqrt3) D k^2] above")
r.true("sign: eta_H has the sign of -D_ms (as on the honeycomb lattice)", np.sign(c["eta_H"]) == -np.sign(D),
       source="MT")

# the run ([viscosity] of input.toml)
if os.path.isfile(os.path.join(out, "viscosity.json")):
    run = load(out, "viscosity.json")
    vc = cfg["viscosity"]
    gq = dict(n_radial=vc["n_radial"], n_angle=vc["n_angle"])
    exk = V.band_expansion(kag)
    for row in run["rows"]:
        T = row["T"]
        z, zeta = np.exp(-kz / T), T / (2 * S * kz)
        e0 = V.eta0(T, J, S, kz, 3 / 4)
        r.close(f"qkt run: shear eta, T = {T}", row["eta"], e0 * V.MagnonGalerkin(z, **gq).F(zeta), rtol=1e-6,
                source="(3/4)(JS T/kappa^2) F_eta, SM Sec. Kagome")
        r.close(f"qkt run: bulk zeta_B, T = {T}", row["zeta_B"],
                (exk["lambda_T"] * T) ** 2 * e0 * V.MagnonGalerkin(z, l=0, **gq).F(zeta), rtol=1e-6,
                source="(lambda_L t)^2 eta_0 F_zeta")
        r.close(f"qkt run: rotational eta_R, T = {T}", row["eta_R"],
                (exk["rotation"][6] * T ** 2) ** 2 * e0 * V.MagnonGalerkin(z, l=6, x_max=8.0, **gq).F(zeta),
                rtol=1e-6, source="(a_6 T^2)^2 eta_0 F_6")
        r.close(f"qkt run: intrinsic eta_H, T = {T}", row["intrinsic_eta_H"],
                V.isotropic_coefficients(V.intrinsic_tensor(g, T))["eta_H"], rtol=1e-10, source="V.intrinsic_tensor")
    r.close("qkt run: lambda_L of the kagome band (D = 0.1)", run["band"]["lambda_T"], exk["lambda_T"], rtol=1e-10,
            source="1/12 + O(D^2)")
    r.equal("qkt run: odd coefficients allowed", " ".join(sorted(run["magnetic_point_group"]["odd"])), "eta_A eta_H",
            source="SM: 6/mm'm'")
else:
    print(f"no {os.path.join(out, 'viscosity.json')}: run `qkt run` first for the [viscosity] rows")
print(f"kagome: {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ 4. Neel honeycomb antiferromagnet (Bogoliubov)
def afm(B=0.0, bdg=False, D=0.1, K=-0.02):
    """Tutorial 03 (Zyuzin and Kovalev, PRL 117, 217203 (2016)) with an easy axis K and a field B along z."""
    return C.model_from_config({
        "model": {"name": "Neel AFM", "S": 1.0, "bdg": bdg},
        "lattice": {"type": "honeycomb", "spins": [1, -1]},
        "interaction": [{"type": "heisenberg", "J": 1.0, "shell": 1}, {"type": "dmi", "D": D, "shell": 2}],
        "anisotropy": {"K": K}, "field": {"Bz": B}})


KA, BF, NA = -0.02, 0.05, pick(240, 60)
mpg0 = V.allowed_components(SY.magnetic_point_group(afm(0.0, bdg=True)))
mpgB = V.allowed_components(SY.magnetic_point_group(afm(BF, bdg=True)))
r.equal("AFM, B = 0: odd coefficients allowed (magnetic point group)", " ".join(mpg0["odd"]) or "none", "none",
        source="MT: PT-symmetric AFM has no Hall viscosity")
r.equal("AFM, B = 0.05: odd coefficients allowed", " ".join(sorted(mpgB["odd"])), "eta_A eta_H", source="PT broken")
etaH = {}
for B in (0.0, BF, -BF):
    ga, gb = QKTGrid(afm(B), N=NA), QKTGrid(afm(B, bdg=True), N=NA)
    T = 0.1
    ra, rb = V.rta_tensor(ga, T, 1.0), V.rta_tensor(gb, T, 1.0)
    ia, ib = V.intrinsic_tensor(ga, T), V.intrinsic_tensor(gb, T)
    etaH[B] = V.isotropic_coefficients(ia)["eta_H"]
    r.close(f"AFM B = {B:+g}: RTA, reduced vs full BdG basis (max diff / max)", np.abs(ra - rb).max() / np.abs(ra).max(),
            0.0, atol=1e-8, source="the same physics in two Nambu bases")
    if B:
        r.close(f"AFM B = {B:+g}: intrinsic eta_H, reduced / BdG", etaH[B] / V.isotropic_coefficients(ib)["eta_H"], 1.0,
                rtol=1e-8, source="")
        r.close(f"AFM B = {B:+g}: intrinsic eta_H, Kubo / Berry form", etaH[B] / V.isotropic_coefficients(
            V.intrinsic_tensor_berry(ga, T))["eta_H"], 1.0, rtol=1e-10, source="SM identity")
r.close("AFM B = 0: eta_H / eta_H(B = 0.05)", etaH[0.0] / etaH[BF], 0.0, atol=1e-10, source="PT")
r.close("AFM: eta_H(B) + eta_H(-B)", (etaH[BF] + etaH[-BF]) / etaH[BF], 0.0, atol=1e-10, source="odd in B")
print(f"AFM eta_H at T = 0.1, B = {BF}: {etaH[BF]:.4e} (hbar/a^2)")

# relaxation-time shear viscosity against the relativistic continuum, B = 0 and B = BF
A = 3.0 + (2 * 1.0 - 1) * abs(KA)                              # 3JS + (2S - 1)|K| (quantum anisotropy term)
Dl, cv = np.sqrt(A ** 2 - 9.0), 3.0 / np.sqrt(2)


def eta_continuum(T, B):
    """eta_xyxy / tau = (1/T) sum_s int d^2k/(2pi)^2 n(1+n) (v_x k_y)^2
                      = (c^4 / 16 pi T) sum_{s = +-1} int dk k^5 n(1+n)(E - s B) / E^2,  E = sqrt(Delta^2 + c^2 k^2)
    (two branches of spin -+1, v = c^2 k / E, angular average of cos^2 sin^2 = 1/8)."""
    def f(k, s):
        E = np.sqrt(Dl ** 2 + cv ** 2 * k ** 2)
        x = (E - s * B) / T
        return k ** 5 * 0.25 / np.sinh(0.5 * x) ** 2 / E ** 2
    return cv ** 4 / (16 * np.pi * T) * sum(quad(f, 0, 40 * np.sqrt(T) + 2.0, args=(s,), limit=400)[0] for s in (1, -1))


rta_ratio = {}
for B in (0.0, BF):
    ga = QKTGrid(afm(B), N=NA)
    r.close(f"AFM B = {B:g}: gap", float(np.min(np.abs(ga.L))), Dl - B, rtol=1e-6, source="sqrt(A^2 - 9J^2S^2) - B")
    for T in (0.03, 0.06):
        rta_ratio[(B, T)] = V.isotropic_coefficients(V.rta_tensor(ga, T, 1.0))["eta"] / eta_continuum(T, B)
    for T in (0.03, 0.06):
        r.true(f"AFM B = {B:g}: RTA eta (lattice) / continuum, T = {T}", abs(rta_ratio[(B, T)] - 1) < 3.0 * T,
               f"{rta_ratio[(B, T)]:.4f}", source="relativistic magnons, corrections O(T/JS)")
print(f"AFM: {time.time() - t0:.0f} s")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
a = ax[0]
zz = np.linspace(-1.5, 6.0, pick(91, 7))
for G, lab, ls, ref in ((Gb, r"$F_\zeta$ (bulk, $l=0$)", "-", V.SM_F_ZETA), (G4, r"$F_4$ (rotation, square)", "--", V.SM_F4),
                        (G6, r"$F_6/25$ (rotation, hexagonal)", ":", V.SM_F6)):
    sc = 25.0 if G is G6 else 1.0
    a.plot(zz, [G.F(x) / sc for x in zz], ls, color=COLOR["spin"], label=lab)
    zr = np.array(ref["zeta"]); Fr = np.array(ref["F"][0])
    if G is Gb:
        zr, Fr = np.r_[zr, -zr[1:]], np.r_[Fr, Fr[1:]]
    a.plot(zr, Fr / sc, "o", ms=4, mfc="none", color=MUTED)
a.plot([], [], "o", ms=4, mfc="none", color=MUTED, label="SM tables")
a.set_xlabel(r"$\zeta = k_BT/2S\kappa_z$"); a.set_ylabel(r"$F(0^+,\zeta)$"); a.legend(fontsize=7)
a = ax[1]
tt = np.array(Ts)
a.loglog(tt, [abs(V.isotropic_coefficients(V.intrinsic_tensor(g, t))["eta_H"]) for t in tt], "o-", ms=4,
         color=COLOR["heat"], label=r"$|\eta_H|$ lattice Kubo bubble")
tf = np.geomspace(tt[0], tt[-1], pick(40, 5))
a.loglog(tf, [abs(V.eta_H_intrinsic_kagome(t, J, S, D, np.exp(-kz / t))) for t in tf], "--", color=MUTED,
         label=r"$\frac{1}{36\sqrt{3}\pi}\frac{D}{J}t^3{\rm Li}_3(z)$ (MT)")
a.set_xlabel(r"$t = k_BT/JS$"); a.set_ylabel(r"$|\eta_H|$  ($\hbar/a^2$)"); a.legend(fontsize=7)
a.set_title("kagome ferromagnet", fontsize=9)
a = ax[2]
Bs = np.linspace(-0.1, 0.1, pick(9, 3))
for T, ls in ((0.1, "-"), (0.2, "--")):
    a.plot(Bs, [V.isotropic_coefficients(V.intrinsic_tensor(QKTGrid(afm(b), N=pick(120, 30)), T))["eta_H"] for b in Bs], ls,
           marker="o", ms=3, color=COLOR["heat"], label=f"T = {T} JS")
a.axhline(0, color=MUTED, lw=0.6); a.axvline(0, color=MUTED, lw=0.6)
a.set_xlabel(r"field $B$ ($JS$)"); a.set_ylabel(r"$\eta_H$  ($\hbar/a^2$)"); a.legend(fontsize=7)
a.set_title("Neel AFM: PT broken by the field", fontsize=9)
for a_, lab in zip(ax, "abc"):
    a_.set_title(f"({lab})", loc="left", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_38_viscosity_afm_kagome", out)
print(f"({time.time() - t0:.0f} s)")
r.finish()
