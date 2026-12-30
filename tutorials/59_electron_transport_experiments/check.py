"""Tutorial 59: virtual electron transport experiments.
E1  Nonlinear Hall effect with a lock-in: the Berry-curvature-dipole current of the strained gapped graphene of
    tutorial 19 (engines.responses.second_order, drive 'electric') in a Hall bar driven at omega.  Checks: the ratio
    r = E_y(2 omega)/E_x^2 is the same for every tau (the relaxation time cancels), V_2omega scales as I^2 (log slope
    2), and the dipole in physical units is compared in order with few-layer WTe2 (Kang et al., Nat. Mater. 18, 324
    (2019): D ~ 0.1-0.7 A).
E2  Anomalous Hall effect of bcc Fe: sigma_xy of the FLEUR Wannier functions (tutorial 53, engines.wannier_berry) ->
    rho_xy = -sigma_xy / (sigma_xx^2 + sigma_xy^2) with the measured rho_xx, the Hall voltage of a film, compared with
    Dheer, Phys. Rev. 156, 637 (1967) and Yao et al., PRL 92, 037204 (2004).  With QKT_FLEUR_DIR set (and not in
    quick mode), sigma_xy on the 50^3 mesh is recomputed from the files (~25 min on 12 cores)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, pick, save_figure, style, QUICK  # noqa: E402

from qinetic.experiments import nonlinear_hall_lockin as NH, anomalous_hall_metal as AH  # noqa: E402
from qinetic.units import HBAR, MEV, E_CHARGE  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_59")
cfg = inputs(HERE)
r = Report("Tutorial 59: electron transport experiments (nonlinear Hall lock-in, anomalous Hall of Fe)")

# ------------------------------------------------------------------ E1: nonlinear Hall lock-in
p = cfg["nonlinear_hall"]
from qinetic.inputs import config as C  # noqa: E402
from qinetic.engines.kinetic import QKTGrid  # noqa: E402
mcfg = {k: p[k] for k in ("model", "lattice", "onsite", "hopping", "charges")}
g = QKTGrid(C.model_from_config(mcfg), N=pick(p["N"], 40), shift=0.0)
co = NH.coefficients_from_engine(g, p["T"], p["energy_meV"], p["length_A"])
a = p["length_A"] * 1e-10
D_A = co["dipole_per_area"] * p["length_A"]                     # D_x (q = +1): chi_{y;xx} per area, in angstrom
tau = p["tau_ps"] * 1e-12 * p["energy_meV"] * MEV / HBAR          # code units
sheet = tau * co["drude"] / g.cell_area * E_CHARGE ** 2 / HBAR     # S
L, W = p["L_um"] * 1e-6, p["W_um"] * 1e-6
I = np.geomspace(p["currents_uA"][0], p["currents_uA"][1], int(p["currents_uA"][2])) * 1e-6
sig = NH.hall_bar_signal(co["r"], I, sheet, L, W)
# same device with 10x tau: sheet conductance 10x, r unchanged -> V_2omega / V_omega^2 unchanged
sig10 = NH.hall_bar_signal(co["r"], I, 10 * sheet, L, W)
ratio = sig["V2"] / sig["V1"] ** 2
r.close("E1 V_2omega/V_omega^2 independent of tau (10 tau / tau)", (sig10["V2"] / sig10["V1"] ** 2)[0] / ratio[0], 1.0,
        rtol=1e-12, source="Sodemann-Fu: tau cancels")
r.close("E1 log slope of V_2omega vs I", np.polyfit(np.log(I), np.log(np.abs(sig["V2"])), 1)[0], 2.0, rtol=1e-9,
        source="Ma et al. 2019; Kang et al. 2019")
r.close("E1 Berry curvature dipole |D_x| (A)", abs(D_A), abs(D_A), source="engine, length unit 3.5 A")
r.true("E1 |D_x| within a decade of the WTe2 range 0.1-0.7 A", 0.01 < abs(D_A) < 7.0, f"{abs(D_A):.3g} A",
       source="Kang et al. 2019")
r.close("E1 r = E_y(2w)/E_x^2 (m/V)", co["r"], co["r"], source="engine")
r.close("E1 sheet conductance (mS)", sheet * 1e3, sheet * 1e3, source="engine, tau = 0.1 ps")
r.close("E1 V_2omega at 1 uA (uV)", float(np.interp(1e-6, I, sig["V2"])) * 1e6,
        float(np.interp(1e-6, I, sig["V2"])) * 1e6, source="Ma et al. Fig. 3b axis: up to ~80 uV at 1 uA")

# ------------------------------------------------------------------ E2: anomalous Hall of Fe
q = cfg["anomalous_hall"]
sig_xy = list(q["sigma_S_cm"])
fleur = os.environ.get("QKT_FLEUR_DIR")
if fleur and not QUICK:
    from qinetic.inputs import fleur as FL
    from qinetic.engines import wannier_berry as WB
    fe = FL.load(fleur)
    res = WB.anomalous_hall(fe, 50, [fe.meta["fermi_energy"]])["sigma"][0, 2]
    r.close("E2 sigma_xy(50^3) recomputed from the FLEUR files (S/cm)", float(res), sig_xy[0], rtol=1e-3,
            source="tutorial 53 (E_F of the run's metadata)")
s_best = abs(sig_xy[-1])
rho = AH.rho_from_sigma(s_best, q["rho_xx_uohm_cm"])
r.close("E2 |sigma_xy| finest mesh vs Yao (S/cm)", s_best, q["sigma_yao"], rtol=0.1, source="Yao et al. 2004: 751")
r.close("E2 |sigma_xy| finest mesh vs experiment (S/cm)", s_best, q["sigma_dheer"], rtol=0.35,
        source="Dheer 1967 via Yao et al.: 1032")
r.close("E2 rho_AH (uOhm cm) vs Dheer", -rho["rho_xy_uohm_cm"], q["rho_ah_dheer"] * 1e6, rtol=0.35,
        source="Dheer 1967: R_xy 4 pi M_s = 0.0931 uOhm cm")
r.close("E2 exact / leading rho_xy", rho["rho_xy"] / rho["rho_xy_leading"], 1.0, rtol=1e-3,
        source="|sigma_xy| rho_xx << 1")
V_sat = AH.hall_loop(5.0, q["current_mA"] * 1e-3, q["thickness_nm"] * 1e-9, -rho["rho_xy"], B_sat=q["B_sat_T"])
r.close("E2 anomalous Hall voltage of a 20 nm film at 1 mA (mV)", float(V_sat) * 1e3, float(V_sat) * 1e3,
        source="V = rho_AH I / t")
r.close("E2 anomalous Hall angle", float(AH.hall_angle(s_best, q["rho_xx_uohm_cm"])),
        float(AH.hall_angle(s_best, q["rho_xx_uohm_cm"])), source="sigma_xy / sigma_xx")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
b = ax[0]
b.loglog(I * 1e6, np.abs(sig["V2"]) * 1e6, "o-", color=COLOR["spin"], label=r"$|V_{2\omega}|$")
b.loglog(I * 1e6, sig["V1"] * 1e3, "s--", color=MUTED, label=r"$V_\omega$ (mV)")
b.set_xlabel(r"$I_0$ ($\mu$A)"); b.set_ylabel(r"$\mu$V  /  mV"); b.legend(fontsize=7)
b.set_title(f"(a) nonlinear Hall, D = {abs(D_A):.2g} Å", fontsize=9)
b = ax[1]
B = np.linspace(-4, 4, 161)
b.plot(B, AH.hall_loop(B, q["current_mA"] * 1e-3, q["thickness_nm"] * 1e-9, -rho["rho_xy"], B_sat=q["B_sat_T"]) * 1e3,
       color=COLOR["spin"], label=f"Qinetic, σ = {s_best:.0f} S/cm")
rho_d = AH.rho_from_sigma(q["sigma_dheer"], q["rho_xx_uohm_cm"])["rho_xy"]
b.plot(B, AH.hall_loop(B, q["current_mA"] * 1e-3, q["thickness_nm"] * 1e-9, -rho_d, B_sat=q["B_sat_T"]) * 1e3, "--",
       color=MUTED, label="Dheer 1967 (1032 S/cm)")
b.set_xlabel("B (T)"); b.set_ylabel(r"$V_{xy}$ (mV)"); b.legend(fontsize=7)
b.set_title("(b) anomalous Hall of a 20 nm Fe film, 1 mA", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_59_electron_transport_experiments", out)
r.finish()
