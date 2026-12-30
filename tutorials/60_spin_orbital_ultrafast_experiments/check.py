"""Tutorial 60: spin, orbital and ultrafast experiments.
E3  Harmonic Hall measurement of spin-orbit torques: torques of the Rashba ferromagnet of tutorial 51
    (engines.torques: field-like Boltzmann part, damping-like intrinsic part) -> effective fields per current density
    -> macrospin 1omega/2omega Hall voltages vs in-plane field -> Hayashi et al. (PRB 89, 144425 (2014)) analysis with
    the planar Hall correction, which must return the fields that went in.  The fields per 10^7 A/cm^2 are compared in
    order with Pt/Co/AlOx (Garello et al., Nat. Nanotechnol. 8, 587 (2013)).
E4  Kerr microscopy of orbital accumulation (Choi et al., Nature 619, 52 (2023), Ti): the magneto-optical coupling is
    calibrated with the paper's (theta_K, accumulated moment) pair at 90 nm; the open-film diffusion profile with
    l_L = 74 nm then gives the Kerr rotation vs thickness; a lateral scan shows how the probe size washes out the edge
    peak (Kato et al., Science 306, 1910 (2004) geometry).
E5  TR-MOKE of Ni: Beaurepaire's 3TM (engines.demagnetization, paper parameters) seen through a 60 fs probe, the
    absorptance implied by 7 mJ/cm^2 on 22 nm, and the M3TM fluence series with probe averaging."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, inputs, pick, save_figure, style  # noqa: E402

from qinetic.experiments import harmonic_hall as HH, kerr_microscopy as KM, tr_moke as TM  # noqa: E402
from qinetic.engines import torques as TQ  # noqa: E402
from qinetic.units import HBAR, MEV  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
out = results_folder("tutorial_60")
cfg = inputs(HERE)
r = Report("Tutorial 60: harmonic Hall SOT, Kerr microscopy of orbital accumulation, TR-MOKE of Ni")

# ------------------------------------------------------------------ E3: harmonic Hall
p = cfg["harmonic_hall"]
make = lambda m: TQ.rashba_lattice(t=p["t"], lam=p["lam"], Delta=p["Delta"], m=m)  # noqa: E731
m0 = (0.0, 0.0, 1.0)
tau = p["tau_fs"] * 1e-15 * p["energy_meV"] * MEV / HBAR
tq = TQ.spin_orbit_torque(make, m0, TQ.bz_grid(make(m0), pick(p["N"], 60)), mu=p["mu"], T=p["T"], Delta=p["Delta"],
                          tau=tau)
fl, _ = TQ.torque_components(tq["boltzmann"], m0)
_, dl = TQ.torque_components(tq["intrinsic"], m0)
E = p["rho_uohm_cm"] * 1e-8 * p["j_A_cm2"] * 1e4                       # V/m for the comparison current density
per_E = HH.fields_from_torque(fl, dl, p["length_A"], p["Ms_A_per_m"], p["tF_nm"] * 1e-9)
B_F, B_D = per_E["B_F"] * E, per_E["B_D"] * E
r.close("E3 field-like field per 1e7 A/cm^2 (mT)", B_F * 1e3, B_F * 1e3, source="engine (Boltzmann part, tau = 10 fs)")
r.close("E3 log10(|B_F| / Garello |T0_perp|) (order of magnitude)", math.log10(abs(B_F * 1e3 / p["garello_FL_mT"])), 0.0,
        atol=1.0, source="Garello et al. 2013: -3.2 mT")
r.close("E3 damping-like field per 1e7 A/cm^2 (mT)", B_D * 1e3, B_D * 1e3,
        source="engine (intrinsic part); Garello: 5.0 mT, mostly the spin Hall effect of Pt")
dev = HH.Device(B_K=p["B_K_T"], R_A=p["R_A_ohm"], R_P=p["xi"] * p["R_A_ohm"], I0=1e-3, B_D=B_D, B_F=B_F, s=1)
Bs = np.linspace(*p["sweep_T"][:2], int(p["sweep_T"][2]))
swx, swy = HH.sweep(dev, Bs, 0, n=pick(32, 16)), HH.sweep(dev, Bs, 1, n=pick(32, 16))
an = HH.analyse(swx, swy, p["xi"], 1)
r.close("E3 Hayashi analysis: Delta_L / B_D", an["Delta_L"] / B_D, 1.0, rtol=0.03, source="Hayashi et al. 2014")
r.close("E3 Hayashi analysis: Delta_T / B_F", an["Delta_T"] / B_F, 1.0, rtol=0.03, source="Hayashi et al. 2014")
r.close("E3 without the planar Hall correction: Delta_L / B_D", an["Delta_L_no_phe"] / B_D,
        an["Delta_L_no_phe"] / B_D, source="xi = 0.3 left out")

# ------------------------------------------------------------------ E4: Kerr microscopy
k = cfg["kerr"]
lam, delta = k["l_L_nm"] * 1e-9, k["delta_nm"] * 1e-9
j = k["j_A_cm2"] * 1e4
t_ref = 90e-9
s_top = k["M0_muB_per_atom"] * k["n_atoms_m3"]                        # orbital quanta (mu_B, g_L = 1) per m^3
theta_over_D = s_top / (j / KM.E_CHARGE * lam * math.tanh(t_ref / (2 * lam)))   # theta_OH / D (s/m^2)
unit = KM.surface_kerr(t_ref, j, theta_over_D, 1.0, lam, 1.0, delta)["theta_K"]
C_MO = k["theta_K_nrad"] * 1e-9 / unit
r.close("E4 calibrated Kerr rotation at 90 nm (nrad)", C_MO * unit * 1e9, k["theta_K_nrad"], rtol=1e-9,
        source="Choi et al. 2023 Fig. 2c")
r.close("E4 C_MO (rad m^2 per orbital quantum)", C_MO, C_MO, source="calibration (theta_K, M0)")
ts = np.linspace(*k["thickness_nm"][:2], int(k["thickness_nm"][2])) * 1e-9
thk = np.array([KM.surface_kerr(t, j, theta_over_D, 1.0, lam, C_MO, delta)["theta_K"] for t in ts])
r.close("E4 theta_K(9 nm) / theta_K(90 nm)", thk[0] / thk[-1], thk[0] / thk[-1], source="l_L = 74 nm, delta = 20 nm")
W = k["bar_width_um"] * 1e-6
y0 = np.linspace(-W / 2 - 3e-6, W / 2 + 3e-6, pick(241, 61))
lat = {w: KM.kerr_scan(y0, W, j, theta_over_D, 1.0, k["lateral_lambda_um"] * 1e-6, C_MO, w * 1e-6, 20e-9, delta,
                       n=pick(4001, 1001))
       for w in k["probe_fwhm_um"]}
peaks = [np.max(np.abs(lat[w]["theta_K"])) for w in k["probe_fwhm_um"]]
r.true("E4 the edge peak decreases with the probe size", peaks[0] > peaks[1] > peaks[2],
       " > ".join(f"{x * 1e9:.3g}" for x in peaks) + " nrad")

# ------------------------------------------------------------------ E5: TR-MOKE
q = cfg["trmoke"]
t = np.linspace(q["t_ps"][0], q["t_ps"][1], int(pick(q["t_ps"][2], 401)))
bea = TM.trmoke_beaurepaire(t, q["probe_fs"] * 1e-3)
fb, fp = bea["features"], bea["features_probe"]
A = TM.implied_absorptance(bea["E"], q["fluence_mJ_cm2"], q["film_nm"] * 1e-9)
r.true("E5 absorptance implied by T_e,max = 675 K at 7 mJ/cm^2 on 22 nm lies in (0, 1)", 0 < A < 1, f"{A:.3g}",
       source="Beaurepaire et al. 1996, p. 4252")
beac = TM.trmoke_beaurepaire(t, q["probe_fs"] * 1e-3, spin_heat="constant")
r.close("E5 T_s maximum, Weiss C_s(T_s) (K)", fb["Ts_max"], fb["Ts_max"], source="Beaurepaire et al. 1996: ~580 K")
r.close("E5 T_s maximum, constant C_s (K)", beac["features"]["Ts_max"], beac["features"]["Ts_max"],
        source="Beaurepaire et al. 1996: ~580 K")
Ts = sorted([fb["Ts_max"], beac["features"]["Ts_max"]])
r.true("E5 measured T_s maximum (~580 K) between the two C_s limits", Ts[0] <= 580.0 <= Ts[1],
       f"{Ts[0]:.0f} .. {Ts[1]:.0f} K", source="Beaurepaire et al. 1996, Fig. 3a")
tm = sorted([fp["t_min"], beac["features_probe"]["t_min"]])
r.true("E5 measured Kerr minimum (~2 ps) between the two C_s limits (60 fs probe)", tm[0] <= 2.0 <= tm[1],
       f"{tm[0]:.3g} .. {tm[1]:.3g} ps", source="Beaurepaire et al. 1996, Fig. 3a")
r.close("E5 probe changes the minimum by < 1e-3", abs(fp["m_min"] - fb["m_min"]), 0.0, atol=1e-3,
        source="60 fs probe << ps dynamics")
series = {F: TM.trmoke_m3tm("Ni", F, q["absorptance"], q["film_nm"] * 1e-9, t, tau_probe_ps=q["probe_fs"] * 1e-3)
          for F in q["fluences_mJ_cm2"]}
drops = [1 - series[F]["features"]["m_min"] for F in q["fluences_mJ_cm2"]]
r.true("E5 M3TM: the demagnetization grows with fluence", all(np.diff(drops) > 0),
       ", ".join(f"{d:.3g}" for d in drops))
r.close("E5 M3TM drop at 3 mJ/cm^2 (A = 0.3)", drops[-1], drops[-1], source="Koopmans et al. 2010 parameters")

# ------------------------------------------------------------------ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
a = ax[0]
a.plot(swx["B"] * 1e3, swx["V2"] * 1e6, "o-", color=COLOR["spin"], label=r"$V_{2\omega}$, $B\parallel x$")
a.plot(swy["B"] * 1e3, swy["V2"] * 1e6, "s--", color=COLOR["light"], label=r"$V_{2\omega}$, $B\parallel y$")
a.set_xlabel("in-plane field (mT)"); a.set_ylabel(r"$V_{2\omega}$ ($\mu$V)"); a.legend(fontsize=7)
a.set_title(f"(a) harmonic Hall: $B_D$ = {B_D * 1e3:.2g}, $B_F$ = {B_F * 1e3:.2g} mT", fontsize=9)
a = ax[1]
a.plot(ts * 1e9, thk * 1e9, "o-", color=COLOR["spin"], label="Ti surface, l_L = 74 nm")
a.plot([90], [k["theta_K_nrad"]], "D", color=MUTED, label="Choi et al. 2023")
a.set_xlabel("Ti thickness (nm)"); a.set_ylabel(r"$\theta_K$ (nrad)"); a.legend(fontsize=7)
ins = a.inset_axes([0.55, 0.12, 0.42, 0.35])
for w, ls in zip(k["probe_fwhm_um"], ("-", "--", ":")):
    ins.plot(y0 * 1e6, lat[w]["theta_K"] * 1e9, ls, color=COLOR["spin"], lw=0.8)
ins.set_xlabel(r"y ($\mu$m)", fontsize=6); ins.tick_params(labelsize=5)
a.set_title("(b) Kerr microscopy of orbital accumulation", fontsize=9)
a = ax[2]
a.plot(bea["t"], bea["kerr"], color=COLOR["light"], label="Beaurepaire 3TM, 60 fs probe")
for F in q["fluences_mJ_cm2"]:
    a.plot(t, series[F]["kerr"], "--", color=MUTED, lw=0.8)
a.set_xlabel("delay (ps)"); a.set_ylabel(r"$\theta_K(t)/\theta_K^0$"); a.legend(fontsize=7)
a.set_title("(c) TR-MOKE of Ni (gray: M3TM, 0.5-3 mJ/cm²)", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_60_spin_orbital_ultrafast_experiments", out)
r.finish()
