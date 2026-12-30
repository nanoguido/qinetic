"""Tutorial 48: accumulation of spin, orbital angular momentum, heat and charge at surfaces and interfaces
(qinetic.engines.accumulation).  Checks:
  * the drift-diffusion solver against closed forms: the open-bar profile sinh(y/lambda)/cosh(W/2lambda) of spin Hall
    accumulation (S. Zhang, PRL 85, 393 (2000)); the conserved (Hall) limit; the spin current a source film injects
    into a sink, 1 - sech(d/lambda) for a perfect sink (L. Liu, T. Moriyama, D. C. Ralph and R. A. Buhrman, PRL 106,
    036601 (2011)) and its finite-conductance form (derived below); the spin Hall magnetoresistance of Chen et al.,
    PRB 87, 144411 (2013), Eq. 9; magnet | metal side contacts against experiments.edge_accumulation and the closed
    form of Zhang and Cheng, Phys. Rev. Applied 16, 034035 (2021), Eq. 5; orbital accumulation with a long orbital
    diffusion length (D. Go and H.-W. Lee, PRR 2, 013177 (2020));
  * the coefficients from the engine (Neel antiferromagnet of input.toml): susceptibility and Boltzmann conductivities
    against experiments.edge_accumulation and lifetimes.drude_tensor, the spin relaxation time from Gilbert damping,
    the magnon spin Nernst accumulation; the magnon orbital (L^z) channel (zero by PT in the antiferromagnet,
    finite in the ferromagnet);
  * check_microscopic.py (kinetic ribbon against drift-diffusion) and check_strained_cut.py (net second-order heat
    current through a cut of a strained antiferromagnet, kappa_xyy - kappa_yxy), run as separate scripts when present.
Units: SI in the first block, code units (J1 = 1, nearest-neighbour distance 1, hbar = k_B = 1, per unit area) in the
engine block.  Writes docs/images/tutorial_48_surface_interface_accumulation.png."""
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from checks import Report, results_folder, save_figure, style, pick, run_subscripts  # noqa: E402

from qinetic.engines import accumulation as AC                # noqa: E402
from qinetic.engines import lifetimes as LT                   # noqa: E402
from qinetic.engines import responses as RS                   # noqa: E402
from qinetic.engines.kinetic import QKTGrid                   # noqa: E402
from qinetic.experiments import edge_accumulation as EA       # noqa: E402
from qinetic.inputs import config as C                        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
out = results_folder("tutorial_48")
os.makedirs(out, exist_ok=True)
r = Report("Tutorial 48: surface and interface accumulation (drift-diffusion, engine coefficients)")

# ============================================================ 1. closed forms (SI, illustrative Pt-like metal)
sig_c, lam_s, theta, jc = 2.0e6, 1.5e-9, 0.1, 1.0e11            # S/m, m, -, A/m^2
W = 10e-9
spin = AC.Layer(W, 0.5 * sig_c, lam_s, theta * jc)              # phi = mu_s/e, channel conductivity sigma_c/2
prof = AC.solve_stack([spin])
y = np.linspace(0.0, W, 201)
closed = AC.open_bar_profile(theta * jc, 0.5 * sig_c, lam_s, W, y - W / 2)
r.close("spin Hall accumulation, max |phi - closed form| / phi_edge", np.max(np.abs(prof.phi(y) - closed)) / closed[-1],
        0.0, atol=1e-12, source="Zhang 2000: sinh(y/l)/cosh(W/2l)")
r.close("mu_s/e at the edge (uV), W = 10 nm", 1e6 * prof.phi(W)[0],
        1e6 * 2 * lam_s * theta * jc / sig_c * np.tanh(W / (2 * lam_s)), rtol=1e-12, source="2 l theta j_c tanh(W/2l)/sigma")
r.close("open faces: current at the surfaces / j_SH", max(abs(prof.current(0.0)[0]), abs(prof.current(W)[0])) / (theta * jc),
        0.0, atol=1e-12, source="n.j = 0")

# conserved channel: Hall field of a bar, neutral
hall = AC.solve_stack([AC.Layer(W, sig_c, np.inf, 1e7)])
r.close("conserved channel: phi(W) - phi(0) = j_src W / sigma", hall.phi(W)[0] - hall.phi(0.0)[0], 1e7 * W / sig_c,
        rtol=1e-12, source="Hall voltage")
r.close("conserved channel: net accumulated charge", hall.accumulated(0), 0.0, atol=1e-25, source="neutrality")

# source film on a sink: spin current injected through the interface
d1, lam2, d2 = 4e-9, 1.0e-9, 20e-9
for G in (1e13, 1e15, np.inf):
    film = AC.Layer(d1, 0.5 * sig_c, lam_s, theta * jc)
    sink = AC.Layer(d2, 0.5 * sig_c, lam2, 0.0)
    st = AC.solve_stack([film, sink], interfaces=[G])
    _, j_int = st.face_values(1, -1)
    Z2 = lam2 / (0.5 * sig_c) / np.tanh(d2 / lam2)                # impedance of the sink layer
    Geff = 1.0 / (1.0 / G + Z2)
    eta = Geff * lam_s / (0.5 * sig_c)
    c, s = np.cosh(d1 / lam_s), np.sinh(d1 / lam_s)
    r.close(f"film -> sink, G = {G:.0e} S/m^2: j_int / j_SH", j_int / (theta * jc), eta * (c - 1) / (s + eta * c),
            rtol=1e-10, source="eta (cosh - 1)/(sinh + eta cosh)")
    r.close(f"  continuity of the current at the interface (G = {G:.0e})", st.face_values(1, 1)[1] - j_int, 0.0,
            atol=1e-9 * theta * jc, source="j_1 = j_2")
perfect = AC.solve_stack([AC.Layer(d1, 0.5 * sig_c, lam_s, theta * jc)], bottom=0.0, top=np.inf)
r.close("perfect sink: j_int / j_SH", perfect.current(d1)[0] / (theta * jc), 1 - 1 / np.cosh(d1 / lam_s), rtol=1e-12,
        source="Liu et al. 2011: 1 - sech(d/l)")

# spin Hall magnetoresistance
G_r = 4e14
smr_d = np.linspace(0.5e-9, 15e-9, 30)
smr_num = np.array([AC.spin_hall_magnetoresistance(theta, lam_s, d, sig_c, G_r)[0] for d in smr_d])
smr_cf = AC.smr_closed_form(theta, lam_s, smr_d, sig_c, G_r)
r.close("SMR Delta rho_1/rho, max relative deviation (0.5-15 nm)", np.max(np.abs(smr_num / smr_cf - 1)), 0.0, atol=1e-5,
        source="Chen et al. 2013, Eq. 9")
r.close("SMR maximum at d (nm)", 1e9 * smr_d[np.argmax(smr_num)], 1e9 * smr_d[np.argmax(smr_cf)], rtol=1e-12,
        source="Chen et al. 2013")

# magnet | metal side contacts: three-layer stack against experiments.edge_accumulation
mag = EA.MagnonSpinTransport.from_length(alpha_xy=2e19, sigma_m=1e22, chi=1e44, length=1e-6)
pt = EA.MetalContact(G_s=1e28, thickness=5e-9, lambda_e=1.5e-9, sigma_c=2e6)
w_bar, dxT = 3e-6, 1e5
res = EA.solve(mag, w_bar, dxT, top=pt, bottom=pt)
metal = AC.Layer(pt.thickness, pt.sigma_e, pt.lambda_e, 0.0)
bar = AC.Layer(w_bar, mag.sigma_m, mag.length, mag.alpha_xy * dxT, mag.chi)
st = AC.solve_stack([metal, bar, metal], interfaces=[pt.G_s, pt.G_s])
yy = np.linspace(-0.45, 0.45, 6) * w_bar                     # mu is odd: avoid y = 0
r.close("magnet | Pt stack: mu(y) / edge_accumulation.solve, max deviation",
        np.max(np.abs(st.phi(yy + pt.thickness + w_bar / 2) / res.mu(yy) - 1)), 0.0, atol=1e-9,
        source="experiments.edge_accumulation")
r.close("magnet | Pt stack: spin current into the top Pt / closed form", st.face_values(2, -1)[1],
        EA.symmetric_contact_current(mag, w_bar, dxT, pt), rtol=1e-9, source="Zhang and Cheng 2021, Eq. 5")

# orbital accumulation: long orbital diffusion length (illustrative 50 nm) next to the short spin length
lam_L, W_L = 50e-9, 100e-9
orb = AC.solve_stack([AC.Layer(W_L, 0.5 * sig_c, lam_L, 1.0)])
yl = np.linspace(0, W_L, 101)
r.close("orbital accumulation profile, max |phi - closed form| / phi_edge",
        np.max(np.abs(orb.phi(yl) - AC.open_bar_profile(1.0, 0.5 * sig_c, lam_L, W_L, yl - W_L / 2))) / orb.phi(W_L)[0],
        0.0, atol=1e-12, source="Go and Lee 2020 (drift-diffusion of L)")

# ============================================================ 2. coefficients from the engine (code units)
T, tau, alpha_G, N = 1.0, 2.0, 0.01, pick(60, 24)
model = C.model_from_config(C.load(os.path.join(HERE, "input.toml")))
g = QKTGrid(model, N=N)
A = g.cell_area
bc = AC.bulk_channels(g, T, tau, axis=1)
r.close("chi_s (per area) / edge_accumulation.spin_susceptibility", bc.chi[0, 0],
        EA.spin_susceptibility(g, T) / A, rtol=1e-10, source="band sum q^2 n(1+n)/T")
r.close("sigma_s = tau sum q^2 v_y^2 n(1+n)/T / lifetimes.drude_tensor", bc.sigma[0, 0],
        LT.drude_tensor(g, T, tau, "spin")[1, 1], rtol=1e-10, source="Boltzmann")
r.close("sigma_TT / kappa_yy of lifetimes.drude_tensor", bc.sigma[1, 1], LT.drude_tensor(g, T, tau, "heat")[1, 1],
        rtol=1e-10, source="Boltzmann")
r.close("sigma_s along x / responses 'zeeman' Drude_xx x tau / A", AC.bulk_channels(g, T, tau, axis=0).sigma[0, 0],
        abs(RS.linear(g, T, "spin", "zeeman")["drude_xx"]) * tau / A, rtol=5e-4,
        source="engine; its drive takes d_k N0 by finite differences on the grid (fd_order 4, N = 60): ~1e-4")
r.close("spin-energy cross susceptibility (PT: 0)", bc.chi[0, 1] / np.sqrt(bc.chi[0, 0] * bc.chi[1, 1]), 0.0, atol=1e-10,
        source="PT")
tau_s = AC.spin_lifetime(g, T, LT.gilbert_rates(g, alpha_G))
lam_m = np.sqrt(bc.sigma[0, 0] * tau_s / bc.chi[0, 0])
alpha_xy = RS.linear(g, T, "spin", "gradient")["hall"] / A       # j_y = alpha_xy d_xT (units of -hbar z)
Wm = 8 * lam_m
mstack = AC.solve_stack([AC.Layer(Wm, bc.sigma[0, 0], lam_m, alpha_xy, bc.chi[0, 0])])
ym = np.linspace(0, Wm, 2001)
s_edge = mstack.density(Wm)[0]
r.close("magnon spin Nernst: s(W/2) / (alpha_xy lambda chi / sigma) tanh(W/2 lambda)", s_edge,
        bc.chi[0, 0] * AC.open_bar_edge(alpha_xy, bc.sigma[0, 0], lam_m, Wm), rtol=1e-12, source="Zhang and Cheng 2021, Eq. 8")
half = mstack.density(ym[1000:])
r.close("accumulated spin per edge / [tau_s alpha_xy (1 - sech(W/2 lambda))]",
        float(np.sum(0.5 * (half[1:] + half[:-1]) * np.diff(ym[1000:]))) /
        (tau_s * alpha_xy * (1 - 1 / np.cosh(Wm / (2 * lam_m)))), 1.0, rtol=1e-5,
        source="continuity: int rho = tau_s (j(0) - j(W/2))")
r.true("Gilbert spin lifetime >> momentum time (diffusive regime)", tau_s > 3 * tau, f"tau_s = {tau_s:.4g}, tau = {tau}")
print(f"AFM (T = {T}, tau = {tau}, Gilbert alpha = {alpha_G}): chi_s = {bc.chi[0, 0]:.5g}, sigma_s = {bc.sigma[0, 0]:.5g}, "
      f"tau_s = {tau_s:.4g}, lambda_m = {lam_m:.4g} a, alpha_xy = {alpha_xy:.5g}, s_edge = {s_edge:.5g} per d_xT")

# magnon orbital angular momentum: zero source in the PT-symmetric antiferromagnet, finite in the ferromagnet
orb_afm = AC.orbital_channel(g, T, tau)
r.close("AFM orbital Seebeck source / scale (PT: 0)", orb_afm["gradient_source"] / max(orb_afm["sigma"], 1e-300), 0.0,
        atol=1e-8, source="PT: opposite L^z of the two branches")
fm = C.model_from_config(C.load(os.path.join(ROOT, "examples", "fm_honeycomb.toml")))
gf = QKTGrid(fm, N=N)
orb_fm = AC.orbital_channel(gf, T, tau)
lam_L = np.sqrt(orb_fm["sigma"] * 10 * tau / orb_fm["chi"])        # tau_L = 10 tau (input)
Wf = 8 * lam_L
ostack = AC.solve_stack([AC.Layer(Wf, orb_fm["sigma"], lam_L, orb_fm["gradient_source"], orb_fm["chi"])])
r.true("FM honeycomb: orbital Seebeck source finite", abs(orb_fm["gradient_source"]) > 1e-6 * orb_fm["sigma"],
       f"j_L / d_yT = {orb_fm['gradient_source']:.4g}, lambda_L = {lam_L:.3g} a")

# ============================================================ figure
plt, COLOR, INK, MUTED = style()
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.3))
a = ax[0]
for lab, lam, col in (("spin, $\\lambda_s$ = 1.5 nm", lam_s, COLOR["spin"]), ("orbital, $\\lambda_L$ = 50 nm", 50e-9, INK)):
    Wx = 100e-9
    pr = AC.solve_stack([AC.Layer(Wx, 0.5 * sig_c, lam, 1.0)])
    yx = np.linspace(0, Wx, 400)
    a.plot(1e9 * (yx - Wx / 2), pr.phi(yx) / pr.phi(Wx)[0], color=col, label=lab)
    a.plot(1e9 * (yx[::25] - Wx / 2), AC.open_bar_profile(1.0, 0.5 * sig_c, lam, Wx, yx[::25] - Wx / 2) / pr.phi(Wx)[0],
           "o", ms=3, color=MUTED)
a.set_xlabel("y (nm)"); a.set_ylabel("accumulation / edge value"); a.legend(frameon=False, fontsize=8)
a.set_title("open bar: solver (lines), closed form (dots)", fontsize=9)
a = ax[1]
a.plot(1e9 * smr_d, 1e4 * smr_num, color=COLOR["spin"], label="drift-diffusion")
a.plot(1e9 * smr_d[::3], 1e4 * smr_cf[::3], "o", ms=3, color=MUTED, label="Chen et al. (2013), Eq. 9")
a.set_xlabel("Pt thickness d (nm)"); a.set_ylabel(r"$\Delta\rho_1/\rho$ ($10^{-4}$)"); a.legend(frameon=False, fontsize=8)
a.set_title("spin Hall magnetoresistance", fontsize=9)
a = ax[2]
yy2 = np.linspace(0, Wm, 300)
a.plot((yy2 - Wm / 2) / lam_m, mstack.density(yy2) / s_edge, color=COLOR["spin"], label=r"magnon spin, $\lambda_m$ (Gilbert)")
a.plot((ym[::200] - Wm / 2) / lam_m, bc.chi[0, 0] * AC.open_bar_profile(alpha_xy, bc.sigma[0, 0], lam_m, Wm, ym[::200] - Wm / 2)
       / s_edge, "o", ms=3, color=MUTED)
yo = np.linspace(0, Wf, 300)
a.plot((yo - Wf / 2) / lam_L, ostack.density(yo) / ostack.density(Wf)[0], "--", color=INK,
       label=r"magnon $L^z$ (FM), $\lambda_L$")
a.set_xlabel(r"$y/\lambda$"); a.set_ylabel("accumulation / edge value"); a.legend(frameon=False, fontsize=8)
a.set_title("engine coefficients (Neel AFM, FM honeycomb)", fontsize=9)
fig.tight_layout()
save_figure(fig, "tutorial_48_surface_interface_accumulation", out)

# ============================================================ the other sections
for script in ("check_microscopic.py", "check_strained_cut.py") if run_subscripts() else ():
    path = os.path.join(HERE, script)
    if os.path.isfile(path):
        res = subprocess.run([sys.executable, path, out], capture_output=True, text=True)
        print(res.stdout[-15000:], res.stderr[-3000:])
        r.true(f"{script} passes", res.returncode == 0, "see its table above")
r.finish()
