"""
Runner of the [ac] table: finite-frequency responses (qinetic.engines.ac_response) at every temperature of
[calculation], written as ac.json, ac.csv and ac.png in the output folder.  No physics is computed here.

  order 1 : the complex linear coefficient tensor sigma_ab(omega) of every drive and observable (units of
            responses.linear for that drive: electric j = sigma E, zeeman j = -sigma grad B, force j = -kappa grad T),
            its Drude and interband parts, the AC Hall coefficient and, for the thermal and Zeeman drives, the
            transport Hall coefficient with the static magnetization correction (ac_response module text);
  order 2 : the second-order coefficients at 2 omega and at zero frequency (rectification), [c, a, b], in the
            convention of responses.second_order for the drive (ac_response.second_order_ac_tensor).
"""
import os

import numpy as np

from ..engines import ac_response as AC
from ..engines.kinetic import QKTGrid
from ..exporters import tables as T_
from ..inputs import config as C
from .common import XY, _log, tstr, tlist, _comp


def _omegas(w):
    if w is None:
        raise C.ConfigError("[ac] needs omega (a number, a list or {start, stop, num})")
    return C.temperatures(w)


def _defaults(model, p):
    """Drives and observables of [ac] (defaults: the electric drive and the charge current for a model with a charge
    'charge', otherwise the thermal (force) drive and the heat current, plus spin when the model has a spin charge)."""
    charges = model.species.charges
    has_charge = "charge" in charges
    drives = list(p.get("drives", ["electric"] if has_charge else ["force"]))
    bad = [d for d in drives if d not in ("electric", "zeeman", "force")]
    if bad:
        raise C.ConfigError(f"[ac] drives: 'electric', 'zeeman' or 'force' (got {bad})")
    if "observables" in p:
        obs = list(p["observables"])
    elif has_charge:
        obs = ["charge"]
    else:
        obs = ["heat"] + (["spin"] if model.get("Sz") is not None or "spin" in charges else [])
    return drives, obs


def run_ac(model, cfg, Ts, folder):
    return write_ac(compute_ac(model, cfg, Ts), model, cfg, Ts, folder)["out"]


def compute_ac(model, cfg, Ts):
    """{"out": the content of ac.json, "rows": the rows of ac.csv}; no files written."""
    p = cfg["ac"]
    omegas = _omegas(p.get("omega"))
    gamma = float(p.get("gamma", 0.02))
    tau = float(p["tau"]) if p.get("tau") is not None else 1.0 / gamma
    orders = [int(o) for o in p.get("orders", [1])]
    if any(o not in (1, 2) for o in orders):
        raise C.ConfigError(f"[ac] orders: 1 and/or 2 (got {orders})")
    vacuum = p.get("vacuum")
    magnetization = bool(p.get("magnetization", True))
    N = p.get("N", 120)
    N = tuple(int(x) for x in N) if isinstance(N, (list, tuple)) else int(N)
    drives, obs = _defaults(model, p)
    g = QKTGrid(model, N=N, shift=C.grid_shift(model))
    _log(f"[ac] {len(omegas)} frequencies in [{min(omegas):.4g}, {max(omegas):.4g}], tau = {tau:.4g}, gamma = {gamma:.4g}; "
         f"drives {drives}, observables {obs}, orders {orders}; T = {tlist(Ts)}")
    out = dict(omega=omegas, tau=tau, gamma=gamma, N=N, linear=[], second=[],
               conventions="per cell (hbar = k_B = 1); field F(t) = F e^{-i omega t} + c.c.; linear: j_a = "
                           "sigma_ab(omega) F_b in the units of responses.linear for the drive (electric: j = sigma E; "
                           "zeeman: j = -sigma grad B; force: j = -kappa grad T); hall = (sigma_xy - sigma_yx)/2; "
                           "hall_transport = hall + static magnetization correction; second order: "
                           "coefficients at 2 omega and 0 in the convention of responses.second_order")
    rows = []
    for T in Ts:
        for drive in drives:
            for o in obs:
                if 1 in orders:
                    mag = magnetization and (drive == "force" or o == "heat")
                    try:
                        r = AC.linear_ac(g, omegas, T, tau, observable=o, drive=drive, gamma=gamma, vacuum=vacuum)
                    except (ValueError, NotImplementedError) as e:
                        _log(f"  T = {tstr(T)} {drive}/{o}, order 1: skipped ({e})")
                        continue
                    if mag:
                        try:
                            r["magnetization_correction"] = AC.magnetization_correction(g, T, o, drive)
                            r["hall_transport"] = r["hall"] + r["magnetization_correction"]
                        except (ValueError, NotImplementedError) as e:
                            _log(f"  T = {tstr(T)} {drive}/{o}: no magnetization correction ({e})")
                            mag = False
                    spec = dict(T=T, drive=drive, observable=o, sigma=r["sigma"], drude=r["drude"],
                                interband=r["interband"], hall=r["hall"], drude_weight=r["drude_weight"],
                                weights={k: v for k, v in r["weights"].items()})
                    if mag:
                        spec.update(hall_transport=r["hall_transport"],
                                    magnetization_correction=r["magnetization_correction"])
                    out["linear"].append(spec)
                    for i, w in enumerate(omegas):
                        row = dict(T=T, drive=drive, observable=o, order=1, omega=w)
                        for a in (0, 1):
                            for b in (0, 1):
                                row[f"re_{XY[a]}{XY[b]}"] = float(np.real(r["sigma"][i, a, b]))
                                row[f"im_{XY[a]}{XY[b]}"] = float(np.imag(r["sigma"][i, a, b]))
                        row["re_hall"], row["im_hall"] = float(np.real(r["hall"][i])), float(np.imag(r["hall"][i]))
                        if mag:
                            row["re_hall_transport"] = float(np.real(r["hall_transport"][i]))
                        rows.append(row)
                    _log(f"  T = {tstr(T)} {drive}/{o}, order 1: sigma_xx(omega_0) = {r['sigma'][0, 0, 0]:.6g}, "
                         f"hall = {r['hall'][0]:.6g}" + (f", hall_transport = {r['hall_transport'][0]:.6g}" if mag else ""))
                if 2 in orders:
                    t2w, t0 = [], []
                    try:
                        for w in omegas:
                            tt = AC.second_order_ac_tensor(g, w, T, tau, o, drive=drive, gamma=gamma)
                            t2w.append(tt["2w"]); t0.append(np.real(tt["0"]))
                    except (ValueError, NotImplementedError) as e:
                        _log(f"  T = {tstr(T)} {drive}/{o}, order 2: skipped ({e})")
                        continue
                    out["second"].append(dict(T=T, drive=drive, observable=o, chi_2w=np.array(t2w),
                                              chi_0=np.array(t0)))
                    for i, w in enumerate(omegas):
                        row = dict(T=T, drive=drive, observable=o, order=2, omega=w)
                        for c in (0, 1):
                            for a in (0, 1):
                                for b in range(a, 2):
                                    row[f"re_2w_{_comp(c, a, b)}"] = float(np.real(t2w[i][c, a, b]))
                                    row[f"im_2w_{_comp(c, a, b)}"] = float(np.imag(t2w[i][c, a, b]))
                                    row[f"0_{_comp(c, a, b)}"] = float(t0[i][c, a, b])
                        rows.append(row)
                    _log(f"  T = {tstr(T)} {drive}/{o}, order 2: done")
    return dict(out=out, rows=rows)


def merge_ac(parts):
    """The records of several temperature parts joined in order (lists of ac.json and the rows of ac.csv)."""
    out = dict(parts[0]["out"], linear=[], second=[])
    rows = []
    for p in parts:
        out["linear"] += p["out"]["linear"]
        out["second"] += p["out"]["second"]
        rows += p["rows"]
    return dict(out=out, rows=rows)


def write_ac(res, model, cfg, Ts, folder):
    out, rows = res["out"], res["rows"]
    omegas = out["omega"]
    T_.write_csv(rows, os.path.join(folder, "ac.csv"))
    T_.write_json(out, os.path.join(folder, "ac.json"))
    if cfg.get("output", {}).get("plots", True) and len(omegas) > 1 and out["linear"]:
        _log(f"  figure -> {_plot(out, folder)}")
    return res


def _plot(out, folder):
    """Re and Im of sigma_xx(omega) and of the Hall coefficient for every linear result (first temperature)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = np.asarray(out["omega"])
    T0 = out["linear"][0]["T"]
    specs = [s for s in out["linear"] if s["T"] == T0]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for s in specs:
        lab = f"{s['drive']}/{s['observable']}"
        l, = ax[0].plot(w, np.real(s["sigma"][:, 0, 0]), lw=1.5, label=f"Re, {lab}")
        ax[0].plot(w, np.imag(s["sigma"][:, 0, 0]), lw=1.0, ls="--", color=l.get_color(), label=f"Im, {lab}")
        l, = ax[1].plot(w, np.real(s["hall"]), lw=1.5, label=f"Re, {lab}")
        ax[1].plot(w, np.imag(s["hall"]), lw=1.0, ls="--", color=l.get_color())
        if "hall_transport" in s:
            ax[1].plot(w, np.real(s["hall_transport"]), lw=1.0, ls=":", color=l.get_color(), label=f"transport, {lab}")
    ax[0].set_xlabel("ω"); ax[0].set_title("longitudinal xx")
    ax[1].set_xlabel("ω"); ax[1].set_title("Hall (xy - yx)/2")
    for a in ax:
        a.axhline(0, color="0.7", lw=0.6)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle(f"[ac] finite-frequency response, T = {tstr(T0)}", fontsize=9)
    fig.tight_layout()
    path = os.path.join(folder, "ac.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
