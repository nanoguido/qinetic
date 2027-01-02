"""
Runners: one function per calculation table of the input file ([bulk], [units], [torus], [ribbon], [flake],
[heater], [light]).  Each reads its table, calls the models / engines / geometries / analysis layers, and hands the
results to the exporters (tables, figures).  No physics is computed here.
"""
import os
import time

import numpy as np

from ..inputs import config as C
from ..engines import responses as R
from ..geometries import realspace as RS
from ..engines.kinetic import QKTGrid
from ..exporters import figures as P
from ..exporters import tables as T_
from .. import analysis as AN
from .common import XY, POL, _log, _TK, tstr, tlist, parse_comp, _comp, _jsonable   # noqa: F401


def run_bulk(model, cfg, Ts, folder):
    return write_bulk(compute_bulk(model, cfg, Ts), model, cfg, Ts, folder)


def _bulk_options(model, cfg):
    b = cfg["bulk"]
    return dict(obs=b.get("observables", ["heat"] + list(model.species.charges)), orbital=bool(b.get("orbital", False)),
                exact_taus=[float(t) for t in b.get("exact_tau", [])], decompose=bool(b.get("decompose", False)),
                comp=parse_comp(b.get("component", "x;yy")))


def compute_bulk(model, cfg, Ts):
    """The rows of bulk.json (one per temperature); no files written."""
    b = cfg["bulk"]
    N = b.get("N", 150)
    N = tuple(int(x) for x in N) if isinstance(N, (list, tuple)) else int(N)          # [N1, N2]
    obs = b.get("observables", ["heat"] + list(model.species.charges))   # heat and every charge (none: phonons)
    drives = b.get("drives", ["gradient"])
    orders = b.get("orders", [1, 2])
    transport = bool(b.get("transport", True))
    taus = [float(t) for t in b.get("tau", [])]
    relax = b.get("force_relaxation", "same")
    ordering = b.get("ordering", "luttinger")
    decompose = bool(b.get("decompose", False))
    exact_taus = [float(t) for t in b.get("exact_tau", [])]
    comp = parse_comp(b.get("component", "x;yy"))
    orbital = bool(b.get("orbital", False))
    heater_h = bool(b.get("heater_harmonics", False))
    tau1_mag = b.get("tau1_magnetization", None)          # default: follows transport
    _log(f"[bulk] k grid {N if isinstance(N, tuple) else (N, N)}, T = {tlist(Ts)}" + (f", force relaxation '{relax}'" if "force" in drives else ""))
    sh = C.grid_shift(model)
    g = QKTGrid(model, N=N, shift=sh)
    if sh:
        _log("  zero modes at k = 0 (Goldstone or acoustic): k grid shifted by half a step; check convergence in N")
    Emax = float(np.max(np.abs(g.L)))
    if 2 in orders and g.min_gap < 1e-2 * Emax:
        _log(f"  warning: near-degenerate bands (smallest interband gap {g.min_gap:.2g}, band top {Emax:.3g}): the "
             "series coefficients kappa^(1), kappa^(0) (and band-resolved Drude terms) may not converge in N; "
             "the finite-tau response (exact_tau = [...]) is regularized by 1/tau and converges")
    res = []
    for T in Ts:
        row = dict(T=T)
        for o in obs:
            for d in drives:
                tag = f"{o}_{d}"
                if 1 in orders:
                    row[f"linear_{tag}"] = R.linear(g, T, o, d)
                if d == "electric" and "charge" not in model.species.charges:
                    raise C.ConfigError("drive 'electric' needs a charge named 'charge' in [charges]")
                if 2 in orders and d == "zeeman":
                    _log("  drive 'zeeman' (field gradient): linear order only")
                elif 2 in orders:
                    t0 = time.time()
                    so = R.second_order(g, T, o, d, transport=transport, relaxation=relax, ordering=ordering,
                                        tau1_magnetization=tau1_mag)
                    row[f"second_{tag}"] = {f"n={n}": {_comp(c, a, bb): so[n][c, a, bb]
                                                      for c in (0, 1) for a in (0, 1) for bb in (a, 1) if bb >= a}
                                            for n in (2, 1, 0)}
                    if taus:
                        row[f"second_{tag}_total"] = {f"tau={t}": {_comp(c, a, bb): sum(t ** n * so[n][c, a, bb]
                                                                                      for n in (2, 1, 0))
                                                                   for c in (0, 1) for a in (0, 1) for bb in (a, 1)}
                                                      for t in taus}
                    if d == "gradient" and exact_taus:
                        row[f"second_{tag}_exact"] = {f"tau={t}": {_comp(c, a, bb): v[c, a, bb]
                                                                   for c in (0, 1) for a in (0, 1) for bb in (a, 1)}
                                                      for t in exact_taus
                                                      for v in [AN.second_order_exact(g, T, t, o, transport)]}
                    if d == "gradient" and decompose:
                        sec_ = AN.kappa0_sectors(g, T, comp, o)
                        if o == "heat":
                            geo = AN.kappa0_geometry(g, T, comp)
                            sec_.update({f"geometry_{k}": geo[k] for k in ("metric", "dipole", "dispersion", "rest")})
                        row[f"kappa0_sectors_{o}"] = sec_
                    if d == "gradient" and heater_h:
                        hh = {f"n={n}": AN.heat_harmonics(so[n]) for n in (2, 1, 0)}
                        row[f"heater_harmonics_{o}"] = hh
                        _log(f"  T = {tstr(T)}  {tag:15s} heater harmonics (Drude): "
                             + ", ".join(f"{k} {v:+.4g}" for k, v in hh["n=2"].items()))
                    _log(f"  T = {tstr(T)}  {tag:15s} second order done ({time.time() - t0:.1f} s)")
        if orbital:
            o_ = AN.orbital_response(g, T)
            row["orbital"] = dict(drude2={_comp(c, a, bb): o_["drude2"][c, a, bb]
                                          for c in (0, 1) for a in (0, 1) for bb in (a, 1)},
                                  polarization=o_["polarization"])
            _log(f"  T = {tstr(T)}  orbital L^z: Drude {_comp(*comp)} {o_['drude2'][comp]:+.4g}, branch polarization"
                 f" (per tau d_xT) {o_['polarization']['eta+'][0]:+.4g} / {o_['polarization']['eta-'][0]:+.4g}")
        res.append(row)
    return res


def write_bulk(res, model, cfg, Ts, folder):
    """bulk.json, bulk_*.csv, physical*.csv and the figures from the rows of compute_bulk."""
    b = cfg["bulk"]
    opt = _bulk_options(model, cfg)
    obs, orbital, exact_taus, decompose, comp = (opt[k] for k in ("obs", "orbital", "exact_taus", "decompose", "comp"))
    T_.write_json(res, os.path.join(folder, "bulk.json"), indent=1)
    T_.bulk_tables(res, folder, T_K=_TK["factor"])
    if orbital:
        rows = [dict(T=r["T"], **{f"drude2_{k}": v for k, v in r["orbital"]["drude2"].items()},
                     **{f"pol_{br}_{'xy'[a]}": r["orbital"]["polarization"][br][a]
                        for br in ("eta+", "eta-") for a in (0, 1)}) for r in res]
        T_.write_csv(rows, os.path.join(folder, "bulk_orbital.csv"))
        _log("  orbital angular momentum -> bulk_orbital.csv")
    if exact_taus:
        for o in obs:
            key = f"second_{o}_gradient_exact"
            rows = [dict(T=r["T"], **{f"{t}_{c}": v for t, comps in r[key].items() for c, v in comps.items()})
                    for r in res if key in r]
            if rows:
                T_.write_csv(rows, os.path.join(folder, f"bulk_{o}_exact_tau.csv"))
                _log(f"  finite-tau second order ({o}) -> bulk_{o}_exact_tau.csv")
    if decompose:
        for o in obs:
            rows = [dict(T=r["T"], **r[f"kappa0_sectors_{o}"]) for r in res if f"kappa0_sectors_{o}" in r]
            if rows:
                T_.write_csv(rows, os.path.join(folder, f"bulk_kappa0_sectors_{o}.csv"))
                _log(f"  kappa0 by sectors ({b.get('component', 'x;yy')}) -> bulk_kappa0_sectors_{o}.csv")
    u = cfg.get("units", {})
    if "energy_meV" in u and "length_A" in u:               # currents in W/m and J/m need both units
        run_units(res, cfg, folder, comp, model["lattice"].cell_area, obs)
    elif u:
        _log("  [units]: physical.csv (W/m, J/m) needs both energy_meV and length_A; skipped")
    if cfg.get("output", {}).get("plots", True) and len(Ts) > 1:
        for p in P.bulk_plots(res, folder):
            _log(f"  figure -> {p}")
    _log(f"[bulk] results -> {os.path.join(folder, 'bulk.json')} and bulk_*.csv")
    return res


def run_units(res, cfg, folder, comp, area, observables=("heat",)):
    """Physical currents of the statistical drive for the [units] table: heat in W/m, spin in J/m."""
    u = cfg["units"]
    E0, a = float(u["energy_meV"]), float(u["length_A"])
    taus = u.get("tau_ps", [10.0]); taus = taus if isinstance(taus, list) else [taus]
    gT = float(u.get("gradT_K_per_um", 1.0)); Kph = u.get("phonon_sheet_conductance")
    key = _comp(*comp)
    for o in observables:
        rows = []
        for r in res:
            sec, lin = r.get(f"second_{o}_gradient"), r.get(f"linear_{o}_gradient")
            if not sec or not lin:
                continue
            for t in taus:
                p = AN.physical_currents(sec["n=2"][key], sec["n=1"][key], sec["n=0"][key], lin["drude_xx"], r["T"],
                                         area, E0, a, float(t), gT, None if Kph is None else float(Kph), observable=o)
                rows.append(dict(T=r["T"], T_K=r["T"] * E0 * AN.MEV / AN.KB, tau_ps=t, **p))
        if not rows:
            _log(f"  [units] {o}: needs [bulk] with drives 'gradient' and orders [1, 2]")
            continue
        name = "physical.csv" if o == "heat" else f"physical_{o}.csv"
        T_.write_csv(rows, os.path.join(folder, name))
        _log(f"  physical {o} currents ({'W/m' if o == 'heat' else 'J/m (hbar per s and m)'}, |grad T| = {gT:g} K/um,"
             f" component {key}) -> {name}")


def run_torus(model, cfg, Ts, folder):
    """Closed ribbon (no edges) with T = T0 + (g/q) sin(q y): net current (zero) and local coefficient."""
    return write_torus(compute_torus(model, cfg, Ts), model, cfg, Ts, folder)


def compute_torus(model, cfg, Ts):
    r = cfg["torus"]
    Ny, Nkx = int(r.get("Ny", 120)), int(r.get("Nkx", 80))
    taus = [float(t) for t in r.get("tau", [0.0, 1.0])]
    obs = r.get("observables", ["heat"])
    A = model["lattice"].cell_area
    _log(f"[torus] Ny = {Ny}, Nkx = {Nkx}, tau = {taus}, T = {tlist(Ts)}")
    _log("  note: the local coefficient converges to the bulk as (q l)^2, q = 2 pi / width, l = mean free path;"
         " compare two widths (Ny, 2 Ny) and extrapolate")
    out = []
    for T in Ts:
        for tau in taus:
            for o in obs:
                t0 = time.time()
                y, rows, q = RS.torus_profile(model, Ny, T, tau, Nkx=Nkx, kind=o)
                c = AN.torus_coefficients(y, rows[2], q, A, o)
                out.append(dict(T=T, tau=tau, observable=o, y=y, second_order_current=rows[2], **c))
                _log(f"  T = {tstr(T)} tau = {tau:g} {o}: net current through a section {c['mean']:+.1e},"
                     f" local coefficient {c['local']:+.6g} ({time.time() - t0:.1f} s)")
    return out


def write_torus(out, model, cfg, Ts, folder):
    T_.write_json(out, os.path.join(folder, "torus.json"), indent=1)
    return out


def run_ribbon(model, cfg, Ts, folder):
    return write_ribbon(compute_ribbon(model, cfg, Ts), model, cfg, Ts, folder)


def compute_ribbon(model, cfg, Ts):
    r = cfg["ribbon"]
    Ny, Nkx = int(r.get("Ny", 80)), int(r.get("Nkx", 160))
    taus = r.get("tau", [5.0]); taus = [float(t) for t in (taus if isinstance(taus, list) else [taus])]
    obs = r.get("observables", ["heat"]); drives = r.get("drives", ["gradient"])
    relax = r.get("force_relaxation", "same")
    direction = r.get("direction", "along")
    if direction not in ("along", "across"):
        raise C.ConfigError("[ribbon] direction must be 'along' (current along x) or 'across' (along y)")
    rib = RS.Ribbon(model, Ny)
    prof = r.get("profile", "linear")
    s = None
    if prof == "plateau":
        fade = float(r.get("fade", 0.25))
        s = lambda yy, W=rib.W, f=fade: AN.plateau_profile(yy, W, f)        # evaluated at pair midpoints (Weyl)
    elif prof != "linear":
        raise C.ConfigError("[ribbon] profile must be 'linear' or 'plateau'")
    A = model["lattice"].cell_area
    out = []
    _log(f"[ribbon] Ny = {Ny}, Nkx = {Nkx}, tau = {taus}, T = {tlist(Ts)}")
    _log("  note: the centre reaches the bulk value only when the ribbon is much wider than the mean free path "
         "(edge channels are ~ v tau wide); increase Ny until the 'centre' value stops changing")
    for T in Ts:
        for tau in taus:
            for o in obs:
                for d in drives:
                    t0 = time.time()
                    sg = 1.0 if o == "heat" else -1.0
                    if d == "gradient" and direction == "across":
                        y, rows = RS.ribbon_cross_profile(rib, T, tau, Nkx=Nkx, s=s, kind=o)
                        k2 = -A * sg * rows[2]                       # j_y per (d_yT)^2: compare kappa_{y;yy}
                    elif d == "gradient":
                        y, rows, I = RS.ribbon_profile(rib, T, tau, Nkx=Nkx, kind=o, s=s)
                        k2 = -A * sg * rows[2]                       # per (d_yT)^2
                    else:
                        y, rows = RS.ribbon_force_profile(rib, T, tau, Nkx=Nkx, relaxation=relax, kind=o)
                        k2 = -A * sg * rows[2] / T ** 2               # E_T = -grad T / T
                    mid = np.abs(y) < max(2 * model["lattice"].a2[1], 0.1 * rib.W)   # centre of the ribbon
                    # value at y = 0 from a linear fit: with a linear Hall response the second-order profile has the
                    # slope d(first-order coefficient)/dT of the local temperature, which a plain average picks up
                    slope, centre = np.polyfit(y[mid], k2[mid], 1) if mid.sum() > 2 else (0.0, float(k2[mid].mean()))
                    rec = dict(T=T, tau=tau, observable=o, drive=d, profile=prof, y=y, coefficient_profile=k2,
                               centre=float(centre), centre_slope=float(slope), equilibrium_current=rows[0],
                               first_order=rows[1])
                    rec["direction"] = direction if d == "gradient" else "along"
                    if d == "gradient" and direction == "along":
                        Mprof, Mc = AN.ribbon_magnetization(y, rows[0], A, model["lattice"].a2[1], o)
                        rec.update(magnetization_profile=Mprof, magnetization_centre=Mc)
                    out.append(rec)
                    extra = (f", equilibrium M at the centre {rec['magnetization_centre']:+.6g}"
                             if "magnetization_centre" in rec else "")
                    _log(f"  T = {tstr(T)} tau = {tau:g} {o}/{d}: centre second-order coefficient {rec['centre']:+.6g}"
                         f"{extra} ({time.time() - t0:.1f} s)")
                    if d == "gradient" and abs(rows[1][mid].mean()) > 1e-6 * max(np.abs(rows[1]).max(), 1e-300):
                        _log("    note: linear transverse response present: the local profile also carries magnetization "
                             "currents (the slope, and a uniform curl of the gradient-induced magnetization), so the "
                             "centre value is not the bulk transport coefficient")
    return out


def write_ribbon(out, model, cfg, Ts, folder):
    T_.write_json(out, os.path.join(folder, "ribbon.json"), indent=1)
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.ribbon_plot(out, folder)}")
    return out


def run_flake(model, cfg, Ts, folder):
    return write_flake(compute_flake(model, cfg, Ts), model, cfg, Ts, folder)


def compute_flake(model, cfg, Ts):
    fcfg = cfg["flake"]
    Nx, Ny = int(fcfg.get("Nx", 20)), int(fcfg.get("Ny", 20))
    tau = float(fcfg.get("tau", 5.0)); axis = {"x": 0, "y": 1}[fcfg.get("gradient_axis", "y")]
    alpha = float(fcfg.get("alpha", 0.0))
    fl = _make_flake(model, fcfg, Nx, Ny)
    _log(f"[flake] {Nx} x {Ny} cells ({len(fl.r_sites)} sites), tau = {tau}" + (f", Gilbert alpha = {alpha}" if alpha else "")
         + f", gradient along {'xy'[axis]}")
    out = []
    for T in Ts:
        t0 = time.time()
        st = RS.flake_steady(fl, T, tau, axis=axis, cut_axis=1 - axis, alpha=alpha)
        rec = dict(T=T, tau=tau, r=fl.r_sites, spin_accumulation=st["ds"], energy_accumulation=st["de"],
                   continuity_error=st["cont_err"], continuity_error_energy=st["cont_err_energy"],
                   cut_spin_current=st["cut_spin"], cut_heat_current=st["cut_heat"])
        out.append(rec)
        _log(f"  T = {tstr(T)}: continuity error {np.nanmax(st['cont_err'] + st['cont_err_energy']):.1e}; net current through"
             f" the central cut, orders 1 and 2: spin {rec['cut_spin_current'][1]:+.4g}, {rec['cut_spin_current'][2]:+.4g};"
             f" heat {rec['cut_heat_current'][1]:+.4g}, {rec['cut_heat_current'][2]:+.4g} ({time.time() - t0:.1f} s)")
    return out


def write_flake(out, model, cfg, Ts, folder):
    T_.write_json(out, os.path.join(folder, "flake.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.flake_plot(out, folder)}")
    return out


def _make_flake(model, fcfg, Nx, Ny, dirs0=None):
    """Flake (bulk order) or RelaxedFlake (relax_order = true: classical order relaxed site by site, free edges);
    radius = R cuts a disk from the Nx x Ny patch."""
    keep = None
    if "radius" in fcfg:
        Rd = float(fcfg["radius"])
        keep = lambda rc: np.hypot(rc[:, 0], rc[:, 1]) < Rd
    if bool(fcfg.get("relax_order", False)) or keep is not None:
        if not model.get("bdg", False):
            raise C.ConfigError("[flake]/[heater] relax_order or radius: needs a BdG model (set [model] bdg = true)")
        return RS.RelaxedFlake(model, Nx, Ny, keep=keep, dirs0=dirs0, relax=bool(fcfg.get("relax_order", False)))
    return RS.Flake(model, Nx, Ny)


def _reversed_config(cfg):
    """The time-reversed partner: every spin and the field reversed (the other domain, -L or -M)."""
    import copy
    c = copy.deepcopy(cfg); L = c["lattice"]
    if "spins" in L:
        L["spins"] = [-x for x in L["spins"]]
    elif "directions" in L:
        L["directions"] = [[-x for x in d] for d in L["directions"]]
    elif "angles" in L:
        L["angles"] = [[180.0 - t, p + 180.0] for t, p in L["angles"]]
    fd = c.get("field", {})
    for k in ("Bz", "B"):
        if k in fd:
            fd[k] = (-np.asarray(fd[k], float)).tolist()
    return c


def run_heater(model, cfg, Ts, folder):
    """Self-consistent heater on a lattice disk: g_ph L v - q[v] = p for both domains; the part odd in the order
    is the three-fold pattern (heater.heat_balance)."""
    return write_heater(compute_heater(model, cfg, Ts), model, cfg, Ts, folder)


def compute_heater(model, cfg, Ts):
    from ..geometries import heater as HT
    h = cfg["heater"]
    Rd = float(h.get("radius", 20.0)); sig = float(h.get("sigma", Rd / 6))
    tau = float(h.get("tau", 1.0)); alpha = float(h.get("alpha", 0.0))
    leq = h.get("local_eq", "weyl"); ratio = float(h.get("phonon_ratio", 1.0))
    mm = None if "tau_mm" not in h else dict(tau=float(h["tau_mm"]))
    lat = model["lattice"]
    Nx = int(h.get("Nx", np.ceil(2.4 * Rd / lat.a1[0]) + 4)); Ny = int(h.get("Ny", np.ceil(2.4 * Rd / lat.a2[1]) + 4))
    fc = dict(radius=Rd, relax_order=bool(h.get("relax_order", False)))
    fp = _make_flake(model, fc, Nx, Ny)
    mrev = C.model_from_config(_reversed_config(cfg))
    fm = _make_flake(mrev, fc, Nx, Ny)
    r = fp.r_sites - [fp.x0, fp.y0]
    p = np.exp(-(r[:, 0] ** 2 + r[:, 1] ** 2) / (2 * sig ** 2)); p /= p.sum()
    _log(f"[heater] disk of radius {Rd} ({len(r)} sites), sigma = {sig}, tau = {tau}"
         + (f", Gilbert alpha = {alpha}" if alpha else "") + f", local equilibrium {leq}"
         + (f", magnon-magnon tau = {mm['tau']}" if mm else "") + f", g_ph / g_mag = {ratio}")
    lap = HT.laplacian(fp)
    out = []
    for T in Ts:
        t0 = time.time()
        sol = [HT.heat_balance(HT.FlakeResponse(fp, T, tau, alpha=alpha, local_eq=leq, mm=mm), p, ratio=ratio, lap=lap)]
        sol.append(HT.heat_balance(HT.FlakeResponse(fm, T, tau, alpha=alpha, local_eq=leq, mm=mm), p,
                                   g_ph=sol[0]["g_ph"], lap=lap))      # the same phonon network for both domains
        vp, vm = sol[0]["v"], sol[1]["v"]
        odd = 0.5 * (vp - vm); ph = np.arctan2(r[:, 1], r[:, 0]); rr = np.hypot(r[:, 0], r[:, 1])
        rings = []
        for a, b in zip(np.arange(0, Rd, 3.0), np.arange(3.0, Rd + 3.0, 3.0)):
            k = (rr >= a) & (rr < b)
            if k.sum() > 6:
                rings.append(dict(r=0.5 * (a + b), cos3=2 * float(np.mean(odd[k] * np.cos(3 * ph[k]))),
                                  sin3=2 * float(np.mean(odd[k] * np.sin(3 * ph[k]))),
                                  cos1=2 * float(np.mean(odd[k] * np.cos(ph[k]))),
                                  sin1=2 * float(np.mean(odd[k] * np.sin(ph[k])))))
        rec = dict(T=T, tau=tau, r=r, p=p, v_plus=vp, v_minus=vm, odd=odd, even=0.5 * (vp + vm), rings=rings,
                   g_mag=sol[0]["g_mag"], g_ph=sol[0]["g_ph"], residual=[o["residual"] for o in sol])
        out.append(rec)
        _log(f"  T = {tstr(T)}: max odd / max even = {np.abs(odd).max() / np.abs(rec['even']).max():.3e}, "
             f"residual {max(rec['residual']):.1e} ({time.time() - t0:.1f} s)")
    return out


def write_heater(out, model, cfg, Ts, folder):
    T_.write_json(out, os.path.join(folder, "heater.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.heater_plot(out, folder)}")
    return out


def run_light(model, cfg, Ts, folder):
    return write_light(compute_light(model, cfg, Ts), model, cfg, Ts, folder)


def compute_light(model, cfg, Ts):
    l = cfg["light"]
    w = l["omega"]
    omegas = list(np.linspace(w["start"], w["stop"], int(w["num"]))) if isinstance(w, dict) else \
        ([float(w)] if isinstance(w, (int, float)) else [float(x) for x in w])
    pols = l.get("polarization", ["x"]); gamma = float(l.get("gamma", 0.05))
    gamma2 = None if l.get("gamma2") is None else float(l["gamma2"])
    coupling = l.get("coupling", "ac")
    if coupling == "zeeman_z":                      # AC field along z, Zeeman energy with g factors per site
        from ..models.light import set_zeeman_light
        set_zeeman_light(model, l["g"])
    elif coupling == "striction":                   # AC electric field through exchange-striction bonds
        C.set_striction_light(model, cfg, l["striction"])
    elif coupling != "ac":
        raise C.ConfigError(f"[light] coupling must be 'ac', 'zeeman_z' or 'striction' (got {coupling!r})")
    obs = l.get("observables", ["spin"]); N = l.get("N", 120)
    N = tuple(int(x) for x in N) if isinstance(N, (list, tuple)) else int(N)          # [N1, N2]: e.g. [N, 1] for a chain
    if coupling == "ac" and "light" in model and "linear" in model["light"] and np.abs(model["light"]["linear"]).max() > 1e-8:
        _log("  warning: the light field also couples linearly to single magnons (one-magnon / electromagnon "
             f"process, strength {np.abs(model['light']['linear']).max():.3g}); the bilinear theory used here "
             "includes only two-magnon processes")
    g = QKTGrid(model, N=N, shift=C.grid_shift(model))
    _log(f"[light] coupling '{coupling}', {len(omegas)} frequencies, polarizations {pols}, gamma = {gamma}"
         + (f", gamma2 = {gamma2}" if gamma2 is not None else "") + f", T = {tlist(Ts)}")
    out = []
    for T in Ts:
        for pname in pols:
            pol = POL[pname] if isinstance(pname, str) else tuple(pname)
            for o in obs:
                spec = dict(T=T, polarization=pname, observable=o, omega=omegas, current=[], shift=[], injection=[],
                            absorption=[])
                for om in omegas:
                    r = R.light(g, om, pol, T, gamma=gamma, observable=o, gamma2=gamma2)
                    for kk in ("current", "shift", "injection"):
                        spec[kk].append(r[kk])
                    spec["absorption"].append(r["absorption"])
                out.append(spec)
                _log(f"  T = {tstr(T)} pol {pname} {o}: done")
    return out


def write_light(out, model, cfg, Ts, folder):
    T_.write_json(out, os.path.join(folder, "light.json"), indent=1)
    if cfg.get("output", {}).get("plots", True) and out and len(out[0]["omega"]) > 1:
        _log(f"  figure -> {P.light_plot(out, folder)}")
    return out


def _set_path(cfg, path, value):
    """Set cfg[a][b]...[z] = value for a dotted path with integer list indices, e.g. 'hopping.0.bonds.1.4'."""
    keys = [int(k) if k.lstrip("-").isdigit() else k for k in path.split(".")]
    node = cfg
    try:
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]]                                       # the key must exist: no silent new parameters
    except (KeyError, IndexError, TypeError):
        raise C.ConfigError(f"[pump] vary: path {path!r} does not exist in the input")
    node[keys[-1]] = value


def run_pump(model, cfg, Ts, folder):
    """Thouless pump: every parameter in [pump] vary follows x(phi) = offset + cos cos(phi) + sin sin(phi) over one
    cycle; the polarization of the band group is followed along the cycle and the pumped charge is its change."""
    import copy
    p = cfg["pump"]
    M, d = int(p.get("steps", 48)), int(p.get("direction", 0))
    N = p.get("N", [60, 1])
    vary = p.get("vary") or []
    if not vary:
        raise C.ConfigError("[pump] needs vary = [{path = ..., offset = ..., cos = ..., sin = ...}, ...]")
    if model.species.statistics != "fermi" and "bands" not in p:
        raise C.ConfigError("[pump] bosons: give the band group, bands = [...] (fermions: the filled bands)")
    phis = 2 * np.pi * np.arange(M) / M
    grids = []
    for ph in phis:
        c = copy.deepcopy(cfg)
        for v in vary:
            _set_path(c, v["path"], float(v.get("offset", 0.0)) + float(v.get("cos", 0.0)) * np.cos(ph)
                      + float(v.get("sin", 0.0)) * np.sin(ph))
        grids.append(QKTGrid(C.model_from_config(c), N=N, shift=float(p.get("shift", 0.0))))
    bands = p.get("bands")
    try:
        res = AN.thouless_pump(grids, bands, direction=d)
    except ValueError as e:
        raise C.ConfigError(f"[pump] the band group must stay gapped along the cycle: {e}")
    gap = [float(np.min(np.abs(g.L))) if g.stats.name == "fermi" else float("nan") for g in grids]
    _log(f"[pump] {M} steps, direction a{d + 1}: pumped charge per cycle Q = {res['Q']:+.6f}"
         + (f"  (smallest gap to mu along the cycle {min(gap):.3g})" if np.isfinite(gap[0]) else ""))
    ph = np.r_[phis, 2 * np.pi]
    np.savetxt(os.path.join(folder, "pump.csv"), np.column_stack([ph, res["P"], np.r_[gap, gap[0]]]),
               delimiter=",", header="phase phi, polarization P (units of the charge times a, followed continuously), "
                                     "smallest |E - mu| on the grid\nphi,P,gap")
    T_.write_json(dict(Q=res["Q"], steps=M, direction=d, min_gap=min(gap)), os.path.join(folder, "pump.json"), indent=1)
    _log(f"  -> {folder}/pump.csv, pump.json")
    return res


def run_finite(model, cfg, Ts, folder):
    """Spectrum of a finite flake or ribbon (Hermitian models): corner, edge and bulk weight and <charge> of every
    state; corner states are those with more than corner_threshold of their weight near one corner."""
    from ..geometries import finite as FN
    f = cfg["finite"]
    geo = f.get("geometry", "flake")
    charge = f.get("charge")
    try:
        if geo == "flake":
            Nx, Ny = int(f.get("Nx", 10)), int(f.get("Ny", 10))
            r = FN.flake_spectrum(model, Nx, Ny, charge=charge, corner_radius=f.get("corner_radius"),
                                  edge_width=f.get("edge_width"))
            thr = float(f.get("corner_threshold", 0.5))
            which = np.argmax(r["corner"], 1); cw = r["corner"][np.arange(len(r["E"])), which]
            corner = np.nonzero(cw > thr)[0]
            names = ("bottom left", "bottom right", "top left", "top right")
            states = [dict(index=int(i), E=float(r["E"][i]), corner=names[which[i]], weight=float(cw[i]),
                           **({"q": float(r["q"][i])} if "q" in r else {})) for i in corner]
            _log(f"[finite] flake {Nx} x {Ny} cells ({len(r['E'])} states): {len(states)} corner states "
                 f"(> {thr:g} of the weight within the corner radius)")
            for st in states:
                _log(f"  E = {st['E']:+.6g}  {st['corner']:<12}  weight {st['weight']:.3f}"
                     + (f"  <{charge}> = {st['q']:+.4f}" if "q" in st else ""))
            if model.extra.get("superconductor"):
                mj = FN.majorana_modes(model, Nx, Ny)
                _log(f"  lowest Bogoliubov pair +-{mj['E0']:.3e}: as two Majoranas, weight in the left half "
                     f"{mj['left'][0]:.4f} and {mj['left'][1]:.4f}, separation {mj['separation']:.3f} of the length")
            out = dict(geometry="flake", Nx=Nx, Ny=Ny, E=r["E"], corner=r["corner"], edge=r["edge"],
                       corner_states=states, r=r["r"], corner_positions=r["corners"],
                       corner_state_densities=[np.abs(r["U"][:, s["index"]]) ** 2 for s in states])
            if "q" in r:
                out["q"] = r["q"]
            if model.extra.get("superconductor"):
                out["majorana"] = mj
        elif geo == "ribbon":
            Ny, Nkx = int(f.get("Ny", 20)), int(f.get("Nkx", 200))
            r = FN.ribbon_spectrum(model, Ny, Nkx=Nkx, charge=charge, edge_width=f.get("edge_width"))
            _log(f"[finite] ribbon, {Ny} cells across, {Nkx} k points: {r['E'].shape[1]} bands")
            out = dict(geometry="ribbon", Ny=Ny, **r)
        else:
            raise C.ConfigError("[finite] geometry must be 'flake' or 'ribbon'")
    except (NotImplementedError, ValueError) as e:
        raise C.ConfigError(f"[finite] {e}")
    T_.write_json(out, os.path.join(folder, "finite.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.finite_plot(out, folder, charge)}")
    return out


def run_transport(model, cfg, Ts, folder):
    """Two-terminal Landauer-Buttiker transport along a1: transmission T(E) (averaged over disorder samples) and, for
    every temperature, the linear-response coefficients at the model's chemical potential (fermions: G, S, kappa,
    Lorenz number; bosons: kappa)."""
    from ..geometries import transport as TRN
    p = cfg["transport"]
    Ny, Nx = int(p.get("Ny", 20)), int(p.get("Nx", 1))
    W, ns, seed = float(p.get("disorder", 0.0)), int(p.get("samples", 1)), int(p.get("seed", 0))
    en = p.get("energies", [-1.0, 1.0, 201])
    if len(en) != 3:
        raise C.ConfigError("[transport] energies = [E_min, E_max, number of points]")
    E = np.linspace(float(en[0]), float(en[1]), int(en[2]))
    charge, eta = p.get("charge"), float(p.get("eta", 1e-8))
    if not W:
        ns = 1
    if p.get("andreev", False):
        return _run_andreev(model, p, E, Ny, Nx, W, ns, seed, eta, folder, cfg)
    _log(f"[transport] ribbon {Ny} cells across, leads along a1, device {Nx} layers"
         + (f", Anderson disorder W = {W:g}, {ns} samples" if W else ", clean") + f", {len(E)} energies")
    try:
        runs = [TRN.transmission(model, Ny, E, Nx=Nx, disorder=W, seed=seed + s, eta=eta, charge=charge)
                for s in range(ns)]
    except (NotImplementedError, ValueError) as e:
        raise C.ConfigError(f"[transport] {e}")
    T = np.array([r["T"] for r in runs])
    out = dict(E=E, T=T.mean(0), T_std=T.std(0), Ny=Ny, Nx=Nx, disorder=W, samples=ns)
    cols, head = [E, out["T"], out["T_std"]], ["E", "T", "T_std"]
    if charge is not None:
        out["T_by_charge"] = {str(v): np.mean([r["T_by_charge"][v] for r in runs], 0) for v in runs[0]["T_by_charge"]}
        for v, t in out["T_by_charge"].items():
            cols.append(t); head.append(f"T_{charge}={v}")
    np.savetxt(os.path.join(folder, "transmission.csv"), np.column_stack(cols), delimiter=",",
               header="transmission between the two leads (sample mean and spread)\n" + ",".join(head))
    stats = model.species.statistics
    lin = []
    for t in Ts:
        # the coefficients need dE << T: T(E) again on a grid of its own (fermions: mu +- 12 T; bosons: 0 .. 40 T)
        Ef = np.linspace(-12 * t, 12 * t, 241) if stats == "fermi" else np.linspace(0, 40 * t, 402)[1:]
        Tf = np.mean([TRN.transmission(model, Ny, Ef, Nx=Nx, disorder=W, seed=seed + s, eta=eta)["T"]
                      for s in range(ns)], 0)
        c = TRN.landauer(Ef, Tf, t, mu=0.0, statistics="fermi" if stats == "fermi" else "bose")
        lin.append(dict(T=t, **{k: float(v) for k, v in c.items()}))
        _log(f"  T = {tstr(t)}: " + ", ".join(f"{k} = {v:.6g}" for k, v in c.items()))
    out["linear_response"] = lin
    T_.write_json(out, os.path.join(folder, "transport.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.transport_plot(out, folder, charge)}")
    return out


def _run_andreev(model, p, E, Ny, Nx, W, ns, seed, eta, folder, cfg):
    """[transport] andreev = true: normal lead | barrier | Nx superconducting layers | superconducting lead."""
    from ..geometries import transport as TRN
    U, lmu = float(p.get("barrier", 0.0)), p.get("lead_mu")
    _log(f"[transport] normal metal - superconductor junction, {Ny} cells across, barrier U = {U:g}, {Nx} "
         f"superconducting layers" + (f", lead mu = {lmu:g}" if lmu is not None else ""))
    try:
        runs = [TRN.andreev_conductance(model, Ny, E, Nx=Nx, barrier=U, disorder=W, seed=seed + s, eta=eta,
                                        lead_mu=lmu) for s in range(ns)]
    except (NotImplementedError, ValueError) as e:
        raise C.ConfigError(f"[transport] {e}")
    G = np.array([r["G"] for r in runs])
    out = dict(E=E, G=G.mean(0), G_std=G.std(0), R_he=np.mean([r["R_he"] for r in runs], 0),
               T_e=np.mean([r["T_e"] for r in runs], 0), Ny=Ny, Nx=Nx, barrier=U, disorder=W, samples=ns)
    i0 = int(np.argmin(np.abs(E)))
    _log(f"  G(E = {E[i0]:.3g}) = {out['G'][i0]:.6g} e^2/h  (Andreev reflection R_he = {out['R_he'][i0]:.6g}; a "
         "Majorana end mode gives 2 for any barrier)")
    np.savetxt(os.path.join(folder, "andreev.csv"), np.column_stack([E, out["G"], out["G_std"], out["R_he"], out["T_e"]]),
               delimiter=",", header="normal metal - superconductor junction, T = 0, bias eV = E; G in e^2/h\n"
                                     "E,G,G_std,R_he,T_e")
    T_.write_json(out, os.path.join(folder, "andreev.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.andreev_plot(out, folder)}")
    return out


def run_hallbar(model, cfg, Ts, folder):
    """Six-terminal Hall bar (multi-terminal Landauer-Buttiker): transmission matrix T_pq(E) and the resistances
    R_xx, R_xy, R_2t, R_nl (units h/q^2) at every energy, averaged over disorder samples."""
    from ..geometries import multiterminal as MT
    p = cfg["hallbar"]
    Nx, Ny, w = int(p.get("Nx", 30)), int(p.get("Ny", 12)), int(p.get("width", 4))
    W, ns, seed, eta = float(p.get("disorder", 0.0)), int(p.get("samples", 1)), int(p.get("seed", 0)), \
        float(p.get("eta", 1e-8))
    en = p.get("energies", [0.0, 0.0, 1])
    if len(en) != 3:
        raise C.ConfigError("[hallbar] energies = [E_min, E_max, number of points]")
    E = np.linspace(float(en[0]), float(en[1]), int(en[2]))
    if not W:
        ns = 1
    _log(f"[hallbar] device {Nx} x {Ny} cells, six leads (side windows {w} cells)"
         + (f", Anderson disorder W = {W:g}, {ns} samples" if W else ", clean") + f", {len(E)} energies")
    try:
        leads = MT.hall_bar_leads(Nx, Ny, width=w)
        runs = [MT.MultiTerminal(model, Nx, Ny, leads, disorder=W, seed=seed + s).transmission(E, eta=eta)
                for s in range(ns)]
    except (NotImplementedError, ValueError) as e:
        raise C.ConfigError(f"[hallbar] {e}")
    keys = ("Rxx", "Rxy", "R2t", "Rnl")
    R = np.array([[[MT.hall_bar_resistances(t)[k] for k in keys] for t in r["T"]] for r in runs])   # (ns, nE, 4)
    out = dict(E=E, leads=runs[0]["names"], T=np.mean([r["T"] for r in runs], 0), N=runs[0]["N"],
               sum_rule=np.max([r["sum_rule"] for r in runs], 0), Nx=Nx, Ny=Ny, width=w, disorder=W, samples=ns,
               **{k: R[:, :, i].mean(0) for i, k in enumerate(keys)},
               **{k + "_std": R[:, :, i].std(0) for i, k in enumerate(keys)})
    for i in np.unique(np.linspace(0, len(E) - 1, min(len(E), 5)).astype(int)):
        _log(f"  E = {E[i]:.4g}: R_xx = {out['Rxx'][i]:.6g}, R_xy = {out['Rxy'][i]:.6g}, R_2t = {out['R2t'][i]:.6g} "
             f"(h/e^2; R_xy = (V_B1 - V_T1)/I = -1/C in a Chern gap)")
    np.savetxt(os.path.join(folder, "hallbar.csv"),
               np.column_stack([E] + [out[k] for k in keys] + [out[k + "_std"] for k in keys]), delimiter=",",
               header="six-terminal Hall bar, resistances in h/e^2 (sample mean and spread)\n"
                      "E," + ",".join(keys) + "," + ",".join(k + "_std" for k in keys))
    T_.write_json(out, os.path.join(folder, "hallbar.json"))
    return out


def run_meanfield(model, cfg, Ts, folder):
    """[meanfield]: report the self-consistent solution (already built into the model) and write meanfield.json."""
    mf = model.extra.get("meanfield", {})
    _log(f"[meanfield] U = {mf['U']:g}, T = {mf['T']:g}: {mf['iterations']} iterations, error {mf['error']:.1e}; "
         f"Delta = {mf['delta']}, m = {mf['m']}, Omega = {mf['omega']:.8g}, mu = {mf['mu']:.6g}")
    T_.write_json(mf, os.path.join(folder, "meanfield.json"))
    return mf


def run_josephson(model, cfg, Ts, folder):
    """
    [josephson]: S | N | S junction cut along a1 from a superconducting model (qinetic.geometries.josephson).  On a
    grid of phase differences phi (input in units of pi) it writes
      * the `levels` lowest non-negative BdG eigenvalues E_n(phi) and their weight near the junction (Andreev bound
        states have most of it there; continuum and outer end states very little),
      * the current hbar I(phi) / e = -(1/2) Tr[tanh(H_BdG / 2T) dH_BdG/dphi] = 2 dF/dphi at every temperature
        (Beenakker, PRL 67, 3836 (1991); T = 0: tanh -> sign), and the critical current max_phi |I| on the grid,
      * with follow = true, one level followed adiabatically at fixed fermion parity (signed: 4 pi periodic for a
        topological junction, Kitaev 2001; Kwon, Sengupta and Yakovenko 2004),
      * the normal-state transmission tau_N(E = 0) of the same junction (Caroli; both spins counted).
    One diagonalization per phi serves the levels and every current (the same formulas as JosephsonJunction.spectrum
    and .current)."""
    from ..geometries import josephson as JJ
    p = cfg["josephson"]
    nL = int(p.get("n_left", 40))
    nR = int(p.get("n_right", nL))
    nN, U, Ny = int(p.get("n_normal", 0)), float(p.get("barrier", 0.0)), int(p.get("Ny", 1))
    ph = p.get("phases", [0.0, 2.0, 81])
    if len(ph) != 3 or int(ph[2]) < 1:
        raise C.ConfigError("[josephson] phases = [phi_min, phi_max, number of points], phi in units of pi")
    phis = np.pi * np.linspace(float(ph[0]), float(ph[1]), int(ph[2]))
    k = int(p.get("levels", 4))
    try:
        jj = JJ.junction(model, nL, nR, n_normal=nN, barrier=U, Ny=Ny)
    except (NotImplementedError, ValueError) as e:
        raise C.ConfigError(f"[josephson] {e}")
    _log(f"[josephson] S ({nL}) | " + (f"N ({nN}, U = {U:g})" if nN else f"barrier U = {U:g}") + f" | S ({nR}) "
         f"cells along a1, {Ny} across; {jj.M} BdG components, {len(phis)} phases "
         f"{ph[0]:g} pi .. {ph[1]:g} pi, T = {', '.join(tstr(t) for t in Ts)}")
    k = min(k, jj.M // 2)
    w = (0.5 * nN + 3) * model.lattice.a1[0]                        # junction window, as JosephsonJunction.spectrum
    near = (np.abs(jj.x - jj.x_junction) <= w + 1e-9).astype(float)
    E = np.zeros((len(phis), k)); Wj = np.zeros_like(E); I = np.zeros((len(Ts), len(phis)))
    for i, phi in enumerate(phis):
        e, V = np.linalg.eigh(jj.H(phi))                            # ascending, pairs +-E: upper half >= 0
        up = np.arange(jj.M // 2, jj.M // 2 + k)
        E[i], Wj[i] = e[up], near @ (np.abs(V[:, up]) ** 2)
        dE = np.real(np.sum(V.conj() * (jj.dH(phi) @ V), axis=0))   # Hellmann-Feynman dE_n/dphi
        for a, t in enumerate(Ts):
            f = np.tanh(e / (2 * t)) if t > 0 else np.sign(e)
            I[a, i] = -0.5 * np.sum(f * dE)                         # hbar I / e
    Ic = np.max(np.abs(I), axis=1)
    phic = phis[np.argmax(np.abs(I), axis=1)]
    try:
        tauN = float(jj.normal_transmission(0.0)[0])
    except (NotImplementedError, ValueError, np.linalg.LinAlgError):
        tauN = None
    out = dict(phi=phis, phi_over_pi=phis / np.pi, E=E, junction=Wj, T=list(Ts), I=I, Ic=Ic, phi_c=phic,
               n_left=nL, n_right=nR, n_normal=nN, barrier=U, Ny=Ny, levels=k, normal_transmission=tauN,
               current_units="hbar I / e (an energy): divide by Delta for I in units of e Delta / hbar")
    # the Andreev level: at every phi the reported level with the largest weight near the junction (the lowest one
    # may be a pair of outer end states, e.g. the Majoranas at the far ends of a topological wire)
    na = np.argmax(Wj, axis=1)
    Ea = E[np.arange(len(phis)), na]
    out["andreev_index"], out["E_andreev"] = na, Ea
    i0, i1 = int(np.argmin(Ea)), int(np.argmax(Ea))
    _log(f"  Andreev level (largest weight near the junction): E = {Ea[i0]:.6g} at phi = {phis[i0] / np.pi:.4g} pi "
         f"to {Ea[i1]:.6g} at {phis[i1] / np.pi:.4g} pi; lowest level E_0 = {E[:, 0].min():.3g} .. {E[:, 0].max():.3g}"
         + (f"; normal-state transmission T_N(0) = {tauN:.6g} (both spins)" if tauN is not None else ""))
    for a, t in enumerate(Ts):
        _log(f"  T = {tstr(t)}: critical current hbar I_c / e = max |I| = {Ic[a]:.6g} at phi = {phic[a] / np.pi:.4g} pi")
    cols = [phis / np.pi] + [E[:, n] for n in range(k)] + [Wj[:, n] for n in range(k)] + [Ea] + list(I)
    head = (["phi_over_pi"] + [f"E_{n}" for n in range(k)] + [f"junction_weight_{n}" for n in range(k)]
            + ["E_andreev"] + [f"I_T={t:g}" for t in Ts])
    if p.get("follow", False):
        if len(phis) > 1 and np.max(np.abs(np.diff(phis))) > np.pi / 10 + 1e-12:
            _log("  warning: follow needs a small phase step (<= pi/10); the level may jump to another state")
        br = jj.follow(phis)
        out["follow"] = dict(E=br["E"], junction=br["junction"])
        sc = np.nonzero(np.diff(np.sign(br["E"])))[0]
        _log(f"  level followed at fixed fermion parity: E({phis[0] / np.pi:g} pi) = {br['E'][0]:+.6g}, "
             f"E({phis[-1] / np.pi:g} pi) = {br['E'][-1]:+.6g}; sign changes between "
             + (", ".join(f"{phis[j] / np.pi:.4g} pi and {phis[j + 1] / np.pi:.4g} pi" for j in sc) or "none")
             + (" (a topological junction: 4 pi periodic)" if len(sc) else " (no zero crossing: 2 pi periodic)"))
        cols += [br["E"], br["junction"]]; head += ["E_follow", "junction_weight_follow"]
    np.savetxt(os.path.join(folder, "josephson.csv"), np.column_stack(cols), delimiter=",",
               header="Josephson junction: lowest non-negative BdG levels E_n(phi), their weight near the junction, "
                      "current hbar I / e per temperature\n" + ",".join(head))
    T_.write_json(out, os.path.join(folder, "josephson.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.josephson_plot(out, folder)}")
    return out


# ===================================================================================================== hydrodynamics
def _span(v, default=None):
    """A number, a list or {start, stop, num} -> list of floats (None -> default)."""
    if v is None:
        return default
    return C.temperatures(v)


def run_viscosity(model, cfg, Ts, folder):
    """
    [viscosity]: viscosity tensor eta_ijkl of the quasiparticle gas (qinetic.engines.viscosity; G. Saez and R. E.
    Troncoso, "Viscosity of two-dimensional magnon fluids", in preparation).  At every temperature:
      * lattice tensors of the band structure (any quadratic model, Bogoliubov included): the relaxation-time tensor
        (lifetime tau) and the intrinsic interband Kubo bubble (Hall viscosity eta_H, odd eta^A), both reduced to
        the isotropic coefficients zeta_B, eta, eta_R, eta_x, eta_H, eta_A (exact for C_3, C_4 symmetric tensors);
      * two-magnon collisions (number-conserving ferromagnets with an easy axis kappa_z > 0): shear eta, bulk zeta_B
        and rotational eta_R viscosities from the Galerkin solution of every angular channel, with the sources read
        from the lowest band (band_expansion);
      * the table F(z, zeta) of every channel on the grid `zeta` for the fugacities `z`.
    Writes viscosity.json, viscosity.csv and viscosity.png."""
    from ..engines import viscosity as V
    from ..exporters.tables import write_csv
    p = cfg["viscosity"]
    S = float(p.get("S", cfg.get("model", {}).get("S", 1.0)))
    K = cfg.get("anisotropy", {}).get("K") if isinstance(cfg.get("anisotropy"), dict) else None
    kz = p.get("kappa_z", -float(K) if isinstance(K, (int, float)) else None)
    tau = float(p.get("tau", 1.0))
    mu = float(p.get("mu", 0.0))
    N = p.get("N", 240)
    N = tuple(int(x) for x in N) if isinstance(N, (list, tuple)) else int(N)
    channels = list(p.get("channels", ["shear", "bulk", "rotation"]))
    bad = [c for c in channels if c not in ("shear", "bulk", "rotation")]
    if bad:
        raise C.ConfigError(f"[viscosity] channels: 'shear', 'bulk', 'rotation' (got {bad})")
    grid = dict(n_radial=int(p.get("n_radial", 32)), n_angle=int(p.get("n_angle", 48)))
    number_conserving = np.allclose(np.asarray(model.species.metric, float), np.eye(model.dim))
    collide = bool(p.get("collisions", True))
    if collide and (not number_conserving or model.species.statistics != "bose"):
        _log("  [viscosity] two-magnon collisions: number-conserving magnons (ferromagnets) only; skipped")
        collide = False
    if collide and (kz is None or float(kz) <= 0):
        _log("  [viscosity] two-magnon collisions need an easy-axis kappa_z > 0 ([viscosity] kappa_z, or [anisotropy] "
             "K < 0); skipped")
        collide = False
    out = dict(T=list(Ts), tau=tau, S=S, kappa_z=None if kz is None else float(kz), N=N, channels=channels,
               conventions="eta_ijkl per unit area (hbar = k_B = 1, lattice length unit); <T_ij> = P delta_ij - "
                           "eta_ijkl d_k v_l; tau basis 0 dilation, 1-2 shears, 3 rotation; isotropic coefficients "
                           "zeta_B, eta, eta_R, eta_x, eta_H, eta_A [ST SM Eq. (iso)]")
    _log(f"[viscosity] T = {tlist(Ts)}" + (f", kappa_z = {float(kz):g}, S = {S:g}" if kz is not None else "")
         + f"; lattice tensors on a {N} k grid, tau = {tau:g}" + ("; collisions: " + ", ".join(channels) if collide else ""))
    rows = []
    if bool(p.get("lattice_tensors", True)):
        sh = C.grid_shift(model)
        g = QKTGrid(model, N=N, shift=sh)
        vac = bool(p.get("vacuum", False))
        rta, intr = [], []
        for T in Ts:
            er, ei = V.rta_tensor(g, T, tau, mu=mu), V.intrinsic_tensor(g, T, mu=mu, vacuum=vac)
            rta.append(er); intr.append(ei)
            cr, ci = V.isotropic_coefficients(er), V.isotropic_coefficients(ei)
            row = dict(T=T, **{f"rta_{k}": v for k, v in cr.items()}, **{f"intrinsic_{k}": v for k, v in ci.items()},
                       rta_anisotropy=V.anisotropy_residual(er))
            rows.append(row)
            _log(f"  T = {tstr(T)}: RTA eta = {cr['eta']:.6g}, zeta_B = {cr['zeta_B']:.4g}, eta_R = {cr['eta_R']:.4g}; "
                 f"intrinsic eta_H = {ci['eta_H']:.6g}, eta_A = {ci['eta_A']:.6g}")
        out.update(rta_tensor=np.array(rta), intrinsic_tensor=np.array(intr))
    else:
        rows = [dict(T=T) for T in Ts]
    try:
        from .. import symmetry as SY
        cs = dict(cfg); cs["model"] = dict(cfg.get("model", {}), bdg=True)
        for nm, fn in (("magnetic_point_group", SY.magnetic_point_group), ("spin_point_group", SY.spin_point_group)):
            al = V.allowed_components(fn(C.model_from_config(cs)))
            out[nm] = dict(n_even=al["n_even"], n_odd=al["n_odd"], even=al["even"], odd=al["odd"])
        _log(f"  allowed coefficients (magnetic point group): even {out['magnetic_point_group']['even']}, odd "
             f"{out['magnetic_point_group']['odd']}; spin point group: {out['spin_point_group']['n_even']} + "
             f"{out['spin_point_group']['n_odd']}")
    except Exception as e:                                          # noqa: BLE001  (symmetry is a bonus)
        _log(f"  symmetry analysis skipped: {type(e).__name__}: {e}")
    if collide:
        kz = float(kz)
        ex = V.band_expansion(model)
        up = V.universal_parameters(model, kz, S)
        e0T = up["eta0_over_T"]
        if "c_L" in p:
            J = float(p.get("J", abs(next((it["J"] for it in cfg.get("interaction", []) if it.get("type") == "heisenberg"), 1.0))))
            e0T = float(p["c_L"]) * J * S / (float(p.get("a", 1.0)) ** 2 * kz ** 2)
        out["band"] = dict(E0=ex["E0"], m=ex["m"], lambda_T=ex["lambda_T"], rotation_l=ex["rotation_l"],
                           a_rotation=ex["rotation"], harmonics={str(l): v for l, v in ex["harmonics"].items()},
                           mass_anisotropy=ex["mass_anisotropy"], g=up["g"], A_s=up["A_s"], eta0_over_T=e0T,
                           c_L_band=up["eta0_over_T"] * kz ** 2)
        _log(f"  lowest band: E0 = {ex['E0']:.6g}, m = {ex['m']:.6g}, lambda_T = {ex['lambda_T']:.6g} (bulk source), "
             f"rotation l = {ex['rotation_l']}; eta_0/T = {e0T:.6g}")
        cache = {}
        for row, T in zip(rows, Ts):
            cv = V.collisional_viscosities(model, T, kz, S, mu=mu, channels=channels, expansion=ex,
                                           eta0_over_T=e0T, grid=grid, cache=cache)
            row.update({k: v for k, v in cv.items() if k != "T"})
            _log(f"  T = {tstr(T)}: z = {cv['z']:.4g}, zeta = {cv['zeta']:.4g}: "
                 + ", ".join(f"{k} = {cv[k]:.6g}" for k in ("eta", "zeta_B", "eta_R") if k in cv))
        zg = _span(p.get("zeta"))
        if zg is not None:
            tab = {}
            for z in [float(x) for x in p.get("z", [0.0])]:
                for ch, l in (("shear", 2), ("bulk", 0), ("rotation", ex["rotation_l"])):
                    if ch in channels and l is not None:
                        gg = dict(grid, x_max=8.0) if l == 6 else grid
                        G = V.MagnonGalerkin(z, l=l, **gg)
                        tab[f"F_l={l}_z={z:g}"] = [G.F(x) for x in zg]
            out["F_table"] = dict(zeta=zg, **tab)
    out["rows"] = rows
    write_csv(rows, os.path.join(folder, "viscosity.csv"))
    T_.write_json(out, os.path.join(folder, "viscosity.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.viscosity_plot(out, folder)}")
    return out


def _subtable(p, name, where):
    """A nested table ([bec.josephson]) checked against its schema description (the validator sees top-level
    tables only)."""
    from ..inputs.schema import TABLES, suggest
    sub = p.get(name, {})
    if not isinstance(sub, dict):
        raise C.ConfigError(f"[{where}] must be a table")
    known = TABLES[where].keys
    for k in sub:
        if k not in known:
            raise C.ConfigError(f"[{where}]: unknown key '{k}'{suggest(k, known)}")
    return sub


def run_bec(model, cfg, Ts, folder):
    """
    [bec]: Bose-Einstein condensation of a pumped magnon gas (qinetic.analysis.bec).  Band minimum and mass;
    at every temperature the density at the given E_min - mu (`delta`) or chemical potentials (`mu`), the finite-grid
    critical density, and the split of every total density (`density`) into condensate and thermal parts.  JzS adds a
    periodic ferromagnetic stacking (a 3D gas, densities per volume).  [bec.josephson]: two condensates through a weak
    link cut from the model along a1: two-mode parameters, Smerzi's Lambda, plasma frequency, critical current,
    self-trapping threshold, the two-mode dynamics z(t), phi(t), I(t) from (z0, phi0), and the ac Josephson frequency
    of a field step delta_B.  Writes bec.json, bec.png."""
    from ..analysis import bec as B
    p = cfg["bec"]
    Tb = _span(p.get("temperatures"), list(Ts))
    N = p.get("N", 100)
    N = tuple(int(x) for x in N) if isinstance(N, (list, tuple)) else int(N)
    perp, Nz, c = None, 1, float(p.get("c", 1.0))
    if "JzS" in p:
        perp, Nz = B.ferromagnetic_stacking(float(p["JzS"]), c), int(p.get("Nz", N if np.ndim(N) == 0 else N[0]))
    bm = B.band_minimum(model)
    gas = B.MagnonGas(model, N, shift=float(p.get("shift", 0.0)), perpendicular=perp, Nz=Nz, c=c)
    dim = "3D (periodic stacking)" if perp is not None else "2D"
    out = dict(T=Tb, N=N, dimension=dim, JzS=p.get("JzS"), Nz=Nz if perp is not None else None,
               E_min=bm["E0"], mass=bm["m"], degenerate_minima=bm["g"], E0_grid=float(gas.E0),
               minima=[dict(k=m_["k"], E=m_["E"], M=m_["M"]) for m_ in bm["minima"]],
               units="densities per unit cell area (2D) or per unit volume (3D); hbar = k_B = 1")
    _log(f"[bec] {dim} magnon gas on a {N} grid: E_min = {bm['E0']:.6g}, m = {bm['m']:.6g}, {bm['g']} minimum(a); "
         f"T = {tlist(Tb)}")
    deltas = [float(x) for x in p.get("delta", [])]
    mus = [float(x) for x in p.get("mu", [])]
    dens = [float(x) for x in p.get("density", [])]
    per_T = []
    for T in Tb:
        r = dict(T=T, critical_density=gas.critical_density(T))
        r["density_at_delta"] = [gas.density_below(d, T) for d in deltas]
        r["density_at_mu"] = [gas.density(m_, T) for m_ in mus]
        r["condensate"] = [gas.condensate(n, T) for n in dens]
        per_T.append(r)
        _log(f"  T = {tstr(T)}: finite-grid n_c = {r['critical_density']:.6g}"
             + "".join(f"; n = {n:g}: mu = {cd['mu']:.6g}, condensate fraction {cd['fraction']:.4g}"
                       for n, cd in zip(dens, r["condensate"])))
    out.update(delta=deltas, mu=mus, density=dens, per_T=per_T)
    if dens and bool(p.get("critical_temperature", False)):
        out["critical_temperature"] = [gas.critical_temperature(n) for n in dens]
        _log("  finite-grid T_c: " + ", ".join(f"n = {n:g}: {t:.6g}" for n, t in zip(dens, out["critical_temperature"])))
    if "josephson" in p:
        j = _subtable(p, "josephson", "bec.josephson")
        nL = int(j.get("n_left", 10)); nR = int(j.get("n_right", nL)); link = float(j.get("link", 0.02))
        K = cfg.get("anisotropy", {}).get("K", 0.0) if isinstance(cfg.get("anisotropy"), dict) else 0.0
        U = float(j.get("U", B.hartree_U_from_anisotropy(float(K)) if isinstance(K, (int, float)) else 0.0))
        dB = float(j.get("delta_B", 0.0))
        wl = B.weak_link_chain(model, nL, nR, link=link)
        tm, info = B.two_mode_from_lattice(wl["H"], wl["left"], U)
        NT = float(j["NT"]) if "NT" in j else (tm.NT_for_Lambda(float(j.get("Lambda", 2.0))) if U != 0 else 1.0)
        z0, phi0 = float(j.get("z0", 0.1)), np.pi * float(j.get("phi0", 0.0))
        wp = tm.plasma_frequency(NT)
        tt = np.linspace(0.0, float(j.get("periods", 8.0)) * 2 * np.pi / wp, int(j.get("points", 2000)))
        ev = tm.evolve(NT, z0, phi0, tt)
        jo = dict(n_left=nL, n_right=nR, link=link, U=U, E1=tm.E1, E2=tm.E2, U1=tm.U1, U2=tm.U2, K=tm.K, NT=NT,
                  Lambda=tm.Lambda(NT), DeltaE=tm.DeltaE(NT), plasma_frequency=wp, critical_current=tm.critical_current(NT),
                  lambda_c=float(B.TwoMode.lambda_c(z0, phi0)) if z0 != 0 else None, z0=z0, phi0=phi0,
                  gap=info["gap"], levels=info["levels"], t=tt, z=ev["z"], phi=ev["phi"], I=ev["I"],
                  oscillation_frequency=B.oscillation_frequency(tt, ev["z"]))
        jo["self_trapped"] = bool(np.min(ev["z"]) > 0) if z0 > 0 else None
        if dB:
            wl_ac = B.weak_link_chain(model, nL, nR, link=link, offset_right=dB)
            tma, _ = B.two_mode_from_lattice(wl_ac["H"], wl_ac["left"], U, H_modes=wl["H"])
            jo.update(delta_B=dB, ac_frequency=float(np.hypot(tma.E1 - tma.E2, 2 * tma.K)), ac_E1=tma.E1, ac_E2=tma.E2)
        out["josephson"] = jo
        _log(f"  [bec.josephson] {nL} | link {link:g} | {nR} cells: K = {tm.K:.6g}, U_1 = {tm.U1:.6g}, N_T = {NT:.6g}, "
             f"Lambda = {jo['Lambda']:.6g}; omega_p = {wp:.6g} (two-mode ODE {jo['oscillation_frequency']:.6g}), "
             f"I_c = {jo['critical_current']:.6g}" + (f", Lambda_c(z0) = {jo['lambda_c']:.6g}" if jo["lambda_c"] else "")
             + (f"; ac Josephson frequency {jo['ac_frequency']:.6g} for delta_B = {dB:g}" if dB else ""))
    T_.write_json(out, os.path.join(folder, "bec.json"))
    if cfg.get("output", {}).get("plots", True):
        _log(f"  figure -> {P.bec_plot(out, folder)}")
    return out


def run_collisions(model, cfg, Ts, folder):
    """
    [collisions]: collisions between the magnons of the model and a partner species (qinetic.engines.interspecies,
    qinetic.models.vertices): electrons on the magnet's sites (nearest-neighbour hopping t, chemical potential mu,
    spin split by the mean-field s-d exchange) with the s-d vertex, or phonons (springs k_L, k_T, mass) with the
    exchange-striction vertex.  Golden-rule rates of the carriers at the given k points (electrons for 'sd', magnons
    for 'striction') at every temperature, and on a common grid the linearized collision operator (symmetry,
    positivity) and the coupled-Boltzmann Onsager matrix with intrinsic relaxation times tau_A (carriers) and tau_B
    (bosons): the drag coefficients and their weak-coupling closed form.  Writes collisions.json, collisions.png."""
    from ..engines import interspecies as IS
    from ..models import partners as PT
    p = cfg["collisions"]
    partner = p.get("partner")
    if partner not in ("electrons", "phonons"):
        raise C.ConfigError("[collisions] partner = \"electrons\" or \"phonons\"")
    vertex = p.get("vertex", "sd" if partner == "electrons" else "striction")
    if (partner, vertex) not in (("electrons", "sd"), ("phonons", "striction")):
        raise C.ConfigError("[collisions] vertex: \"sd\" (electrons) or \"striction\" (phonons)")
    S = float(p.get("S", cfg.get("model", {}).get("S", 1.0)))
    shell = int(p.get("shell", 1))
    Tc = _span(p.get("temperatures"), list(Ts))
    try:
        if partner == "electrons":
            # the exchanged magnon must be in a basis with plain boson columns: an antiferromagnet in the reduced
            # (a, b^dag) basis is converted to its BdG form (same spectrum; vertices.nambu_doubled)
            from ..models.vertices import nambu_doubled
            reduced = not model.bdg and not np.allclose(np.asarray(model.species.metric, float), np.eye(model.dim))
            mag = nambu_doubled(model) if reduced else model
            el, resolve, v = PT.sd_electrons(mag, t=float(p.get("t", 1.0)), mu=float(p.get("mu", 0.0)),
                                             J_sd=float(p.get("J_sd", 0.0)), S=S, shell=shell)
            A_model, B_model, sym = el, mag, "electrons (s-d exchange)"
        else:
            ph = PT.lattice_phonons(model, k_L=float(p.get("k_L", 0.0)), k_T=float(p.get("k_T", 0.0)),
                                    mass=float(p.get("mass", 1.0)), shell=shell)
            v = PT.striction_vertex(model, ph, float(p.get("dJ", 0.0)), S, shell=shell)
            A_model, B_model, resolve, sym = model, ph, None, "phonons (exchange striction)"
    except (ValueError, NotImplementedError) as e:
        raise C.ConfigError(f"[collisions] {e}")
    sigma, sig_r = float(p.get("sigma", 0.02)), float(p.get("sigma_rate", 1e-4))
    adaptive = p.get("adaptive")
    adaptive = None if adaptive is None else float(adaptive)
    band = int(p.get("band", 0))
    pts = [np.asarray(k, float) for k in p.get("points", [])]
    Nr = int(p.get("N_rate", 400))
    _log(f"[collisions] magnons + {sym}; rates of {len(pts)} carrier state(s) on a {Nr}^2 boson grid "
         f"(sigma {sig_r:g}, adaptive {adaptive}), T = {tlist(Tc)}")
    out = dict(partner=partner, vertex=vertex, T=Tc, points=[k.tolist() for k in pts], band=band, N_rate=Nr,
               units="rates hbar/tau in energy units; Onsager matrix per unit area (charges: electrons -1, heat E)")
    if pts:
        Bb = IS.Bands(B_model, Nr)
        rates = np.zeros((len(Tc), len(pts), 4))
        for a, T in enumerate(Tc):
            for i, k in enumerate(pts):
                r = IS.carrier_rate_at(A_model, k, band, Bb, v, T, sigma=sig_r, resolve=resolve, adaptive=adaptive)
                rates[a, i] = (r["absorption"], r["emission"], r.get("pair", 0.0), r["total"])
            _log(f"  T = {tstr(T)}: 1/tau = " + ", ".join(f"{x:.6g}" for x in rates[a, :, 3]))
        out["rates"] = dict(absorption=rates[..., 0], emission=rates[..., 1], total=rates[..., 3])
        if IS._is_bogoliubov(A_model):                    # antiferromagnetic magnons: pair (confluence) channel
            out["rates"]["pair"] = rates[..., 2]
    if bool(p.get("drag", True)):
        Ng = int(p.get("N", 32))
        Td = float(p.get("T_drag", Tc[0]))
        tA, tB = float(p.get("tau_A", 10.0)), float(p.get("tau_B", 5.0))
        A = IS.Bands(A_model, Ng, shift=0.5, resolve=resolve)         # carriers off k = 0; bosons on the plain grid
        Bg = IS.Bands(B_model, Ng)
        coll = IS.Interspecies(A, Bg, v, sigma=sigma, adaptive=adaptive, normal_only=bool(p.get("normal_only", True)))
        Cop = coll.operator(Td)
        Cd = Cop.toarray() if Cop.shape[0] <= 6000 else None
        if partner == "electrons":
            ch = {"charge": coll.stack(-1.0, None), "heat_A": coll.stack(A.E, None), "heat_B": coll.stack(None, Bg.E)}
            QA, QB = -np.ones_like(A.E), Bg.E
        else:
            ch = {"heat_A": coll.stack(A.E, None), "heat_B": coll.stack(None, Bg.E)}
            QA, QB = A.E, Bg.E
        names, L = IS.coupled_response(coll, Td, tA, tB, ch)
        i0, iB = 0, names.index("heat_B")
        lo = IS.drag_leading_order(coll, Td, tA, tB, QA, QB)
        dr = dict(N=Ng, T=Td, tau_A=tA, tau_B=tB, sigma=sigma, names=names, L=L, drag=float(L[i0, 0, iB, 0]),
                  drag_reverse=float(L[iB, 0, i0, 0]), drag_leading_order=lo, n_processes=int(len(coll.ia)))
        if Cd is not None:
            sc = np.abs(Cd).max()
            dr.update(asymmetry=float(np.abs(Cd - Cd.T).max() / sc), min_eigenvalue=float(np.linalg.eigvalsh(Cd).min() / sc))
        if partner == "electrons":
            dr["drag_thermopower"] = float(L[i0, 0, iB, 0] / (Td * L[i0, 0, i0, 0]))
        out["drag"] = dr
        _log(f"  operator on a {Ng}^2 grid at T = {tstr(Td)}: {dr['n_processes']} processes"
             + (f", asymmetry {dr['asymmetry']:.1e}, min eigenvalue {dr['min_eigenvalue']:.1e} (relative)" if Cd is not None else "")
             + f"; drag L[{names[i0]}, heat_B]_xx = {dr['drag']:.6g} (reverse {dr['drag_reverse']:.6g}, weak-coupling "
             f"closed form {lo:.6g})" + (f"; drag thermopower {dr['drag_thermopower']:.6g} k_B/e" if partner == "electrons" else ""))
    T_.write_json(out, os.path.join(folder, "collisions.json"))
    if cfg.get("output", {}).get("plots", True) and pts:
        _log(f"  figure -> {P.collisions_plot(out, folder)}")
    return out
