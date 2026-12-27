"""
Figures and tables written by `qkt run` / `qkt bands`.

Color code: heat (energy) orange, spin blue, light green.  Line style encodes the second attribute
(drive or power of tau), so identity never relies on color alone.
"""
import csv
import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

COLOR = {"heat": "#eb6834", "spin": "#2166ac", "light": "#1b9e77"}
INK, MUTED = "#222222", "#8a8880"
STYLE = {"gradient": "-", "force": "--", "zeeman": "-.", "electric": ":", 2: "-", 1: ":", 0: "--"}
mpl.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
                     "axes.grid": True, "grid.color": "#e4e2dc", "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK})


def _save(fig, folder, name):
    p = os.path.join(folder, name)
    fig.savefig(p + ".png", dpi=200, bbox_inches="tight"); fig.savefig(p + ".pdf", bbox_inches="tight")
    plt.close(fig)
    return p + ".png"


def bands(x, up, dn, ticks, labels, folder):
    """up: magnons of spin-up sites (spin -1), dn: magnons of spin-down sites (spin +1)."""
    fig, ax = plt.subplots(figsize=(4, 3))
    for n in range(up.shape[1]):
        ax.plot(x, up[:, n], "-", color=INK, lw=1.2, label=r"magnon $S^z=-1$" if n == 0 else None)
    for n in range(dn.shape[1]):
        ax.plot(x, dn[:, n], "--", color=COLOR["spin"], lw=1.2, label=r"magnon $S^z=+1$" if n == 0 else None)
    ax.set_xticks(ticks); ax.set_xticklabels(labels); ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("magnon energy"); ax.grid(axis="x")
    if up.shape[1] and dn.shape[1]:
        ax.legend(fontsize=7)
    return _save(fig, folder, "bands")


# ------------------------------------------------------------------ bulk
from .tables import write_csv, bulk_tables   # noqa: E402,F401  (moved to tables.py)


def bulk_plots(res, folder):
    """Hall coefficient and the three second-order coefficients (x;yy, y;xx) versus T, only for what was computed."""
    T = np.array([r["T"] for r in res])
    out = []
    present = sorted({k.split("_")[1] for k in res[0] if k.startswith(("linear_", "second_"))},
                     key=lambda o: ("heat", "spin").index(o) if o in ("heat", "spin") else 2)
    for obs in present:
        lin = sorted({k[len("linear_"):] for k in res[0] if k.startswith(f"linear_{obs}")})
        sec = sorted({k[len("second_"):] for k in res[0] if k.startswith(f"second_{obs}") and not k.endswith(("_total", "_exact"))})
        if not lin and not sec:
            continue
        sym = {"heat": r"\kappa", "spin": r"\alpha", "charge": r"\sigma"}.get(obs, r"\chi")
        panels = []                                   # (title, list of (label, style, values))
        if lin:
            panels.append((rf"linear Hall ${sym}_{{xy}}$",
                           [(t.split("_")[1], STYLE[t.split("_")[1]], [r[f"linear_{t}"]["hall"] for r in res]) for t in lin]))
        for n, comp, name in (("n=2", "x;yy", "Drude"), ("n=1", "y;xx", "Berry dipole"), ("n=0", "x;yy", "intrinsic")):
            if sec:
                sup = n[-1]
                panels.append((rf"{name} ${sym}^{{({sup})}}_{{{comp}}}$",
                               [(t.split("_")[1], STYLE[t.split("_")[1]], [r[f"second_{t}"][n][comp] for r in res])
                                for t in sec]))
        scale = max(np.abs(v).max() for _, ser in panels for _, _, v in ser) or 1.0
        fig, axs = plt.subplots(1, len(panels), figsize=(2.75 * len(panels), 2.6), squeeze=False)
        for ax, (title, ser) in zip(axs[0], panels):
            top = max(np.abs(v).max() for _, _, v in ser)
            zero = top < 1e-5 * scale or top < 1e-10     # relative to the largest coefficient, or round-off in absolute terms
            for lab, ls, v in ser:
                ax.plot(T, np.zeros_like(T) if zero else v, ls, color=COLOR.get(obs, INK), label=lab)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_title(title, fontsize=9); ax.set_xlabel(r"$k_BT$")
            if zero:
                # below 1e-5 of the largest coefficient: zero within the k-grid error (falls as N^-4); exact values in the CSV
                ax.set_ylim(-1, 1); ax.set_yticks([0])
                ax.text(0.5, 0.62, "zero within numerical precision\n(< 1e-5 of the largest or < 1e-10; see CSV)", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color=MUTED)
            if len(ser) > 1:
                ax.legend(fontsize=7)
        fig.tight_layout()
        out.append(_save(fig, folder, f"bulk_{obs}"))
    return out


# ------------------------------------------------------------------ ribbon
def ribbon_plot(out, folder):
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for rec in out:
        ls = STYLE[rec["drive"]]
        ax.plot(rec["y"], rec["coefficient_profile"], ls, color=COLOR.get(rec["observable"], INK),
                label=f"{rec['observable']}, {rec['drive']}, T={rec['T']:g}, tau={rec['tau']:g}")
    ax.set_xlabel("y (lattice units)"); ax.set_ylabel("second-order coefficient (local)")
    ax.axhline(0, color=MUTED, lw=0.6)
    if len(out) > 1:
        ax.legend(fontsize=7)
    return _save(fig, folder, "ribbon_profiles")


# ------------------------------------------------------------------ flake
def flake_plot(out, folder):
    rec = out[0]
    r = np.asarray(rec["r"])
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    key, name = "spin_accumulation", "spin"
    if np.all(np.isnan(np.asarray(rec[key][1], float))):          # non-collinear order: S^z not conserved
        key, name = "energy_accumulation", "energy"
    for ax, n, t in ((axs[0], 1, f"{name} accumulation, first order"), (axs[1], 2, f"{name} accumulation, second order")):
        v = np.asarray(rec[key][n]); vmax = np.abs(v).max() or 1.0
        sc = ax.scatter(r[:, 0], r[:, 1], c=v, cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=6)
        ax.set_aspect("equal"); ax.set_title(t, fontsize=9); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(sc, ax=ax, shrink=0.8)
    fig.suptitle(f"T = {rec['T']:g}, tau = {rec['tau']:g}", fontsize=9)
    return _save(fig, folder, "flake_maps")


# ------------------------------------------------------------------ light
def light_plot(out, folder):
    """Panels: photocurrent along x, along y, absorbed power.  Color = observable, line style = polarization."""
    pols = []
    for spec in out:
        if spec["polarization"] not in pols:
            pols.append(spec["polarization"])
    ls = {p: st for p, st in zip(pols, ["-", "--", ":", "-."] * 4)}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3))
    seen = set()
    for spec in out:
        w = np.asarray(spec["omega"]); J = np.asarray(spec["current"]); p = spec["polarization"]
        lab = f"{spec['observable']}, pol {p}" + (f", T={spec['T']:g}" if len({s_['T'] for s_ in out}) > 1 else "")
        for k in (0, 1):
            axs[k].plot(w, J[:, k], ls[p], color=COLOR.get(spec["observable"], INK), label=lab)
        key = (p, spec["T"])
        if key not in seen:
            seen.add(key)
            axs[2].plot(w, spec["absorption"], ls[p], color=COLOR["light"], label=f"pol {p}")
    for ax, t in zip(axs, ("DC photocurrent $j_x$", "DC photocurrent $j_y$", "absorbed power")):
        ax.set_title(t, fontsize=9); ax.set_xlabel(r"$\hbar\omega$"); ax.axhline(0, color=MUTED, lw=0.6)
        ax.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, folder, "light_spectra")


def heater_plot(out, folder):
    """Self-consistent heater: even (circular) and odd (domain-dependent) parts of the lattice temperature."""
    from matplotlib.tri import Triangulation
    rec = out[0]
    r = np.asarray(rec["r"]); tri = Triangulation(r[:, 0], r[:, 1])
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    for a, key, name, cm in ((axs[0], "even", "even part (both domains)", "Oranges"),
                             (axs[1], "odd", "odd part (reverses with the order)", "RdBu_r")):
        v = np.asarray(rec[key], float); m = np.abs(v).max()
        im = a.tripcolor(tri, v, shading="gouraud", cmap=cm, vmin=(0 if key == "even" else -m), vmax=m)
        a.set_aspect("equal"); a.axis("off"); a.set_title(name)
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle(f"lattice temperature around a heater, T = {rec['T']:.3g}, tau = {rec['tau']:.3g}")
    path = os.path.join(folder, "heater.png")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


# ------------------------------------------------------------------ finite systems
def finite_plot(out, folder, charge=None):
    """Flake: spectrum (corner states highlighted, sign of <charge> as filled / open markers) and the density of
    every corner state.  Ribbon: bands coloured by the edge on which each state lives."""
    if out["geometry"] == "ribbon":
        fig, ax = plt.subplots(figsize=(4, 3))
        side = out["top"] - out["bottom"]
        for n in range(out["E"].shape[1]):
            ax.scatter(out["kx"], out["E"][:, n], c=side[:, n], cmap="coolwarm", vmin=-1, vmax=1, s=1.5, lw=0)
        ax.set_xlabel(r"$k_x$"); ax.set_ylabel("energy"); ax.set_title("ribbon: red top edge, blue bottom edge",
                                                                         fontsize=8)
        return _save(fig, folder, "finite")
    E, cs = np.asarray(out["E"]), out["corner_states"]
    if "majorana" in out and out.get("Ny") == 1:            # a superconducting wire: spectrum and the two Majoranas
        mj = out["majorana"]
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(7, 2.8), gridspec_kw=dict(width_ratios=[1, 1.6]))
        a0.plot(np.arange(len(E)), E, ".", color=MUTED, ms=3)
        a0.set_xlabel("state"); a0.set_ylabel("Bogoliubov energy")
        a0.set_title(f"lowest pair: $\\pm${mj['E0']:.1e}", fontsize=8)
        x = np.asarray(mj["x"])
        for j, (ls, c) in enumerate(((None, COLOR["heat"]), (None, COLOR["spin"]))):
            a1.plot(x, np.asarray(mj["density"][j]), "o-", ms=3, lw=1, color=c, label=f"Majorana {j + 1}")
        a1.set_xlabel("x"); a1.set_ylabel(r"$|\chi|^2$"); a1.legend(fontsize=7)
        return _save(fig, folder, "finite")
    nmap = min(len(cs), 8)
    fig = plt.figure(figsize=(4 + 1.6 * ((nmap + 1) // 2), 3.2))
    gs = fig.add_gridspec(2, 1 + (nmap + 1) // 2, width_ratios=[2.5] + [1] * ((nmap + 1) // 2))
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(np.arange(len(E)), E, ".", color=MUTED, ms=2)
    for s in cs:
        up = s.get("q", 1.0) >= 0
        ax.plot(s["index"], s["E"], "o", ms=5, color=COLOR["spin"], mfc=COLOR["spin"] if up else "white")
    ax.set_xlabel("state"); ax.set_ylabel("energy")
    ax.set_title("corner states" + (f" (filled: <{charge}> > 0)" if charge else ""), fontsize=8)
    r = np.asarray(out["r"])
    for j, (s, dens) in enumerate(zip(cs[:nmap], out["corner_state_densities"][:nmap])):
        a = fig.add_subplot(gs[j % 2, 1 + j // 2])
        a.scatter(r[:, 0], r[:, 1], s=1, color="#d8d6cf")
        a.scatter(r[:, 0], r[:, 1], s=60 * np.asarray(dens) / max(np.max(dens), 1e-300), color=COLOR["spin"])
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(f"E = {s['E']:.3g}" + (f", {s['q']:+.2f}" if "q" in s else ""), fontsize=7)
    return _save(fig, folder, "finite")


def transport_plot(out, folder, charge=None):
    """Transmission T(E) (sample mean, spread shaded) and, with a charge, the part arriving in each sector."""
    fig, ax = plt.subplots(figsize=(4, 3))
    E, T, sd = (np.asarray(out[k]) for k in ("E", "T", "T_std"))
    ax.fill_between(E, T - sd, T + sd, color=COLOR["heat"], alpha=0.25, lw=0)
    ax.plot(E, T, color=INK, lw=1.2, label="total")
    for j, (v, t) in enumerate(out.get("T_by_charge", {}).items()):
        ax.plot(E, t, ["--", ":"][j % 2], color=COLOR["spin"], lw=1.2, label=f"{charge} = {v}")
    ax.set_xlabel("energy"); ax.set_ylabel("transmission")
    if "T_by_charge" in out:
        ax.legend(fontsize=7)
    return _save(fig, folder, "transport")


def andreev_plot(out, folder):
    """Normal metal - superconductor conductance G(eV) in e^2/h (2: perfect Andreev reflection of one channel)."""
    fig, ax = plt.subplots(figsize=(4, 3))
    E, G, sd = (np.asarray(out[k]) for k in ("E", "G", "G_std"))
    ax.fill_between(E, G - sd, G + sd, color=COLOR["heat"], alpha=0.25, lw=0)
    ax.plot(E, G, color=INK, lw=1.2)
    ax.axhline(2, color=MUTED, lw=0.8, ls=":")
    ax.set_xlabel("bias eV"); ax.set_ylabel(r"$dI/dV$ ($e^2/h$)")
    return _save(fig, folder, "andreev")


def josephson_plot(out, folder):
    """Josephson junction: Andreev levels +-E_n(phi) (gray; black: the level followed at fixed fermion parity, signed)
    and the current hbar I(phi) / e at every temperature (line style per temperature)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 3))
    x = np.asarray(out["phi_over_pi"]); E = np.asarray(out["E"])
    for n in range(E.shape[1]):
        a.plot(x, E[:, n], color=MUTED, lw=1.0); a.plot(x, -E[:, n], color=MUTED, lw=1.0)
    if "follow" in out:
        a.plot(x, np.asarray(out["follow"]["E"]), color=INK, lw=1.4, label="fixed parity")
        a.legend(fontsize=7, loc="upper center")
    a.axhline(0, color=MUTED, lw=0.6)
    a.set_xlabel(r"$\varphi/\pi$"); a.set_ylabel(r"BdG levels $\pm E_n$")
    styles = ["-", "--", ":", "-."]
    for j, (t, I) in enumerate(zip(out["T"], np.asarray(out["I"]))):
        b.plot(x, I, styles[j % 4], color=COLOR["spin"], label=f"T = {t:g}")
    b.axhline(0, color=MUTED, lw=0.6)
    b.set_xlabel(r"$\varphi/\pi$"); b.set_ylabel(r"$\hbar I/e$")
    b.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, folder, "josephson")


def viscosity_plot(out, folder):
    """[viscosity]: (a) collisional eta, zeta_B, eta_R vs T (when computed) or the RTA coefficients per tau;
    (b) the intrinsic Hall viscosity |eta_H| vs T; (c) the table F(z, zeta) of every channel (when asked)."""
    rows = out["rows"]
    T = np.array([r["T"] for r in rows])
    panels = 2 + ("F_table" in out)
    fig, ax = plt.subplots(1, panels, figsize=(3.4 * panels, 3))
    a = ax[0]
    coll = [(k, lab, ls) for k, lab, ls in (("eta", r"shear $\eta$", "-"), ("zeta_B", r"bulk $\zeta_B$", "--"),
                                             ("eta_R", r"rotational $\eta_R$", ":")) if k in rows[0]]
    if coll:
        for k, lab, ls in coll:
            a.semilogy(T, [abs(r[k]) for r in rows], ls, marker="o", ms=3, color=COLOR["spin"], label=lab)
        a.set_title("two-magnon collisions", fontsize=9)
    elif "rta_eta" in rows[0]:
        for k, lab, ls in (("rta_eta", r"$\eta$", "-"), ("rta_zeta_B", r"$\zeta_B$", "--"), ("rta_eta_R", r"$\eta_R$", ":")):
            v = np.array([abs(r[k]) for r in rows])
            if np.any(v > 0):
                a.semilogy(T, v, ls, marker="o", ms=3, color=COLOR["spin"], label=lab)
        a.set_title(rf"relaxation time, $\tau$ = {out['tau']:g}", fontsize=9)
    a.set_xlabel(r"$k_BT$"); a.set_ylabel(r"viscosity  ($\hbar/a^2$)"); a.legend(fontsize=7)
    a = ax[1]
    if "intrinsic_eta_H" in rows[0]:
        a.plot(T, [r["intrinsic_eta_H"] for r in rows], "-", marker="o", ms=3, color=COLOR["heat"],
               label=r"$\eta_H$ (interband Kubo)")
        a.plot(T, [r["intrinsic_eta_A"] for r in rows], "--", marker="s", ms=3, mfc="none", color=COLOR["heat"],
               label=r"$\eta^A$")
        a.axhline(0, color=MUTED, lw=0.6)
        a.legend(fontsize=7)
    a.set_xlabel(r"$k_BT$"); a.set_ylabel(r"odd viscosity  ($\hbar/a^2$)"); a.set_title("intrinsic", fontsize=9)
    if "F_table" in out:
        a = ax[2]
        tab = out["F_table"]
        zg = np.asarray(tab["zeta"])
        styles = {"2": "-", "0": "--", "4": ":", "6": ":"}
        for key, F in tab.items():
            if key == "zeta":
                continue
            l = key.split("_")[1].split("=")[1]
            a.semilogy(zg, np.abs(F), styles.get(l, "-."), color=COLOR["spin"], label=key.replace("_", " "))
        a.set_xlabel(r"$\zeta = k_BT/2S\kappa_z$"); a.set_ylabel(r"$F(z,\zeta)$"); a.legend(fontsize=6)
        a.set_title("Galerkin channels", fontsize=9)
    fig.tight_layout()
    return _save(fig, folder, "viscosity")


def bec_plot(out, folder):
    """[bec]: (a) density vs E_min - mu at every temperature (when delta is given) or the finite-grid critical density
    vs T; (b) [bec.josephson] two-mode imbalance z(t) and current I(t)."""
    jo = out.get("josephson")
    fig, ax = plt.subplots(1, 2 if jo else 1, figsize=(7 if jo else 3.6, 3))
    ax = np.atleast_1d(ax)
    a = ax[0]
    styles = ["-", "--", ":", "-."]
    if out["delta"]:
        for j, r in enumerate(out["per_T"]):
            a.semilogx(out["delta"], r["density_at_delta"], styles[j % 4], marker="o", ms=3, color=COLOR["spin"],
                       label=f"T = {r['T']:g}")
        a.set_xlabel(r"$E_{\min}-\mu$"); a.set_ylabel("magnon density"); a.legend(fontsize=7)
    else:
        a.plot([r["T"] for r in out["per_T"]], [r["critical_density"] for r in out["per_T"]], "o-", ms=3,
               color=COLOR["spin"])
        a.set_xlabel(r"$k_BT$"); a.set_ylabel(r"critical density $n_c(N)$")
    a.set_title(f"{out['dimension']} magnon gas", fontsize=9)
    if jo:
        b = ax[1]
        t = 2 * jo["K"] * np.asarray(jo["t"])
        b.plot(t, jo["z"], "-", color=COLOR["spin"], label=r"$z = (N_1-N_2)/N_T$")
        b.plot(t, np.asarray(jo["I"]) / jo["critical_current"], "--", color=COLOR["heat"], label=r"$I/I_c$")
        b.set_xlabel(r"$2Kt/\hbar$"); b.legend(fontsize=7)
        b.set_title(rf"two-mode Josephson, $\Lambda$ = {jo['Lambda']:.3g}", fontsize=9)
    fig.tight_layout()
    return _save(fig, folder, "bec")


def collisions_plot(out, folder):
    """[collisions]: golden-rule rate of every carrier state vs temperature (absorption, emission, total)."""
    fig, a = plt.subplots(figsize=(3.8, 3))
    T = np.asarray(out["T"])
    tot = np.asarray(out["rates"]["total"])
    styles = ["-", "--", ":", "-."]
    col = COLOR["spin"] if out["partner"] == "electrons" else COLOR["heat"]
    for i, k in enumerate(out["points"]):
        a.loglog(T, tot[:, i], styles[i % 4], marker="o", ms=3, color=col,
                 label=f"k = ({k[0]:.3g}, {k[1]:.3g})")
    a.set_xlabel(r"$k_BT$"); a.set_ylabel(r"$\hbar/\tau$")
    a.set_title(f"magnons + {out['partner']} ({out['vertex']})", fontsize=9); a.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, folder, "collisions")
