"""
Re-analysis of the extraction of sigma_m, lambda_m and g_s from nonlocal magnon spin transport data (tutorial 71).

Data: the first-harmonic nonlocal resistance R_nl^1w(d) of L. J. Cornelissen, J. Shan and B. J. van Wees, PRB 94,
180402(R) (2016) (arXiv:1607.01506), 210 nm YIG on GGG, Pt strips w = 300 nm, t = 10 nm, L = 100 um, B = 10 mT
(read off the vector figures of the arXiv source, read_points; the files are flagged as read off).  The authors fit
the distance dependence with sigma_m as the only free parameter of a 2D drift-diffusion finite-element model
(L. J. Cornelissen, K. J. H. Peters, G. E. W. Bauer, R. A. Duine and B. J. van Wees, PRB 94, 014412 (2016)), with
lambda_m from the 1D fit R = (A / lambda) exp(d / lambda) / (1 - exp(2 d / lambda)) and g_s fixed,
g_s(T) = 1.5e13 S/m^2 (T / 293 K)^1.5 (from SMR); fit on log10 R (their footnotes).

Here sigma_m, lambda_m and g_s are fitted jointly, on log10 R as the authors, with weights
    s_i^2 = (log10 error bar)^2 + s_read^2 + s_model^2     (s_read: read-off uncertainty, s_model: optional floor),
and the covariance of the fitted (log10 sigma_m, log10 lambda_m, log10 g_s) from the Jacobian, scaled by the reduced
chi^2 when it exceeds 1 (the scatter of the data then sets the errors).  Confidence regions in (sigma_m, g_s):
Delta chi^2 (profile over lambda_m or lambda_m fixed) on a grid, with the scaled chi^2.  Signal models
(experiments.nonlocal_pt and two_contact below):
  'fem'          lateral_nonlocal: the authors' model (2D drift diffusion, absorbing Pt contacts, film thickness),
  'invasive'     two_contact with the drift-diffusion plane-source profile (thin film, absorbing contacts),
  'noninvasive'  nonlocal_noninvasive(model='diffusion'): the detector does not absorb.  With g_s ~ 1e13 S/m^2 the
                 Pt strips absorb almost every magnon reaching them (G_c (w / t_film) lambda / 2 sigma_m ~ 200 at 293 K),
                 so this model overestimates the signal ~100x and is not used for the fits,
  'spacetime'    two_contact with the exact space-time profile of a theory medium (SpaceTimeKernel of a
                 SpaceTimeTransport, e.g. YIGMagnons.spacetime), rescaled to the trial sigma_m: G_th(x) sigma_ref / sigma_m
                 (the shape of the theory profile; its lambda is the theory one, so only sigma_m and g_s are free).
Pt: experiments.nonlocal_pt.PtContact (CPBDW Table II: sigma_e = 2e6 S/m, theta = 0.11, lambda_s = 1.5 nm), constant
in T (the authors use the measured sigma_e(T), not given in the paper).
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
import csv
import math
import os

import numpy as np
from scipy.optimize import least_squares

from . import nonlocal_pt as NL

__all__ = ["NonlocalData", "read_points", "csw2016_contact", "gs_smr", "signal", "fit", "FitResult", "chi2_grid",
           "SpaceTimeKernel", "two_contact", "diffusion_green", "CSW2016_FILM", "confidence_ellipse"]

CSW2016_FILM = 210e-9                    # m


def gs_smr(T, g293=1.5e13):
    """The g_s(T) of the authors' extraction: 1.5e13 S/m^2 (T / 293 K)^1.5."""
    return g293 * (T / 293.0) ** 1.5


def csw2016_contact(g_s, **kw):
    """PtContact of the 2016 devices: width 300 nm, thickness 10 nm, length 100 um (CPBDW Pt constants)."""
    return NL.PtContact(width=300e-9, thickness=10e-9, length=100e-6, g_s=g_s, **kw)


@dataclass
class NonlocalData:
    """R_nl(d) at one temperature: d (m), R (Ohm), s_log (one-standard-error of log10 R from the error bars)."""
    T: float
    d: np.ndarray
    R: np.ndarray
    s_log: np.ndarray
    source: str = ""


def read_points(path, s_read=0.02):
    """{T: NonlocalData} from a read-off CSV (columns T_K, d_um, ..., R_ohm, R_lo_ohm, R_hi_ohm; '#' comments).
    s_log = the larger log10 half-length of the drawn bar (0 when hidden behind the marker)."""
    rows = []
    with open(path) as f:
        lines = [l for l in f if not l.startswith("#")]
    for r in csv.DictReader(lines):
        rows.append(r)
    out = {}
    for T in sorted({float(r["T_K"]) for r in rows}):
        sel = [r for r in rows if float(r["T_K"]) == T]
        d = np.array([float(r["d_um"]) for r in sel]) * 1e-6
        R = np.array([float(r["R_ohm"]) for r in sel])
        lo = np.array([float(r["R_lo_ohm"]) for r in sel])
        hi = np.array([float(r["R_hi_ohm"]) for r in sel])
        with np.errstate(divide="ignore", invalid="ignore"):
            up = np.log10(np.maximum(hi, R)) - np.log10(R)
            dn = np.log10(R) - np.log10(np.clip(lo, 1e-300, R))
        s = np.where(np.isfinite(dn), np.maximum(up, dn), 1.0)     # larger side (one side may hide behind the marker)
        out[T] = NonlocalData(T=T, d=d, R=R, s_log=s, source=os.path.basename(path))
    return out


@dataclass
class SpaceTimeKernel:
    """The plane-source profile G_th(x) (V per A/m^2) of a theory medium (a SpaceTimeTransport) for the 'spacetime'
    signal model, rescaled to a trial conductivity: G(x; sigma_m) = G_th(x) sigma_ref / sigma_m (the shape of the
    theory profile, its amplitude free).  sigma_ref: the drift-diffusion sigma_m of the same model (e.g.
    YIGMagnons.coefficients(T).sigma_m), so that G ~ lambda exp(-x / lambda) / (2 sigma_m) far from the source.
    Profiles are computed once per set of distances and cached."""
    transport: object
    sigma_ref: float
    _cache: dict = field(default_factory=dict, repr=False)

    def profile(self, x):
        x = np.atleast_1d(np.abs(np.asarray(x, float)))
        key = tuple(np.round(x * 1e12).astype(np.int64))
        if key not in self._cache:
            self._cache[key] = np.asarray(self.transport.green(x), float)
        return self._cache[key]

    def green(self, x, sigma_m=None):
        return self.profile(x) * (1.0 if sigma_m is None else self.sigma_ref / sigma_m)


def diffusion_green(sigma_m, lambda_m):
    """Drift-diffusion plane-source profile lambda exp(-|x| / lambda) / (2 sigma_m) (V per A/m^2)."""
    return lambda x: lambda_m * np.exp(-np.abs(np.asarray(x, float)) / lambda_m) / (2 * sigma_m)


def two_contact(injector, detector, green, d, film, current=100e-6, projection=1.0):
    """
    Electrical (1 omega) nonlocal signal of two absorbing Pt strips on a thin film (film << lambda_m), for any
    plane-source profile green(x) of the medium (linear superposition of plane sources and sinks; the invasive
    generalization of nonlocal_pt.nonlocal_noninvasive).  With geo = w / t_film, G0 = green(0), Gd = green(d) and
    contact conductances G_i, G_d (Pt in series with g_s):
        mu(0) = geo (G0 J_i - Gd J_d),  mu(d) = geo (Gd J_i - G0 J_d),  J_i = G_i (mu_src - mu(0)),  J_d = G_d mu(d)
    =>  J_d = a J_i,  a = G_d geo Gd / (1 + G_d geo G0),  J_i = G_i mu_src / (1 + G_i geo (G0 - a Gd)).
    Transparent limit (G geo G0 >> 1): R ~ Gd / (G0^2 - Gd^2), proportional to sigma_m and independent of g_s;
    opaque limit: R ~ G_i G_d Gd, i.e. g_s^2 / sigma_m.  Returns dict(d, V, R, J_inj, J_det).
    """
    d = np.atleast_1d(np.asarray(d, float))
    geo = injector.width / film
    Gi, Gdc = injector.contact_conductance(), detector.contact_conductance()
    G0 = float(np.ravel(green(np.array([0.0])))[0])
    Gd = np.asarray(green(d), float)
    a = Gdc * geo * Gd / (1 + Gdc * geo * G0)
    mu_src = projection * injector.accumulation(injector.current_density(current))
    J_i = Gi * mu_src / (1 + Gi * geo * (G0 - a * Gd))
    J_d = a * J_i
    E = projection * np.array([detector.detection_field(j) for j in J_d])
    V = E * detector.length
    return dict(d=d, V=V, R=V / current, J_inj=J_i, J_det=J_d)


def signal(d, sigma_m, lambda_m, g_s, T, model="fem", film=CSW2016_FILM, transport=None, nz=8, contact=None):
    """R_nl = V / I (Ohm) at distances d (m) for one parameter set.  model 'fem' (lateral_nonlocal, electrical: the
    authors' model), 'invasive' (two_contact with the drift-diffusion profile), 'noninvasive' (nonlocal_pt closed form,
    detector not absorbing), 'spacetime' (two_contact with the theory profile of a SpaceTimeKernel `transport`
    rescaled to sigma_m; lambda_m unused)."""
    pt = contact(g_s) if contact is not None else csw2016_contact(g_s)
    d = np.atleast_1d(np.asarray(d, float))
    if model == "fem":
        ch = NL.MagnonChannel(sigma_m=sigma_m, lambda_m=lambda_m, T=T)
        return np.array([NL.lateral_nonlocal(pt, pt, ch, x, film, nz=nz).R for x in d])
    if model == "invasive":
        return two_contact(pt, pt, diffusion_green(sigma_m, lambda_m), d, film)["R"]
    if model == "noninvasive":
        ch = NL.MagnonChannel(sigma_m=sigma_m, lambda_m=lambda_m, T=T)
        return np.asarray(NL.nonlocal_noninvasive(pt, pt, ch, d, film, model="diffusion")["R"], float)
    if model == "spacetime":
        return two_contact(pt, pt, lambda x: transport.green(x, sigma_m), d, film)["R"]
    raise ValueError("model: 'fem', 'invasive', 'noninvasive' or 'spacetime'")


@dataclass
class FitResult:
    T: float
    model: str
    params: dict              # best values (SI): sigma_m, lambda_m, g_s (fixed ones included)
    free: tuple
    cov_log: np.ndarray       # covariance of log10 of the free parameters (scaled by max(1, chi2_red))
    chi2: float
    dof: int
    residuals: np.ndarray     # (log10 R_model - log10 R) / s
    cond: float = float("nan")   # condition number of J^T J (huge: a direction the data do not constrain;
                                 # the Jacobian covariance is then meaningless, use chi2_grid)

    @property
    def chi2_red(self):
        return self.chi2 / max(self.dof, 1)

    def err_log(self, name):
        i = self.free.index(name)
        return float(math.sqrt(self.cov_log[i, i]))

    def corr(self, a, b):
        i, j = self.free.index(a), self.free.index(b)
        return float(self.cov_log[i, j] / math.sqrt(self.cov_log[i, i] * self.cov_log[j, j]))


def _weights(data, s_read, s_model):
    return np.sqrt(data.s_log ** 2 + s_read ** 2 + s_model ** 2)


def fit(data, free=("sigma_m", "lambda_m", "g_s"), fixed=None, start=None, model="fem", s_read=0.02, s_model=0.0,
        transport=None, film=CSW2016_FILM, nz=8, bounds_log=None):
    """Least-squares fit of log10 R_nl (module text).  free: names among sigma_m, lambda_m, g_s; fixed: values of the
    others (defaults: lambda_m 9.6 um, g_s = gs_smr(T)); start: initial values.  Returns FitResult."""
    T = data.T
    par = dict(sigma_m=5e5, lambda_m=9.6e-6, g_s=gs_smr(T))
    par.update(start or {})
    par.update(fixed or {})
    free = tuple(free)
    w = _weights(data, s_read, s_model)
    y = np.log10(data.R)
    bl = bounds_log or dict(sigma_m=(2.0, 11.0), lambda_m=(-7.0, -3.5), g_s=(9.0, 16.0))

    def model_of(u):
        p = dict(par)
        for n, v in zip(free, u):
            p[n] = 10 ** v
        return p

    def res(u):
        p = model_of(u)
        Rm = signal(data.d, p["sigma_m"], p["lambda_m"], p["g_s"], T, model=model, film=film, transport=transport,
                    nz=nz)
        return (np.log10(np.maximum(np.abs(Rm), 1e-300)) - y) / w

    u0 = np.array([math.log10(par[n]) for n in free])
    lo = np.array([bl[n][0] for n in free])
    hi = np.array([bl[n][1] for n in free])
    u0 = np.clip(u0, lo + 1e-6, hi - 1e-6)
    sol = least_squares(res, u0, bounds=(lo, hi), x_scale=1.0, diff_step=1e-3, xtol=1e-10, ftol=1e-10)
    r = sol.fun
    chi2 = float(np.sum(r ** 2))
    dof = len(y) - len(free)
    J = sol.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((len(free), len(free)), np.nan)
    cov = cov * max(1.0, chi2 / max(dof, 1))
    return FitResult(T=T, model=model, params=model_of(sol.x), free=free, cov_log=cov, chi2=chi2, dof=dof,
                     residuals=r, cond=float(np.linalg.cond(J.T @ J)))


def _chi2_point(args):
    data, s, g, lam, model, s_read, s_model, transport, film, nz, profile = args
    if profile:
        f = fit(data, free=("lambda_m",), fixed=dict(sigma_m=s, g_s=g), start=dict(lambda_m=lam), model=model,
                s_read=s_read, s_model=s_model, transport=transport, film=film, nz=nz)
        return f.chi2
    Rm = signal(data.d, s, lam, g, data.T, model=model, film=film, transport=transport, nz=nz)
    r = (np.log10(np.maximum(np.abs(Rm), 1e-300)) - np.log10(data.R)) / _weights(data, s_read, s_model)
    return float(np.sum(r ** 2))


def chi2_grid(data, sigmas, gss, lambda_m, model="fem", s_read=0.02, s_model=0.0, transport=None, film=CSW2016_FILM,
              nz=8, profile=False, workers=None):
    """chi^2 on the grid sigma_m x g_s (array (n_sigma, n_gs)); lambda_m fixed (profile=False) or re-fitted at each
    point (profile=True).  workers: processes (None: serial)."""
    jobs = [(data, s, g, lambda_m, model, s_read, s_model, transport, film, nz, profile) for s in sigmas for g in gss]
    if workers and workers > 1 and model != "spacetime":
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(_chi2_point, jobs, chunksize=max(1, len(jobs) // (4 * workers))))
    else:
        vals = [_chi2_point(j) for j in jobs]
    return np.array(vals).reshape(len(sigmas), len(gss))


def confidence_ellipse(res, a="sigma_m", b="g_s", level=2.30, n=120):
    """Points (n, 2) in SI of the Gaussian confidence ellipse of the fitted log10 parameters a, b (Delta chi^2 =
    level: 2.30 = 68 % for two parameters)."""
    i, j = res.free.index(a), res.free.index(b)
    C = res.cov_log[np.ix_([i, j], [i, j])]
    vals, vecs = np.linalg.eigh(C)
    t = np.linspace(0, 2 * math.pi, n)
    circ = np.stack([np.cos(t), np.sin(t)])
    pts = (vecs @ (np.sqrt(np.maximum(vals, 0) * level)[:, None] * circ)).T
    c = np.array([math.log10(res.params[a]), math.log10(res.params[b])])
    return 10 ** (pts + c)
