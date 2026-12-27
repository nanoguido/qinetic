"""
Parameter fitting: invert measured magnon dispersions (inelastic neutron scattering, omega(k) along a path) and
thermal Hall data kappa_xy(T) into the parameters of an input file (exchange J, DMI D, anisotropy K, field B, ...).

    fit = fit_parameters(cfg, {"J": "interaction.0.J", "D": "interaction.1.D", "K": "anisotropy.K", "B": "field.Bz"},
                         [Dispersion(k, omega, sigma), HallCurve(T, kappa_xy, sigma, N=48)], x0)

Each parameter is a dotted path into the TOML dictionary (integer list indices, as [pump] vary).  The model is rebuilt
from the input for every trial point (linear spin-wave theory of the package), and scipy.optimize.least_squares
minimizes the weighted residuals r_i = (model_i - data_i) / sigma_i of all data sets together.

Uncertainties (the standard Gauss-Newton estimate, e.g. Press et al., Numerical Recipes, Sec. 15.5):
    Cov = s^2 (J^T J)^-1,    J_ij = d r_i / d p_j at the optimum,
with s^2 = chi^2 / (m - p) (the default: the scatter of the data sets the error bars, as scipy's curve_fit) or s^2 = 1
when the sigmas are absolute measurement errors (absolute_sigma=True).  The correlation matrix flags combinations
the data cannot separate (|corr| -> 1; e.g. a uniform easy-axis anisotropy and a field along the moments of a
ferromagnet shift every magnon by the same constant and cannot be told apart by omega(k) or kappa_xy).

Data:
  Dispersion(k, omega, sigma=1, band=None, unresolved=0): k (M, 2) Cartesian, in the lattice unit of the input; omega
      (M,) with band indices band (M,) (0 = lowest positive band), or (M, n_b) for the lowest n_b bands at every k.
      unresolved = n > 0: each omega is the centre of a peak that contains the lowest n bands unresolved (equal
      weights): the model value is their mean (e.g. the two magnon branches of a collinear antiferromagnet seen by
      unpolarized neutrons, split by a Dzyaloshinskii-Moriya interaction below the resolution).
  unresolved_splitting_bound(...): the largest splitting of such a doublet that the measured peak width allows
      (moment matching of two Gaussians of the resolution width: W^2 = W_res^2 + 2 ln2 delta^2).
  HallCurve(T, kappa, sigma=1, N=48, shift=None): kappa_xy per unit area (k_B^2/hbar per area of the length unit),
      the Matsumoto-Murakami band formula (engines.kinetic.linear_MM) on an N x N grid.
"""
import copy
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from ..engines.diagonalize import colpa_grid
from ..engines import kinetic as KI


# ------------------------------------------------------------------ data sets
@dataclass
class Dispersion:
    k: np.ndarray
    omega: np.ndarray
    sigma: object = 1.0
    band: Optional[np.ndarray] = None
    unresolved: int = 0

    def predict(self, model):
        w = magnon_frequencies(model, self.k)                  # (M, n_bands) ascending
        om = np.asarray(self.omega, float)
        if self.unresolved:
            return np.mean(w[:, :int(self.unresolved)], axis=-1)
        if self.band is not None:
            return w[np.arange(len(w)), np.asarray(self.band, int)]
        return w[:, :om.shape[1]] if om.ndim == 2 else w[:, 0]


@dataclass
class HallCurve:
    T: np.ndarray
    kappa: np.ndarray
    sigma: object = 1.0
    N: int = 48
    shift: Optional[float] = None

    def predict(self, model):
        from ..inputs.config import grid_shift
        g = KI.QKTGrid(model, N=self.N, shift=grid_shift(model) if self.shift is None else self.shift)
        return np.array([KI.linear_MM(g, float(T))[0] for T in np.atleast_1d(self.T)])

    @property
    def omega(self):                                          # the measured values, as Dispersion
        return self.kappa


# ------------------------------------------------------------------ model helpers
def magnon_frequencies(model, k):
    """Magnon (boson) frequencies at the Cartesian points k (M, 2), ascending: shape (M, n_bands).
    Metric 1: the eigenvalues of H(k).  BdG basis (a_k, a^dag_-k): the positive para-unitary eigenvalues.  Reduced
    basis of a collinear antiferromagnet (a_k, b^dag_-k): the positive eigenvalues of eta H(k) (modes at k) and the
    absolute values of the negative ones of eta H(-k) (b modes, which the basis holds at -k)."""
    k = np.atleast_2d(np.asarray(k, float))
    H = model.H(k)
    eta = np.diag(np.asarray(model.species.metric, float))
    if np.allclose(eta, 1.0):
        return np.linalg.eigvalsh(H)
    L, _, _ = colpa_grid(H, eta)
    npos = int(np.sum(eta > 0))
    if model.bdg:
        return np.sort(L[..., :npos], axis=-1)
    Lm, _, _ = colpa_grid(model.H(-k), eta)
    return np.sort(np.concatenate([L[..., :npos], -Lm[..., npos:]], -1), axis=-1)


def set_path(cfg, path, value):
    """cfg[a][b]...[z] = value for a dotted path ('interaction.0.J', 'field.Bz'); the key must exist."""
    keys = [int(k) if k.lstrip("-").isdigit() else k for k in path.split(".")]
    node = cfg
    try:
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]]
    except (KeyError, IndexError, TypeError):
        raise KeyError(f"fit: path {path!r} does not exist in the input")
    node[keys[-1]] = float(value)


def get_path(cfg, path):
    node = cfg
    for k in path.split("."):
        node = node[int(k) if k.lstrip("-").isdigit() else k]
    return node


def model_with(cfg, params, values):
    """The model of cfg with the parameters (name -> path) set to values (same order)."""
    from ..inputs import config as C
    c = copy.deepcopy(cfg)
    for path, v in zip(params.values(), values):
        set_path(c, path, v)
    return C.model_from_config(c)


# ------------------------------------------------------------------ the fit
def residuals(cfg, params, data, values):
    model = model_with(cfg, params, values)
    out = []
    for d in data:
        pred = d.predict(model)
        out.append(((pred - np.asarray(d.omega, float)) / np.asarray(d.sigma, float)).ravel())
    return np.concatenate(out)


def fit_parameters(cfg, params, data, x0=None, absolute_sigma=False, bounds=(-np.inf, np.inf), **kw):
    """
    Least-squares fit of the parameters params = {name: dotted path} of the input cfg to the data sets.
    x0: starting values (default: those of cfg).  kw: passed to scipy.optimize.least_squares (e.g. x_scale, diff_step).
    Returns dict(values, stderr, covariance, correlation, chi2, dof, chi2_red, residuals, success, message, names).
    """
    names = list(params)
    x0 = np.array([get_path(cfg, params[n]) for n in names] if x0 is None else x0, float)
    data = list(data)
    f = lambda x: residuals(cfg, params, data, x)
    kw.setdefault("x_scale", "jac")
    res = least_squares(f, x0, bounds=bounds, **kw)
    out = uncertainties(res.jac, res.fun, absolute_sigma)
    out.update(values=res.x, names=names, residuals=res.fun, success=bool(res.success), message=res.message,
               nfev=int(res.nfev))
    out["table"] = {n: (float(v), float(s)) for n, v, s in zip(names, res.x, out["stderr"])}
    return out


def uncertainties(jac, fun, absolute_sigma=False):
    """Gauss-Newton covariance from the Jacobian of the weighted residuals (module docstring)."""
    J = np.asarray(jac, float)
    m, p = J.shape
    chi2 = float(np.sum(np.asarray(fun) ** 2))
    dof = max(m - p, 1)
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    tiny = s <= 1e-12 * (s[0] if len(s) else 0.0)            # exactly flat directions of chi^2
    cov = (Vt[~tiny].T / s[~tiny] ** 2) @ Vt[~tiny]
    null = np.any(np.abs(Vt[tiny]) > 1e-8, axis=0) if np.any(tiny) else np.zeros(p, bool)
    cov[null, :] = np.inf; cov[:, null] = np.inf                # unidentifiable: infinite variance
    scale = 1.0 if absolute_sigma else chi2 / dof
    cov = cov * scale
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.sqrt(np.diag(cov))
        corr = cov / np.outer(err, err)
    return dict(covariance=cov, stderr=err, correlation=corr, chi2=chi2, dof=dof, chi2_red=chi2 / dof,
                singular_values=s, unidentifiable=null)


def synthetic(data_like, model, noise=0.0, seed=0, relative=False):
    """Synthetic data from a known model: the predictions of each data set plus Gaussian noise (absolute, or relative
    to |value| with relative=True); returns new data sets whose sigma is the noise level (at least 1e-12)."""
    rng = np.random.default_rng(seed)
    out = []
    for d in data_like:
        y = d.predict(model)
        s = noise * np.abs(y) if relative else noise * np.ones_like(y)
        y = y + rng.normal(size=y.shape) * s
        s = np.maximum(s, 1e-12) if noise else np.ones_like(y)
        if isinstance(d, HallCurve):
            out.append(HallCurve(d.T, y, s, d.N, d.shift))
        else:
            out.append(Dispersion(d.k, y, s, d.band, d.unresolved))
    return out


def unresolved_splitting_bound(width, width_err, resolution, resolution_err, z=1.645):
    """
    Upper bound on the splitting delta of an unresolved doublet (two Gaussians of equal weight, each of the
    resolution width) from the full width W of a single Gaussian fitted to the peak.  Moment matching gives
        W^2 = W_res^2 + 2 ln2 delta^2,
    (variance sigma_res^2 + delta^2 / 4, FWHM = 2 sqrt(2 ln2) sigma).  W (array of independent measurements, combined
    by inverse-variance weighting) and W_res with Gaussian errors; the bound is the one-sided z-sigma limit of
    W^2 - W_res^2 (z = 1.645: 95 %), clipped at zero.  Returns dict(delta_max, excess (W^2 - W_res^2), excess_err,
    width_mean, width_mean_err).
    """
    W = np.atleast_1d(np.asarray(width, float)); dW = np.atleast_1d(np.asarray(width_err, float))
    wts = 1.0 / dW ** 2
    Wm = float(np.sum(wts * W) / np.sum(wts)); dWm = float(1.0 / np.sqrt(np.sum(wts)))
    ex = Wm ** 2 - resolution ** 2
    dex = float(np.hypot(2 * Wm * dWm, 2 * resolution * resolution_err))
    upper = max(ex + z * dex, 0.0)
    return dict(delta_max=float(np.sqrt(upper / (2 * np.log(2)))), excess=float(ex), excess_err=dex,
                width_mean=Wm, width_mean_err=dWm)
