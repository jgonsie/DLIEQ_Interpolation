"""
Baselines (Section 4.3). All of them work in physical units and metres.

  Spatial interpolators, from the simultaneous readings only:
    IDW              inverse distance weighting
    Kriging          ordinary kriging, with one semivariogram fitted on the training weeks
    ActiveMean       mean of the active sensors
    HeightBand       mean of the active sensors at the same height band. It is not listed
                     in the tables of the paper, but it belongs to the families of
                     comparisons over which the p-values are adjusted (e.g. the 28
                     pairs of Table 7), so it is needed to reproduce them
  Residual interpolators, which also use the training mean of every site:
    ResidualIDW, ResidualKriging
  Regression with history:
    Ridge            one ridge regression per target site
  Temporal references, which read the target site outside the gap:
    LinearTime       linear interpolation in time across the gap
    Persistence      last reading before the gap

``fit_baselines`` fits them on the training weeks and selects their hyperparameters on
the validation week. The interface predict(x, context) is that of src/evaluation.py.
"""

import time

import numpy as np
from scipy.optimize import least_squares

from src import protocol as P
from src.config import (ANISOTROPY, HEIGHT_BANDS, HISTORY, IDW_POWERS, RESIDUAL, RIDGE_ALPHAS,
                        SPATIAL, VARIOGRAM_STRIDE, WEATHER_KEYS)
from src.evaluation import validation_error


def stretch(coords, kappa):
    """Coordinates with z multiplied by kappa: anisotropic distance d_kappa."""
    return coords * np.array([1.0, 1.0, kappa])


def distances(a, b):
    """Matrix of Euclidean distances between two sets of points."""
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


# =============================================================================
# Spatial interpolators
# =============================================================================

class SpatialInterpolator:
    """
    Prediction at site j = sum_i w_ji(A) y_i. The weights only depend on the active set
    A, which is constant along a window, so they are computed once per active set.
    Subclasses define ``weights``.
    """

    def __init__(self, coords):
        self.coords = coords
        self.cache = {}

    def weights(self, active_sites):
        """(S, n_a) matrix: weights of the active sites for every site of the network."""
        raise NotImplementedError

    def predict(self, x, context):
        active, sites = context['active'], np.maximum(context['sites'], 0)
        prediction = np.empty(sites.shape)
        unique, group = np.unique(active, axis=0, return_inverse=True)
        for g, mask in enumerate(unique):
            key = mask.tobytes()
            if key not in self.cache:
                self.cache[key] = self.weights(np.where(mask)[0])
            rows = group.ravel() == g
            prediction[rows] = np.einsum('bka,ba->bk', self.cache[key][sites[rows]],
                                         x['readings'][rows])
        return prediction


class IDW(SpatialInterpolator):
    """Weights proportional to distance^(-power)."""

    def __init__(self, coords, power):
        super().__init__(coords)
        self.power = power

    def weights(self, active_sites):
        d = distances(self.coords, self.coords[active_sites])
        with np.errstate(divide='ignore'):
            w = d ** -self.power
        at_sensor = (d == 0).any(axis=1)          # exact at the active sensors
        w[at_sensor] = d[at_sensor] == 0
        return w / w.sum(axis=1, keepdims=True)


class ActiveMean(SpatialInterpolator):
    """Mean of the active sensors."""

    def weights(self, active_sites):
        return np.full((len(self.coords), len(active_sites)), 1 / len(active_sites))


class HeightBand(SpatialInterpolator):
    """Mean of the active sensors of the same height band; of all of them if none."""

    def weights(self, active_sites):
        band = np.digitize(self.coords[:, 2], HEIGHT_BANDS)
        w = (band[:, None] == band[None, active_sites]).astype(float)
        w[w.sum(axis=1) == 0] = 1.0
        return w / w.sum(axis=1, keepdims=True)


# --- Kriging -----------------------------------------------------------------

# Semivariogram models gamma(h), h > 0: nugget c0, partial sill c1 and range a.
VARIOGRAM_MODELS = {
    'exponential': lambda h, c0, c1, a: c0 + c1 * (1 - np.exp(-h / a)),
    'gaussian': lambda h, c0, c1, a: c0 + c1 * (1 - np.exp(-(h / a) ** 2)),
    'spherical': lambda h, c0, c1, a: c0 + c1 * np.where(
        h < a, 1.5 * h / a - 0.5 * (h / a) ** 3, 1.0),
    'linear': lambda h, c0, c1, a: c0 + c1 * h}


def empirical_semivariogram(Y, O, coords, steps):
    """
    Mean of (y_i - y_j)^2 / 2 over all the pairs of sensors at the same distance (rounded
    to 1 cm) and all the given time steps. Only differences at the same instant are used,
    which removes the temporal variation of the room mean. Returns the distances h,
    the semivariances and the number of pairs.
    """
    i, j = np.triu_indices(len(coords), k=1)
    h = np.round(distances(coords, coords)[i, j], 2)
    valid = O[steps][:, i] & O[steps][:, j]
    halves = np.where(valid, 0.5 * (Y[steps][:, i] - Y[steps][:, j]) ** 2, 0.0)
    unique, group = np.unique(h, return_inverse=True)
    n = np.bincount(group, weights=valid.sum(axis=0))
    total = np.bincount(group, weights=halves.sum(axis=0))
    used = n > 0
    return unique[used], total[used] / n[used], n[used]


def fit_variogram(h, gamma, n):
    """
    Weighted least squares (Cressie, 1985): minimizes sum_h n(h) (gamma(h)/model(h) - 1)^2
    for every model, and returns the best one.
    """
    fits = []
    for name, model in VARIOGRAM_MODELS.items():
        fit = least_squares(
            lambda p: np.sqrt(n) * (gamma / np.maximum(model(h, *p), 1e-12) - 1),
            x0=[0.1 * gamma.mean(), gamma.mean(), h.max() / 3],
            bounds=([0, 0, 1e-3], [np.inf, np.inf, 10 * h.max()]))
        c0, c1, a = (float(p) for p in fit.x)
        fits.append({'model': name, 'c0': c0, 'c1': c1, 'a': a,
                     'cost': float(np.sum(fit.fun ** 2))})
    return min(fits, key=lambda f: f['cost'])


class Kriging(SpatialInterpolator):
    """Ordinary kriging with a given semivariogram."""

    def __init__(self, coords, variogram):
        super().__init__(coords)
        model, p = VARIOGRAM_MODELS[variogram['model']], [variogram[k] for k in ('c0', 'c1', 'a')]
        self.gamma = lambda h: np.where(h > 0, model(h, *p), 0.0)

    def weights(self, active_sites):
        # System of size n_a + 1: the last row is the constraint sum_i w_i = 1
        sensors, n = self.coords[active_sites], len(active_sites)
        system = np.ones((n + 1, n + 1))
        system[:n, :n] = self.gamma(distances(sensors, sensors))
        system[n, n] = 0.0
        rhs = np.vstack([self.gamma(distances(sensors, self.coords)), np.ones(len(self.coords))])
        w = np.linalg.lstsq(system, rhs, rcond=None)[0][:n].T
        w[active_sites] = np.eye(n)               # exact at the active sensors
        return w


# --- Residual interpolators --------------------------------------------------

class Residual:
    """
    Interpolation of the anomalies with respect to the training mean of every site:
    u_j = mean_j + sum_i w_ji (y_i - mean_i), with the weights of `interpolator`.
    """

    def __init__(self, interpolator, site_mean):
        self.interpolator, self.site_mean = interpolator, site_mean

    def predict(self, x, context):
        active_sites = np.nonzero(context['active'])[1].reshape(x['readings'].shape)
        anomalies = dict(x, readings=x['readings'] - self.site_mean[active_sites])
        return (self.interpolator.predict(anomalies, context)
                + self.site_mean[np.maximum(context['sites'], 0)])


def training_mean(prep):
    """Mean reading of every site over the training steps; NaN if never observed."""
    Y = np.where(prep.arr_train.O[prep.var], prep.arr_train.Y[prep.var], np.nan)
    Y = Y[prep.partition.train]
    observed = np.isfinite(Y).any(axis=0)
    mean = np.full(Y.shape[1], np.nan)
    mean[observed] = np.nanmean(Y[:, observed], axis=0)
    return mean


# =============================================================================
# Ridge regression with history
# =============================================================================

RIDGE_BATCH = 4096          # samples accumulated at once in the normal equations


class Ridge:
    """
    One linear regression per target site, with the features
      * m_i * (standardized reading of site i) and m_i, for every site i, where m_i = 1
        if the site is active and 0 otherwise;
      * standardized weather (wind direction as sine and cosine);
      * calendar encoding of the networks;
      * intercept (not penalized).
    It is fitted in closed form from the normal equations, accumulated over one epoch
    of random training samples, drawn like those of the networks.
    """

    def __init__(self, prep):
        self.prep = prep
        arr, var, train = prep.arr_train, prep.var, prep.partition.train
        Y = np.where(arr.O[var], arr.Y[var], np.nan)[train]
        seen = np.isfinite(Y).any(axis=0)
        self.mean, self.std = np.zeros(arr.S), np.ones(arr.S)
        self.mean[seen] = np.nanmean(Y[:, seen], axis=0)
        self.std[seen] = np.nanstd(Y[:, seen], axis=0)
        self.weather = {key: (arr.W[key][train].mean(), arr.W[key][train].std())
                        for key in WEATHER_KEYS}

    def features(self, t, active):
        arr, cal = self.prep.arr, self.prep.cal
        readings = np.where(active, (arr.Y[self.prep.var][t] - self.mean) / self.std, 0.0)
        columns = [readings, active.astype(float)]
        for key, (mean, std) in self.weather.items():
            w = arr.W[key][t][:, None]
            if key == 'vdir':
                columns += [np.sin(np.deg2rad(w)), np.cos(np.deg2rad(w))]
            else:
                columns.append((w - mean) / std)
        for key, period in (('tod', 24), ('dayofweek', 7)):
            angle = 2 * np.pi * cal[key][t][:, None] / period
            columns += [np.sin(angle), np.cos(angle)]
        columns += [cal['nonworking'][t][:, None], np.ones((len(t), 1))]
        return np.hstack(columns)

    def normal_equations(self, seed=0):
        """X'X and X'y of every target site."""
        prep, arr = self.prep, self.prep.arr_train
        rng = np.random.default_rng(seed)
        n_features = self.features(np.array([0]), np.zeros((1, arr.S), bool)).shape[1]
        XtX, Xty = np.zeros((arr.S, n_features, n_features)), np.zeros((arr.S, n_features))
        for t, active in P.epoch_samples(prep.partition.train, arr.O[prep.var], prep.n_range,
                                         prep.cfg, rng, batch_size=RIDGE_BATCH):
            X = self.features(t, active)
            is_target = arr.O[prep.var][t] & ~active
            for s in np.where(is_target.any(axis=0))[0]:
                rows = is_target[:, s]
                XtX[s] += X[rows].T @ X[rows]
                Xty[s] += X[rows].T @ arr.Y[prep.var][t[rows], s]
        return XtX, Xty

    def solve(self, XtX, Xty, alpha):
        """Copy of the model with the coefficients for the penalty alpha."""
        penalty = alpha * np.eye(XtX.shape[1])
        penalty[-1, -1] = 0.0
        model = object.__new__(Ridge)
        model.__dict__.update(self.__dict__)
        model.beta = np.zeros_like(Xty)
        for s in np.where(XtX.any(axis=(1, 2)))[0]:
            model.beta[s] = np.linalg.solve(XtX[s] + penalty, Xty[s])
        return model

    def predict(self, x, context):
        X = self.features(context['t'], context['active'])
        return np.einsum('bf,bkf->bk', X, self.beta[np.maximum(context['sites'], 0)])


# =============================================================================
# Temporal references
# =============================================================================

class Persistence:
    """Last reading of the target site before the window."""

    def __init__(self, prep):
        self.Y = prep.arr.Y[prep.var]

    def predict(self, x, context):
        return self.Y[context['start'][:, None] - 1, np.maximum(context['sites'], 0)]


class LinearTime:
    """
    Linear interpolation between the reading of the target site before the window and
    the one that follows the last evaluated step. Since one of every five minutes is
    evaluated, the latter is taken 4 min before the end of the window.
    """

    def __init__(self, prep):
        self.Y = prep.arr.Y[prep.var]

    def predict(self, x, context):
        sites = np.maximum(context['sites'], 0)
        before, after = context['start'][:, None] - 1, context['last'][:, None] + 1
        weight = (context['t'][:, None] - before) / (after - before)
        y0, y1 = self.Y[before, sites], self.Y[after, sites]
        return y0 + weight * (y1 - y0)


# =============================================================================
# Fitting and selection of the hyperparameters
# =============================================================================

def kriging_candidates(Y, O, coords, steps):
    """One kriging model per anisotropy factor, each with its own semivariogram."""
    candidates = []
    for kappa in ANISOTROPY:
        stretched = stretch(coords, kappa)
        variogram = fit_variogram(*empirical_semivariogram(Y, O, stretched, steps))
        candidates.append(({'kappa': kappa, **variogram}, Kriging(stretched, variogram)))
    return candidates


def idw_candidates(coords):
    """One IDW model per exponent and anisotropy factor."""
    return [({'q': q, 'kappa': kappa}, IDW(stretch(coords, kappa), q))
            for q in IDW_POWERS for kappa in ANISOTROPY]


def candidates_of(name, prep):
    """List of (hyperparameters, model) from which the baseline `name` is selected."""
    arr, var = prep.arr_train, prep.var
    steps = np.where(prep.partition.train)[0][::VARIOGRAM_STRIDE]
    if name == 'IDW':
        return idw_candidates(arr.coords)
    if name == 'Kriging':
        return kriging_candidates(arr.Y[var], arr.O[var], arr.coords, steps)
    if name == 'ActiveMean':
        return [({}, ActiveMean(arr.coords))]
    if name == 'HeightBand':
        return [({}, HeightBand(arr.coords))]
    if name == 'ResidualIDW':
        mean = training_mean(prep)
        return [(p, Residual(m, mean)) for p, m in idw_candidates(arr.coords)]
    if name == 'ResidualKriging':           # semivariogram of the anomalies
        mean = training_mean(prep)
        return [(p, Residual(m, mean)) for p, m in
                kriging_candidates(arr.Y[var] - mean, arr.O[var], arr.coords, steps)]
    if name == 'Ridge':
        ridge = Ridge(prep)
        equations = ridge.normal_equations()
        return [({'alpha': alpha}, ridge.solve(*equations, alpha)) for alpha in RIDGE_ALPHAS]
    return [({}, {'LinearTime': LinearTime, 'Persistence': Persistence}[name](prep))]


def fit_baselines(prep, names=SPATIAL + RESIDUAL + HISTORY):
    """
    Fits the baselines `names` and selects, for each one, the candidate with the lowest
    CV-RMSE on the validation week. Yields (name, model, information).
    """
    for name in names:
        candidates = candidates_of(name, prep)
        start = time.perf_counter()
        errors = [validation_error(prep, model.predict) for _, model in candidates]
        elapsed = time.perf_counter() - start
        best = int(np.argmin(errors))
        params, model = candidates[best]
        yield name, model, {'params': params, 'val_cvrmse': errors[best],
                            'train_s': elapsed, 'epochs': 0}
