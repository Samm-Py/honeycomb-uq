"""Frozen pre-optimization objective for numerical and timing comparisons only."""
import numpy as np
from scipy.special import ndtr


class ReferenceObjective:
    """Vectorized residuals and exact gradients in physical support coordinates."""
    def __init__(self, distribution, size, orders, grid, widths, weights, scales=None):
        self.d, self.m = distribution.dimension, size
        self.orders = np.array(orders, dtype=int)
        self.grid, self.widths = grid, widths
        self.pairs = np.triu_indices(self.d, 1)
        self.targets = {
            "cdf": distribution.cdf(grid),
            "moments": distribution.raw_moments(orders),
            "cross": distribution.cross_moments()[self.pairs],
        }
        self.weights = dict(zip(self.targets, weights))
        self.scales = {}
        scales = {} if scales is None else scales
        if not isinstance(scales, dict) or set(scales) - set(self.targets):
            raise ValueError("statistic_scales keys must be cdf, moments, or cross")
        for name, target in self.targets.items():
            if not np.isfinite(target).all():
                raise ValueError(f"nonfinite target {name} statistics")
            scale = np.broadcast_to(np.asarray(scales.get(name, 1.), dtype=float), target.shape).copy()
            if not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("statistic scales must be finite and strictly positive")
            self.scales[name] = scale

    def unpack(self, z):
        return z[:self.m*self.d].reshape(self.m, self.d), z[self.m*self.d:]

    def features(self, x, discrete=False):
        diff = (self.grid[:, :, None] - x.T[:, None, :]) / self.widths[:, None, None]
        cdf = (diff >= 0).astype(float) if discrete else ndtr(diff)
        moments = x.T[:, None, :] ** self.orders[None, :, None]
        a, b = self.pairs
        cross = x[:, a].T * x[:, b].T
        return {"cdf": cdf, "moments": moments, "cross": cross}, diff

    def evaluate(self, z):
        x, p = self.unpack(z)
        features, diff = self.features(x)
        residual = {}
        loss = 0.
        gp = np.zeros(self.m)
        for name, feature in features.items():
            error = feature @ p - self.targets[name]
            residual[name] = self.weights[name] * error / self.scales[name]**2
            loss += 0.5 * self.weights[name] * np.sum((error/self.scales[name])**2)
            gp += np.sum((residual[name][..., None] * feature).reshape(-1, self.m), axis=0)
        density = np.exp(-0.5*diff**2) / np.sqrt(2*np.pi) / self.widths[:, None, None]
        gx = -(np.einsum("dg,dgm->md", residual["cdf"], density) * p[:, None])
        derivative = self.orders[None, :, None] * x.T[:, None, :] ** (self.orders[None, :, None]-1)
        gx += np.einsum("dq,dqm->md", residual["moments"], derivative) * p[:, None]
        for r, a, b in zip(residual["cross"], *self.pairs):
            gx[:, a] += r*p*x[:, b]
            gx[:, b] += r*p*x[:, a]
        return float(loss), np.concatenate([gx.ravel(), gp])

    def residual_summary(self, z, discrete=False):
        x, p = self.unpack(z)
        features, _ = self.features(x, discrete=discrete)
        result = {}
        for name, feature in features.items():
            error = feature @ p - self.targets[name]
            result[name] = {
                "weighted_sse": float(0.5*self.weights[name]*np.sum((error/self.scales[name])**2)),
                "max_absolute_error": float(np.max(np.abs(error))) if error.size else 0.,
            }
        return result

