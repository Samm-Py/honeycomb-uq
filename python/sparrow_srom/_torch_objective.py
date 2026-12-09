"""Optional compiled analytic objective. Imported only for GPU-eligible fits.

The compiled callable owns no distribution data. All numerical quantities are
tensor arguments; only the active statistic groups specialize Python control
flow. PyTorch's disk caches are controlled by its standard environment variables.
"""
from functools import lru_cache

import numpy as np
import torch


def _analytic(x, p, grid, widths, orders, targets, scales, weights, enabled):
    loss, gx, gp = x.new_zeros(()), torch.zeros_like(x), torch.zeros_like(p)
    if enabled[0]:
        diff = (grid[:, :, None] - x.T[:, None, :]) / widths[:, None, None]
        feature = torch.special.ndtr(diff)
        error = feature @ p - targets[0]
        residual = weights[0] * error / scales[0]**2
        loss = loss + .5 * weights[0] * torch.sum((error/scales[0])**2)
        gp = gp + torch.einsum("dg,dgm->m", residual, feature)
        density = torch.exp(-.5*diff**2) / (2*torch.pi)**.5 / widths[:, None, None]
        gx = gx - torch.einsum("dg,dgm->md", residual, density) * p[:, None]
    if enabled[1]:
        feature = x.T[:, None, :]**orders[None, :, None]
        error = feature @ p - targets[1]
        residual = weights[1] * error / scales[1]**2
        loss = loss + .5 * weights[1] * torch.sum((error/scales[1])**2)
        gp = gp + torch.einsum("dq,dqm->m", residual, feature)
        derivative = orders[None, :, None] * x.T[:, None, :]**(orders[None, :, None]-1)
        gx = gx + torch.einsum("dq,dqm->md", residual, derivative) * p[:, None]
    if enabled[2]:
        # Dense symmetric residuals avoid data-dependent pair indices. Targets
        # and scales are packed on the host once; only the strict upper triangle
        # contributes to the loss, matching the NumPy objective.
        error = torch.triu(x.T @ (p[:, None]*x) - targets[2], diagonal=1)
        residual = weights[2] * error / scales[2]**2
        loss = loss + .5 * weights[2] * torch.sum((error/scales[2])**2)
        product = x @ (residual + residual.T)
        gx = gx + product * p[:, None]
        gp = gp + .5 * torch.einsum("md,md->m", x, product)
    return loss, torch.cat((gx.flatten(), gp))


# Distinct entry-point code objects give each active-statistic combination its
# own compiler specialization budget. A single entry point exhausts Torch's
# default per-frame limit after enough valid combinations/shapes in one process.
# All numerical inputs still flow through the shared analytic implementation.
_VARIANTS = {
    (False, False, False): lambda *a: _analytic(*a, enabled=(False, False, False)),
    (False, False, True): lambda *a: _analytic(*a, enabled=(False, False, True)),
    (False, True, False): lambda *a: _analytic(*a, enabled=(False, True, False)),
    (False, True, True): lambda *a: _analytic(*a, enabled=(False, True, True)),
    (True, False, False): lambda *a: _analytic(*a, enabled=(True, False, False)),
    (True, False, True): lambda *a: _analytic(*a, enabled=(True, False, True)),
    (True, True, False): lambda *a: _analytic(*a, enabled=(True, True, False)),
    (True, True, True): lambda *a: _analytic(*a, enabled=(True, True, True)),
}


@lru_cache(maxsize=8)
def _compiled_kernel(enabled):
    # Let Torch specialize the first shape, then generalize changed sizes.
    # Forcing every dimension dynamic at the first small fit can select kernels
    # that remain valid but perform poorly for later, much larger fits.
    return torch.compile(_VARIANTS[enabled], fullgraph=True, dynamic=None)


class TorchObjective:
    def __init__(self, objective, device="cuda"):
        self.objective = objective
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("objective_backend='torch-cuda' requires a CUDA-enabled "
                               "PyTorch installation and an accessible CUDA device")
        if not hasattr(torch, "compile"):
            raise RuntimeError("the compiled objective requires PyTorch with torch.compile")
        convert = lambda a: torch.tensor(np.array(a, copy=True), dtype=torch.float64,
                                         device=self.device)
        names = ("cdf", "moments", "cross")
        self.grid, self.widths = convert(objective.grid), convert(objective.widths)
        self.orders = torch.tensor(objective.orders, dtype=torch.int64, device=self.device)
        targets = np.zeros((objective.d, objective.d))
        scales = np.ones_like(targets)
        targets[objective.pairs] = objective.targets["cross"]
        scales[objective.pairs] = objective.scales["cross"]
        self.targets = tuple(convert(objective.targets[n]) for n in names[:2]) + (convert(targets),)
        self.scales = tuple(convert(objective.scales[n]) for n in names[:2]) + (convert(scales),)
        self.weights = convert([objective.weights[n] for n in names])
        self.enabled = tuple(bool(objective.weights[n]) and (n != "cross" or objective.d > 1)
                             for n in names)
        self.kernel = _compiled_kernel(self.enabled)

    def evaluate(self, z):
        # Per-call iterate storage avoids mutable shared device buffers between
        # fits. Fixed target tensors remain resident for this fit's lifetime.
        with torch.no_grad():
            iterate = torch.tensor(np.asarray(z), dtype=torch.float64, device=self.device)
            x, p = self.objective.unpack(iterate)
            value, gradient = self.kernel(x, p, self.grid, self.widths, self.orders,
                                          self.targets, self.scales, self.weights)
            return value.item(), gradient.cpu().numpy()
