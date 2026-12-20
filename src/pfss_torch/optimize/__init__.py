"""Safeguarded scalar radius fits and local linear constrained optimization."""

from dataclasses import dataclass
import math
from numbers import Integral

import torch

from ..analysis import POINTS, evaluate, point_spec
from ..controls.adjustments import degree, scalar
from ..magnetogram import Magnetogram
from ..model import RSUN_CM


@dataclass(frozen=True)
class FitStep:
    rss: float
    flux: float
    residual: float
    method: str


@dataclass(frozen=True)
class RadiusFit:
    """Scalar fit diagnostic. Flux is in Mx and residual is signed and fractional."""
    rss: float
    initial_flux: float
    flux: float
    residual: float
    iterations: int
    converged: bool
    status: str
    history: tuple[FitStep, ...]
    target_open_flux: float
    bounds: tuple[float, float]

    def plot_history(self):
        from ..visualization.sensitivity import plot_history
        return plot_history(self)


@dataclass(frozen=True, eq=False)
class Perturbation:
    """Signed local response and measured change in full unsigned flux (Mx)."""
    delta_br: torch.Tensor
    magnetogram: Magnetogram
    predicted_change: torch.Tensor
    actual_change: torch.Tensor
    flux_change: torch.Tensor
    status: str


def fit_radius(model, target_open_flux, bounds, rtol, max_iter):
    target = scalar(target_open_flux, model.rss, "target_open_flux").item()
    tol = scalar(rtol, model.rss, "rtol").item()
    if target <= 0 or not 0 < tol < 1:
        raise ValueError("Require positive target_open_flux in Mx and 0 < rtol < 1.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 0:
        raise ValueError("max_iter must be a nonnegative integer.")
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("Supply a pair of finite radius bounds.")
    lo, hi = (scalar(v, model.rss, "bound").item() for v in bounds)
    if not 1 < lo < hi:
        raise ValueError("Require 1 < lower bound < upper bound.")
    limits = (lo, hi)
    m = model.magnetogram.br.detach()
    history = []

    def evaluate_flux(r, method, derivative=False):
        with torch.set_grad_enabled(derivative):
            x = model.rss.new_tensor(r, requires_grad=derivative)
            flux = model._solver.unsigned_open_flux(m, x)*RSUN_CM**2
            slope = torch.autograd.grad(flux, x)[0].item() if derivative else None
        y = flux.item()
        if not math.isfinite(y):
            raise ValueError("Nonfinite model flux. Check bounds and precision.")
        return FitStep(x.item(), y, (y-target)/target, method), slope

    def finish(status):
        final = history[-1]
        updates = sum(step.method in ("Newton", "bisection") for step in history)
        return RadiusFit(final.rss, history[0].flux, final.flux, final.residual,
                         updates, status == "converged", status,
                         tuple(history), target, limits)

    initial = model.rss.item()
    first, slope = evaluate_flux(initial, "initial", True)
    history.append(first)
    if lo <= initial <= hi and first.residual == 0:
        return finish("converged")
    left, _ = evaluate_flux(lo, "lower bound")
    right, _ = evaluate_flux(hi, "upper bound")
    best = min((left, right), key=lambda t: abs(t.residual))
    if best.residual == 0:
        history.append(best)
        return finish("converged")
    if (left.residual > 0) == (right.residual > 0):
        history.append(best)
        return finish("unreachable")
    if abs(best.residual) <= tol:
        history.append(best)
        return finish("converged")
    if not lo <= initial <= hi:
        first, slope = evaluate_flux((lo+hi)/2, "midpoint", True)
        history.append(first)
    current = first
    for _ in range(max_iter):
        if abs(current.residual) <= tol:
            break
        if (current.residual > 0) == (left.residual > 0):
            lo = current.rss
        else:
            hi = current.rss
        nxt = current.rss - (current.flux-target)/slope if slope and math.isfinite(slope) else math.nan
        method = "Newton"
        if not lo < nxt < hi or model.rss.new_tensor(nxt).item() == current.rss:
            nxt, method = (lo+hi)/2, "bisection"
        current, slope = evaluate_flux(nxt, method, True)
        history.append(current)
    return finish("converged" if abs(current.residual) <= tol else "max_iter")


@torch.no_grad()
def constrained_perturbation(model, observable, constraint, radius, latitude, longitude,
                             amplitude, basis, lmax, threshold):
    if constraint != "open_flux" or observable not in POINTS:
        raise ValueError("Use a named point observable with constraint='open_flux'.")
    if basis not in ("pixels", "harmonics"):
        raise ValueError("basis must be 'pixels' or 'harmonics'.")
    mag = model.magnetogram
    amp = scalar(amplitude, mag.br, "amplitude")
    point = point_spec(model, observable, radius, latitude, longitude)
    if basis == "harmonics":
        lmax = degree(lmax, mag.shape)
    local = model.sensitivity(observable, wrt="magnetogram", threshold=threshold, **point)
    flux = model.sensitivity("open_flux", wrt="magnetogram")
    k, g = local.magnetogram, flux.magnetogram
    # Rescale before products because squared Mx gradients can overflow float32.
    g = g/g.abs().max().clamp_min(torch.finfo(g.dtype).tiny)
    # Gradients are covectors. In coordinates sqrt(W) dM, the physical
    # metric is Euclidean and the corresponding gradient is g/sqrt(W).
    root = None
    if mag.latitude_grid == "linear":
        w = mag.cell_area
        root = (w/w.mean()).sqrt()
        k, g = k/root, g/root
    if basis == "harmonics":
        # Orthogonal projection in physical pixel space. Unit-RMS sampled modes
        # need not be mutually orthogonal on a discrete grid.
        B = mag._controls(lmax).basis.flatten(1).T
        if root is not None:
            B = B*root.expand_as(k).reshape(-1, 1)
        Q = torch.linalg.qr(B, mode="reduced").Q
        k, g = (Q @ (Q.T @ torch.stack([k.flatten(), g.flatten()], 1))).T.reshape(2, *mag.shape)

    def degenerate(status):
        zero = mag.br.new_zeros(())
        return Perturbation(torch.zeros_like(mag.br), mag._with_field(mag.br.detach()),
                            zero, zero, zero, status)

    eps = 64*torch.finfo(k.dtype).eps
    if g.abs().max() <= eps:
        return degenerate("degenerate_constraint")
    g = g/g.norm()
    q = k - (k*g).sum()*g
    if root is not None:
        q = q-root*(q*root).mean()
    else:
        q = q-q.mean()
    if q.norm() <= eps*local.magnetogram.norm():
        return degenerate("degenerate_objective")
    delta = amp*(q / q.square().mean().sqrt())
    if root is not None:
        delta = delta/root
    updated = mag._with_field(mag.br+delta, f"Constrained {observable} {basis} {amp.item():g} G RMS")
    trial = model._at(updated, model.rss)
    value, _ = evaluate(trial, observable, point, threshold)
    return Perturbation(delta, updated, (local.magnetogram*delta).sum(),
                        value-local.value, trial.open_flux()-flux.value, "ok")
