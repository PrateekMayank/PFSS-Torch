"""First-order diagnostics for one scalar and one PFSS state."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch

from ..controls.adjustments import degree, scalar

POINTS = ("br", "btheta", "bphi", "bmag", "bphi_normalized")


@dataclass(frozen=True, eq=False)
class Sensitivity:
    """Detached derivatives with respect to the current G map, radius or modes."""
    value: torch.Tensor
    magnetogram: torch.Tensor | None
    rss: torch.Tensor | None
    harmonics: Mapping | None
    units: Mapping
    reference: Mapping

    def summary(self):
        r = self.reference
        lines = [f"{r['observable']} = {self.value.item():.7g} {self.units['value']} "
                 f"at rss={r['rss']:g} R_sun"]
        if self.rss is not None:
            lines.append(f"Radius derivative {self.rss.item():+.7g} {self.units['rss']}")
        if self.magnetogram is not None:
            g = self.magnetogram
            lines.append(f"Pixel derivatives [{g.min().item():+.5g}, {g.max().item():+.5g}] "
                         f"{self.units['magnetogram']}")
        if self.harmonics is not None:
            key = max(self.harmonics, key=lambda name: abs(self.harmonics[name].item()))
            lines.append(f"Largest of {len(self.harmonics)} modes by magnitude, "
                         f"{key} = {self.harmonics[key].item():+.5g} {self.units['harmonics']}")
        return "\n".join(lines)

    def plot(self, kind=None, ax=None):
        """Draw the pixel gradient or signed harmonic derivatives."""
        from ..visualization.sensitivity import plot_sensitivity
        return plot_sensitivity(self, kind, ax)


def evaluate(model, observable, point, threshold):
    if callable(observable):
        return observable(model.solve()), "user-defined"
    if observable == "open_flux":
        return model.open_flux(), "Mx"
    sample = model.solve().sample(**point)
    if observable == "bphi_normalized":
        if sample.bmag <= threshold:
            raise ValueError("Field too weak for a direction at this point and threshold.")
        return sample.bphi/sample.bmag, "1"
    return getattr(sample, observable), "G"


def point_spec(model, observable, radius, latitude, longitude):
    coords = dict(radius=radius, latitude=latitude, longitude=longitude)
    if callable(observable) or observable == "open_flux":
        if any(v is not None for v in coords.values()):
            raise ValueError("Only named point observables accept point coordinates.")
        return {}
    if observable not in POINTS:
        raise ValueError(f"Use open_flux, a point observable {POINTS} or a scalar callable.")
    if any(v is None for v in coords.values()):
        raise ValueError("Specify radius, latitude and longitude for a point observable.")
    return {k: scalar(v, model.rss, k).item() for k, v in coords.items()}


@torch.enable_grad()
def sensitivity(model, observable, wrt, radius, latitude, longitude, lmax, threshold):
    names = (wrt,) if isinstance(wrt, str) else wrt
    if (not isinstance(names, tuple) or not names or
            any(k not in ("magnetogram", "rss", "harmonics") for k in names)
            or len(set(names)) != len(names)):
        raise ValueError("wrt must name unique choices from magnetogram, rss and harmonics.")
    threshold = scalar(threshold, model.rss, "threshold", nonnegative=True).item()
    point = point_spec(model, observable, radius, latitude, longitude)
    mag = model.magnetogram
    if "harmonics" in names:
        lmax = degree(lmax, mag.shape)
    # Independent leaf inputs isolate this diagnostic from any caller-owned graph.
    m = mag.br.detach().requires_grad_()
    r = model.rss.detach().requires_grad_()
    trial = model._at(mag._with_field(m), r)
    value, unit = evaluate(trial, observable, point, threshold)
    if (not isinstance(value, torch.Tensor) or value.ndim != 0 or
            not value.is_floating_point() or not value.requires_grad or not value.isfinite()):
        raise ValueError("Return one finite real scalar tensor connected to the model.")
    g, dr = torch.autograd.grad(value, (m, r), allow_unused=True)
    if g is None and dr is None:
        raise ValueError("The returned scalar is disconnected from the model.")
    if g is None:
        g = torch.zeros_like(m)
    if dr is None:
        dr = torch.zeros_like(r)
    if not g.isfinite().all() or not dr.isfinite():
        raise ValueError("Nonfinite derivative. Check the observable and reference state.")
    harmonics = None
    if "harmonics" in names:
        controls = mag._controls(lmax)
        slopes = (controls.basis*g).sum((-1, -2))
        harmonics = MappingProxyType(dict(zip(controls.names, slopes.unbind())))
    label = getattr(observable, "__name__", "custom") if callable(observable) else observable
    ref = dict(observable=label, shape=mag.shape, latitude_grid=mag.latitude_grid, lon0=mag.lon0, frame=mag.frame,
               rotation=mag.rotation, obstime=mag.obstime, rss=r.item(), nr=model.nr,
               threshold=threshold, lmax=lmax if harmonics else None, **point)
    units = dict(value=unit)
    for key in names:
        units[key] = unit + ("/R_sun" if key == "rss" else "/G")
    return Sensitivity(value.detach(), g.detach() if "magnetogram" in names else None,
                       dr.detach() if "rss" in names else None, harmonics,
                       MappingProxyType(units), MappingProxyType(ref))
