"""Potential fields with a prescribed equipotential boundary. Radii in solar radii."""
from dataclasses import dataclass
from numbers import Integral

import torch

from .core import Field
from .grid import area_mean
from .harmonic_surface import HarmonicSurface
from .magnetogram import Magnetogram
from .model import Model, RSUN_CM
from .solution import _coordinate


@dataclass(frozen=True, eq=False)
class SurfaceSolution:
    """Cell-centered boundary diagnostics and a nodal volume on local radial grids.

    radius and mean_radius are in solar radii, br and bn in G. flux_density
    is unsigned flux per solid angle (Mx/sr). The volume uses (r, theta, phi)
    components in G. Its radii vary across each layer. Treat tensors as read-only.
    """
    magnetogram: Magnetogram
    mean_radius: torch.Tensor
    radius: torch.Tensor
    br: torch.Tensor
    bn: torch.Tensor
    flux_density: torch.Tensor
    solid_angle: torch.Tensor
    field: Field
    _surface: object

    def trace(self, seeds="uniform", *, n_seeds=256, step_size=.004, max_steps=None):
        """Trace from interior (radius, latitude, longitude) seeds. Requires [trace]."""
        from .tracing.surfaces import trace
        return trace(self, seeds, n_seeds, step_size, max_steps)

    def coronal_holes(self, *, step_size=.004, max_steps=None):
        """Classify the photospheric cells. Requires [trace]. Exclude invalid seeds."""
        from .tracing.surfaces import holes
        return holes(self, step_size, max_steps)

    def open_flux(self):
        """Total unsigned flux in Mx, including both polarities."""
        return (self.flux_density * self.solid_angle).sum()

    def matched_model(self):
        """Spherical control on the same input grid, with the same angular mean radius."""
        return Model(self.magnetogram, rss=self.mean_radius, nr=self.field.radii.shape[0]-1,
                     device=self.br.device, dtype=self.br.dtype)


class _Spheroid:
    def __init__(self, mean, axes, unit, area=None):
        self.mean = mean
        self.inverse_squared = axes[[0, 0, 1]].pow(-2)

    def radius(self, u):
        return (u.square() * self.inverse_squared).sum(-1).rsqrt()

    def outward(self, u):
        return u * self.inverse_squared


def _solver(mag, nr, degree, factory):
    from .experimental.shaped import ShapedPFSS

    if not isinstance(mag, Magnetogram):
        raise TypeError("Pass a Magnetogram, e.g. read(path) or data.example().")
    ny, nx = mag.shape
    for name, n, lower in (("nr", nr, 2), ("degree", degree, 1)):
        if isinstance(n, bool) or not isinstance(n, Integral) or n < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    if degree >= min(nx//2, ny):
        raise ValueError("Reduce degree below both nlon/2 and nlat.")
    if mag.br.device.type == "mps":
        raise ValueError("Use CPU or CUDA for the double precision correction.")
    return ShapedPFSS(nx, ny, nr, degree=degree, surface_factory=factory,
                      latitude_grid=mag.latitude_grid, device=mag.br.device, dtype=torch.float64)


def _solve(mag, solver, mean, controls):
    br = mag.br.to(solver.cells)
    field, radial, surface = solver(br, br.new_tensor(1.), mean, controls)
    u = solver.cells
    radius = surface.radius(u)
    n = surface.outward(u)
    mu = (n*u).sum(-1) / n.norm(dim=-1)
    normal = radial / mu
    density = normal.abs() * (radius * RSUN_CM).square() / mu
    if not torch.isfinite(density).all() or not torch.isfinite(field.vectors).all():
        raise ValueError("Nonfinite solution. Check surface distortion and correction degree.")
    return SurfaceSolution(mag, mean, radius, radial, normal, density,
                           solver.base.cell_area.expand_as(radius), field, surface)


def solve_spheroid(magnetogram, *, equatorial, polar, nr=100, degree=24):
    """Solve for an axisymmetric spheroid with specified equatorial and polar radii.

    Radii must exceed one solar radius. Equal axes recover the spherical case.
    Tensor axes retain gradients. degree limits the angular correction only.
    """
    solver = _solver(magnetogram, nr, degree, _Spheroid)
    e = _coordinate(equatorial, solver.cells, "equatorial")
    p = _coordinate(polar, solver.cells, "polar")
    if e.ndim or p.ndim or e <= 1 or p <= 1:
        raise ValueError("Both radii must be scalars greater than one solar radius.")
    axes = torch.stack((e, p))
    radius = _Spheroid(None, axes, solver.cells).radius(solver.cells)
    return _solve(magnetogram, solver, area_mean(radius, solver.base.cell_area), axes)


def solve_harmonic(magnetogram, *, mean_radius, coefficients, nr=100, degree=24):
    """Solve on a smooth radial graph. Pass 3, 8, 15 or 24 coefficients in solar radii.

    Degree-major real harmonics (orders -l through l), relative to the input map
    longitude origin. degree controls the field correction, not the shape degree.
    """
    solver = _solver(magnetogram, nr, degree, HarmonicSurface)
    mean = _coordinate(mean_radius, solver.cells, "mean_radius")
    if mean.ndim or mean <= 1:
        raise ValueError("mean_radius must be a scalar greater than one solar radius.")
    return _solve(magnetogram, solver, mean,
                  _coordinate(coefficients, solver.cells, "coefficients"))
