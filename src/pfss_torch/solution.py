"""Labeled views of the existing tensor solver. Field components are in G."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

from .core import Field

if TYPE_CHECKING:
    from .model import Model


def _coordinate(value, like, name):
    """Convert without rounding Python floats through the default torch dtype."""
    if isinstance(value, torch.Tensor):
        invalid = value.is_complex() or value.dtype == torch.bool
    else:
        import numpy as np
        array = np.asarray(value)
        invalid = array.dtype.kind not in "iuf"
        if not invalid and (not array.dtype.isnative or any(s < 0 for s in array.strides)):
            value = array.astype(array.dtype.newbyteorder("="), order="C", copy=True)
    if invalid:
        raise TypeError(f"{name} must be real and numeric.")
    value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite and nonempty.")
    return value


@dataclass(frozen=True, eq=False)
class _Vectors:
    vectors: torch.Tensor
    radius: torch.Tensor
    latitude: torch.Tensor
    longitude: torch.Tensor

    @property
    def br(self):
        return self.vectors[..., 0]

    @property
    def btheta(self):
        """Positive toward the south."""
        return self.vectors[..., 1]

    @property
    def bphi(self):
        """Positive toward increasing longitude."""
        return self.vectors[..., 2]

    @property
    def bmag(self):
        return self.vectors.norm(dim=-1)

    def unit_vector(self, threshold=1e-6):
        """Return directions and a mask. Invalid directions have zero gradients."""
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Use a finite, nonnegative threshold in G.")
        return Field(self.vectors, self.radius).unit_vector(threshold)


class Shell(_Vectors):
    """Vector field on angular nodes at one fixed interior radius."""


class Volume(_Vectors):
    """Collocated grid with the periodic longitude endpoint and both poles."""


class Samples(_Vectors):
    """Local spherical vectors with the broadcast shape of the requested points."""


@dataclass(frozen=True, eq=False)
class Solution:
    """One evaluation. Only the direct source-surface map is stored."""

    model: Model
    source_surface_br: torch.Tensor

    def _nodes(self):
        m = self.model
        ny, nx = m.magnetogram.shape
        opts = dict(device=m.device, dtype=m.dtype)
        lat = torch.linspace(-1, 1, ny + 1, **opts).asin().rad2deg()
        lon = torch.linspace(0, 360, nx + 1, **opts) + m.magnetogram.lon0
        return lat, lon

    def _interior(self, radius):
        r = _coordinate(radius, self.model.rss, "radius")
        if not ((r > 1) & (r < self.model.rss)).all():
            raise ValueError("Use 1 < radius < rss. Use the direct radial maps at boundaries.")
        return r

    def shell(self, radius) -> Shell:
        """Interpolate between two radial layers in log radius."""
        m = self.model
        r = self._interior(radius)
        if r.ndim:
            raise ValueError("shell requires one scalar radius in solar radii.")
        field = m._solver.shells(m.magnetogram.br, r, m.rss)
        return Shell(field.vectors[0], r, *self._nodes())

    def sample(self, *, radius, latitude, longitude) -> Samples:
        """Sample physical radii and Carrington latitude and longitude in degrees.

        Coordinates broadcast. At the poles the specified longitude selects
        the tangent basis. Returned longitudes retain the supplied wrap.
        """
        m = self.model
        r = self._interior(radius)
        lat = _coordinate(latitude, m.rss, "latitude")
        lon = _coordinate(longitude, m.rss, "longitude")
        if (lat.abs() > 90).any():
            raise ValueError("latitude must be in [-90, 90] degrees.")
        try:
            r, lat, lon = torch.broadcast_tensors(r, lat, lon)
        except RuntimeError as exc:
            raise ValueError("radius, latitude and longitude must broadcast.") from exc
        phi = (lon - m.magnetogram.lon0).remainder(360).deg2rad()
        points = torch.stack((r, lat.deg2rad().sin(), phi), -1)
        vectors = m._solver.sample(m.magnetogram.br, points.reshape(-1, 3), m.rss)
        return Samples(vectors.reshape(*r.shape, 3), r, lat, lon)

    def grid(self) -> Volume:
        """Allocate the full collocated grid, including the legacy outer residual."""
        m = self.model
        field = m._solver(m.magnetogram.br, m.rss)
        return Volume(field.vectors, field.radii, *self._nodes())

    def plot_map(self, *, radius, component="br", ax=None):
        """Plot one boundary or shell and return the editable figure and axis."""
        from .visualization import plot_map
        return plot_map(self, radius=radius, component=component, ax=ax)

    def plot_maps(self, *, radii, component="br"):
        """Plot ordered maps with individual color scales in gauss."""
        from .visualization import plot_maps
        return plot_maps(self, radii=radii, component=component)

    def plot(self):
        """Compare the balanced photosphere and source map with its zero contour."""
        from .visualization import plot_maps
        return plot_maps(self, radii=(1, self.model.rss), overview=True)

    def write_source_surface(self, path, *, overwrite=False):
        """Write direct source Br in G with CEA geometry and model provenance."""
        from .io.maps import write_source_surface
        write_source_surface(self, path, overwrite=overwrite)

    def trace(self, *, seeds="uniform", n_seeds=1000, step_size=None, max_steps=None):
        """Trace uniform seeds or rows of (radius, latitude, longitude) in solar radii and degrees."""
        from .tracing import trace
        return trace(self, seeds, n_seeds, step_size, max_steps)

    def coronal_holes(self, *, step_size=None, max_steps=None):
        """Trace all photospheric centers, retaining unresolved outcomes."""
        from .tracing import coronal_holes
        return coronal_holes(self, step_size, max_steps)

    def neutral_line(self):
        """Return periodic zero contours of the direct source-surface radial field."""
        from .tracing import neutral_line
        return neutral_line(self)
