"""Single-map adjustments preserve the observed mean until the PFSS evaluation."""

from numbers import Integral

import torch

from .magnetogram import MagnetogramControls, _basis
from ..solution import _coordinate


def scalar(value, like, name, *, nonnegative=False):
    x = _coordinate(value, like, name)
    if x.ndim or (nonnegative and x < 0):
        qualifier = "nonnegative " if nonnegative else ""
        raise ValueError(f"{name} must be a {qualifier}scalar.")
    return x


def degree(l, shape):
    if (isinstance(l, bool) or not isinstance(l, Integral)
            or not 1 <= l < min(shape[0], shape[1]//2)):
        raise ValueError("Require an integer degree 1 <= l < min(nlat, nlon/2).")
    return int(l)


class Adjustments:
    """Operations on a Magnetogram. Each produces a new, differentiable snapshot."""

    def _controls(self, lmax=0):
        ny, nx = self.shape
        return MagnetogramControls(nx, ny, lmax=lmax, lon0=self.lon0, latitude_grid=self.latitude_grid,
                                   dtype=self.br.dtype, device=self.br.device)

    def scale(self, factor):
        """Multiply the entire signed radial field by a nonnegative factor."""
        f = scalar(factor, self.br, "factor", nonnegative=True)
        return self._with_field(self.br*f, f"Global multiplier {f.item():.9g}")

    def adjust_poles(self, *, north=1., south=1., start=55., full=70.):
        """Apply independent polar multipliers with a raised-cosine taper in degrees."""
        n = scalar(north, self.br, "north", nonnegative=True)
        s = scalar(south, self.br, "south", nonnegative=True)
        lo = scalar(start, self.br, "start")
        hi = scalar(full, self.br, "full")
        if not 0 <= lo < hi <= 90:
            raise ValueError("Require 0 <= start < full <= 90 degrees.")
        lat = self.br.new_tensor(self.latitude)[:, None]
        t = ((lat.abs()-lo)/(hi-lo)).clamp(0, 1)
        weight = .5*(1 - (torch.pi*t).cos())
        br = self.br*(1 + (torch.where(lat >= 0, n, s) - 1)*weight)
        return self._with_field(br, f"Polar gains N={n.item():g} S={s.item():g}, "
                                f"taper {lo.item():g} to {hi.item():g} deg")

    def add_harmonic(self, l, m, *, amplitude, phase="cos"):
        """Add a real harmonic of signed RMS amplitude in G, without (-1)^m."""
        l = degree(l, self.shape)
        if isinstance(m, bool) or not isinstance(m, Integral) or not 0 <= m <= l:
            raise ValueError("Require an integer order 0 <= m <= l.")
        if phase not in ("cos", "sin") or (m == 0 and phase != "cos"):
            raise ValueError("Choose cos or sin. Only cos is defined at m=0.")
        a = scalar(amplitude, self.br, "amplitude")
        ny, nx = self.shape
        s = (2*(torch.arange(ny, dtype=torch.float64)+.5)/ny-1)[:, None]
        phi = ((torch.arange(nx, dtype=torch.float64)+.5)*360/nx+self.lon0).deg2rad()[None]
        key = (l, int(m), "C" if phase == "cos" else "S")
        area = None
        if self.latitude_grid == "linear":
            from ..grid import LatitudeGrid
            grid = LatitudeGrid(ny, nx, self.latitude_grid)
            s = torch.from_numpy(grid.centers)[:, None]
            area = torch.from_numpy(grid.solid_angle)
        name, pattern = next(_basis(s, phi, l, only=key, area=area))
        return self._with_field(self.br+a*pattern.to(self.br),
                                f"Added {name} amplitude {a.item():.9g} G RMS")

    def adjust_dipole(self, *, factor=1., tilt_change=0., longitude_change=0.):
        """Change the fitted dipole in degrees while retaining the residual field."""
        f = scalar(factor, self.br, "factor", nonnegative=True)
        t = scalar(tilt_change, self.br, "tilt_change")
        p = scalar(longitude_change, self.br, "longitude_change")
        ctrl = self._controls()
        d = ctrl.dipole_components(self.br)
        if d[:2].norm() <= 32*torch.finfo(d.dtype).eps*d.norm():
            if t != 0 or p != 0 or t.requires_grad or p.requires_grad:
                raise ValueError("Undefined dipole longitude. Use Cartesian degree-one modes.")
            delta = (f-1)*ctrl._balance((ctrl.xyz*d).sum(-1))
        else:
            delta = ctrl.dipole_adjustment(self.br, gain=f-1, tilt_change_deg=t,
                                           lon_change_deg=p)
        return self._with_field(self.br+delta, f"Dipole x{f.item():g}, tilt {t.item():+g}, "
                                f"longitude {p.item():+g} deg")

    def add_bipole(self, *, flux_mx, latitude, longitude, separation=12., tilt=0., width=4.):
        """Add two opposite lobes. flux_mx is the signed flux per lobe before overlap."""
        from ..model import RSUN_CM
        flux = scalar(flux_mx, self.br, "flux_mx")
        lat = scalar(latitude, self.br, "latitude")
        lon = scalar(longitude, self.br, "longitude")
        sep = scalar(separation, self.br, "separation")
        t = scalar(tilt, self.br, "tilt")
        w = scalar(width, self.br, "width")
        delta = self._controls().bipole(flux/RSUN_CM**2, lat_deg=lat, lon_deg=lon,
                                        separation_deg=sep, tilt_deg=t, width_deg=w)
        return self._with_field(self.br+delta, f"Bipole {flux.item():.6g} Mx "
                                f"lat={lat.item():g} lon={lon.item():g} sep={sep.item():g} "
                                f"tilt={t.item():g} width={w.item():g} deg")
