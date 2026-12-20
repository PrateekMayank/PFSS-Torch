"""Differentiable boundary controls on a full-Sun grid."""
import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from ..core import Field
from ..grid import LatitudeGrid, area_mean


def balance(x, *, latitude_grid="equal_area"):
    """Remove the area-weighted mean independently for each map."""
    grid = LatitudeGrid(*x.shape[-2:], latitude_grid)
    area = x.new_tensor(grid.solid_angle) if latitude_grid == "linear" else None
    return x - area_mean(x, area, keepdim=True)


def _basis(s, phi, lmax, *, only=None, area=None):
    """Associated Legendre recurrence, no Condon–Shortley phase.

    Normalize intermediate polynomials in latitude to avoid large factorials.
    Keep the scaling of the two preceding degrees consistent at each step.
    """
    modes = {}
    for m in (range(lmax + 1) if only is None else (only[1],)):
        last = torch.zeros_like(s)
        current = (1 - s.square()).pow(m / 2)
        for l in range(m, lmax + 1):
            if l:
                for phase, trig in [('C', torch.cos), ('S', torch.sin)][:1 + int(m > 0)]:
                    if only is not None and (l, m, phase) != only:
                        continue
                    y = current * trig(m * phi)
                    y = y - area_mean(y, area, keepdim=True)
                    modes[(l, m, phase)] = y / area_mean(y.square(), area).sqrt()
            nxt = ((2*l + 1)*s*current - (l + m)*last)/(l + 1 - m)
            scale = nxt.abs().max().clamp_min(1.e-100)
            last, current = current/scale, nxt/scale
    for l, m, phase in sorted(modes):
        yield f"{phase}{l}_{m}", modes[l, m, phase]


class MagnetogramControls(nn.Module):
    """Compose fractional, additive harmonic and optional pixel perturbations.

    Each sampled harmonic has zero mean and unit RMS. A coefficient of 0.1
    adds 0.1 RMS in input field units. Angles are in degrees. lon0 is the
    longitude of the *leading edge* of column zero. Positive B is outward.
    """
    def __init__(self, nlon=360, nlat=180, *, lmax=3, cap_start=55., cap_full=70.,
                 lon0=0., latitude_grid='equal_area', dtype=torch.float64, device='cpu'):
        super().__init__()
        if nlon < 4 or nlon % 2 or nlat < 2:
            raise ValueError("Use even nlon >= 4 and nlat >= 2")
        if not isinstance(lmax, int) or not 0 <= lmax < min(nlat,nlon//2):
            raise ValueError("lmax must be an integer below both nlat and nlon/2")
        if not 0 <= cap_start < cap_full <= 90 or not math.isfinite(lon0):
            raise ValueError("Use 0 <= cap_start < cap_full <= 90 and finite lon0")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use float64 or float32")
        self.nlon, self.nlat, self.lmax = nlon, nlat, lmax
        self.cap_start, self.cap_full, self.lon0 = cap_start, cap_full, lon0
        self.omega = 4*math.pi/(nlon*nlat)
        s = (2*(torch.arange(nlat, dtype=torch.float64)+.5)/nlat-1)[:,None]
        self.latitude_grid = latitude_grid
        geometry = LatitudeGrid(nlat, nlon, latitude_grid)
        area = None
        if latitude_grid == "linear":
            s = torch.from_numpy(geometry.centers)[:, None]
            area = torch.from_numpy(geometry.solid_angle)
        self.register_buffer("cell_area", None if area is None else area.to(device=device,dtype=dtype),
                             persistent=False)
        phi = ((torch.arange(nlon, dtype=torch.float64)+.5)*360/nlon+lon0).deg2rad()[None,:]
        def ramp(lat):
            t = ((lat-cap_start)/(cap_full-cap_start)).clamp(0.,1.)
            return .5*(1-torch.cos(math.pi*t))
        lat = s.asin().rad2deg()
        basis = dict(_basis(s,phi,lmax,area=area))
        self.names = tuple(basis)
        unit = torch.stack([torch.sqrt(1-s*s)*phi.cos(), torch.sqrt(1-s*s)*phi.sin(),
                            s.expand(nlat,nlon)],dim=-1)
        grid = torch.stack(list(basis.values())) if basis else s.new_empty((0,nlat,nlon))
        for name, value in [('basis',grid),('north_mask',ramp(lat)),('south_mask',ramp(-lat)),
                            ('xyz',unit)]:
            self.register_buffer(name, value.to(device=device,dtype=dtype),persistent=False)

    def _balance(self, x):
        return x-area_mean(x, self.cell_area, keepdim=True)

    def _as(self, value):
        return torch.as_tensor(value,device=self.xyz.device,dtype=self.xyz.dtype)

    def _map(self, x):
        x = self._as(x)
        if x.ndim not in (2,3) or x.shape[-2:] != (self.nlat,self.nlon):
            raise ValueError("Expected a map or batch of maps with shape (..., nlat, nlon)")
        return x

    def _factor(self, x):
        x = self._as(x)
        if x.ndim>1:
            raise ValueError("Use a scalar or one value per batch member")
        return x[...,None,None]

    def mode(self, name):
        """Return the fixed, unit-RMS photospheric basis map, treated as read-only."""
        if name not in self.names:
            raise KeyError(f"Unknown mode {name!r}. Available modes: {self.names}")
        return self.basis[self.names.index(name)]

    def forward(self, magnetogram, *, amplitude=0., north=0., south=0.,
                coefficients=None, pixels=None):
        """All fractional gains refer to the original map, without cross terms.

        Pass a mapping from mode names to scalars or batch vectors, or a tensor
        with last dimension len(names). A single input map may be broadcast to
        a batch of controls. The final map is always balanced.
        """
        m = self._map(magnetogram)
        y = (1 + self._factor(amplitude) + self._factor(north)*self.north_mask
             + self._factor(south)*self.south_mask)*m
        if isinstance(coefficients, Mapping):
            for key,value in coefficients.items():
                y = y + self._factor(value)*self.mode(key)
        elif coefficients is not None:
            c = self._as(coefficients)
            if c.ndim not in (1,2) or c.shape[-1] != len(self.names):
                raise ValueError("Expected coefficients in controls.names order")
            y = y + (c @ self.basis.flatten(1)).unflatten(-1,(self.nlat,self.nlon))
        if pixels is not None:
            y = y + self._map(pixels)
        return self._balance(y)

    def dipole(self, strength, *, tilt_deg=0., longitude_deg=0.):
        """An additive dipole. Strength is the continuous field at its positive pole."""
        t, p = self._factor(tilt_deg).deg2rad(), self._factor(longitude_deg).deg2rad()
        x,y,z = self.xyz.unbind(-1)
        return self._balance(self._factor(strength)*(z*t.cos() + (x*p.cos()+y*p.sin())*t.sin()))

    def dipole_components(self, magnetogram):
        """Area-weighted least-squares dipole (x, y, z) of the sampled map.

        The three Cartesian coordinate columns are orthogonal on this grid.
        Use the actual sampled norms, including the polar cell correction.
        """
        m = self._balance(self._map(magnetogram))
        if self.cell_area is not None:
            w = self.cell_area[..., None]
            return (m[..., None]*self.xyz*w).sum((-3,-2))/(self.xyz.square()*w).sum((0,1))
        return (m[..., None]*self.xyz).sum((-3,-2))/self.xyz.square().sum((0,1))

    def dipole_adjustment(self, magnetogram, *, gain=0., tilt_change_deg=0.,
                          lon_change_deg=0.):
        """Return a pixel correction to the fitted dipole, preserving its residual.

        gain is fractional. Tilt is measured from north, longitude from +x.
        A purely axial or vanishing dipole has no defined azimuth. In those
        cases use a Cartesian mode or an explicitly oriented additive dipole.
        """
        dx,dy,dz = self.dipole_components(magnetogram).unbind(-1)
        horizontal = torch.hypot(dx,dy)
        strength = torch.hypot(horizontal,dz)
        if (horizontal <= 32*torch.finfo(dx.dtype).eps*strength).any():
            raise ValueError("Undefined dipole longitude. Use dipole() or Cartesian modes")
        tilt = torch.atan2(horizontal,dz).rad2deg()
        lon = torch.atan2(dy,dx).rad2deg()
        old = self.dipole(strength,tilt_deg=tilt,longitude_deg=lon)
        return self.dipole(strength*(1+self._as(gain)),
                           tilt_deg=tilt+self._as(tilt_change_deg),
                           longitude_deg=lon+self._as(lon_change_deg))-old

    def bipole(self, flux, *, lon_deg, lat_deg, separation_deg=12., tilt_deg=0.,
               width_deg=4.):
        """Two smooth opposite lobes. flux is the integral of one unoverlapped lobe
        in field units times R_sun squared. Positive tilt goes from east toward north.
        Positive flux puts the positive pole along that heading. Width is the
        small-angle Gaussian sigma of each spherical exponential.
        """
        lon,lat,sep,tilt,sigma = [self._factor(v).deg2rad() for v in
            (lon_deg,lat_deg,separation_deg,tilt_deg,width_deg)]
        if not ((lat.abs() <= math.pi/2) & (sep>0) & (sep<math.pi) & (sigma>0)).all():
            raise ValueError("Invalid latitude, separation or width")
        x,y,z = self.xyz.unbind(-1)
        q = x*lon.cos()+y*lon.sin()
        center = q*lat.cos()+z*lat.sin()
        east = y*lon.cos()-x*lon.sin()
        north = z*lat.cos()-q*lat.sin()
        tangent = east*tilt.cos()+north*tilt.sin()
        def lobe(sign):
            dot = center*(sep/2).cos() + sign*tangent*(sep/2).sin()
            density = ((dot-dot.amax((-1,-2),keepdim=True))/sigma.square()).exp()
            if self.cell_area is not None:
                return density/(density*self.cell_area).sum((-1,-2),keepdim=True)
            return density/density.sum((-1,-2),keepdim=True)
        scale = self.omega if self.cell_area is None else 1.
        return self._balance((lobe(1)-lobe(-1))*self._factor(flux)/scale)

    def patterns(self, magnetogram, *, modes=None, extra=None):
        """Unit input derivatives for one background, in named parameter order."""
        m = self._map(magnetogram)
        if m.ndim!=2:
            raise ValueError("patterns expects one magnetogram")
        out = dict(amplitude=self._balance(m),north=self._balance(m*self.north_mask),
                   south=self._balance(m*self.south_mask))
        for name in self.names if modes is None else modes:
            out[name] = self.mode(name)
        for name,patch in (extra or {}).items():
            if name in out or name in self.names or self._map(patch).ndim!=2:
                raise ValueError("Use a unique name and a single map for each extra pattern")
            out[name]=self._balance(self._map(patch))
        return out

    def responses(self, solver, magnetogram, *, radii, rss=2.5, modes=None,
                  extra=None, batch_size=4):
        """Precompute an immutable-by-convention snapshot for repeated linear mixtures.

        Only mixture weights remain differentiable. Rebuild when geometry,
        background or patterns change. Use forward() for derivatives in those inputs.
        """
        if solver.latitude_grid != self.latitude_grid:
            raise ValueError("Controls and solver must use the same latitude_grid")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self._as(rss).ndim:
            raise ValueError("A response snapshot requires one scalar rss")
        with torch.no_grad():
            patterns=self.patterns(magnetogram,modes=modes,extra=extra)
            basis=torch.stack(list(patterns.values()))
            src,vol=[],[]
            for batch in basis.split(batch_size):
                src.append(solver.source_surface(batch,rss))
                field=solver.shells(batch,radii,rss)
                vol.append(field.vectors)
            # The first pattern is the original balanced map (unit fractional gain).
            return Responses(tuple(patterns),torch.cat(src),torch.cat(vol),
                             field.radii[0].clone(),float(rss),self.cell_area)


@dataclass(frozen=True)
class Responses:
    """Fixed-geometry unit responses with the amplitude column as the baseline."""
    names: tuple
    source_basis: torch.Tensor
    vector_basis: torch.Tensor
    radii: torch.Tensor
    rss: float
    cell_area: torch.Tensor | None = None

    def _mix(self, basis, weights):
        if isinstance(weights, Mapping):
            if not weights:
                return basis[0]
            out=basis[0]
            for name,value in weights.items():
                if name not in self.names:
                    raise KeyError(name)
                c=torch.as_tensor(value,dtype=basis.dtype,device=basis.device)
                if c.ndim>1:
                    raise ValueError("Expected scalar or batch vector")
                out=out+c.reshape(c.shape+(1,)*(basis.ndim-1))*basis[self.names.index(name)]
            return out
        c=torch.as_tensor(weights,dtype=basis.dtype,device=basis.device)
        if c.ndim not in (1,2) or c.shape[-1]!=len(self.names):
            raise ValueError("Use weights in responses.names order")
        return basis[0]+(c @ basis.flatten(1)).unflatten(-1,basis.shape[1:])

    def source_surface(self, weights):
        return self._mix(self.source_basis,weights)

    def shells(self, weights):
        grid=self._mix(self.vector_basis,weights)
        return Field(grid,self.radii.expand(grid.shape[:-3]))

    def unsigned_open_flux(self, weights):
        return (4*math.pi*self.rss**2)*area_mean(self.source_surface(weights).abs(), self.cell_area)
