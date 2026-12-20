"""Fixed empirical streamer prescription. No fitted density or image parameters."""
import math

import torch
from ..grid import area_mean, latitude_coordinate, LatitudeGrid
from torch.nn import functional as F

from .white_light import SoftTopology, Sightlines, physical_field, sample, longitude, periodic


def reversal_geometry(br,latitude_grid="equal_area"):
    """Return Br and squared angular slope normalized by the shell RMS.

    Input nodes include both poles and a duplicate longitude at 2 pi.
    Average to horizontal cell centers, retaining all radial levels.
    With s = sin(latitude), |grad_Omega B|^2 =
    (1-s^2) B_s^2 + B_phi^2/(1-s^2) where subscripts denote derivatives.
    """
    ny, nx = br.shape[1]-1, br.shape[2]-1
    s = (2*torch.arange(ny, dtype=br.dtype, device=br.device)+1)/ny-1
    area = None
    if latitude_grid == "linear":
        grid = LatitudeGrid(ny,nx,latitude_grid)
        s = br.new_tensor(grid.centers)
        area = br.new_tensor(grid.solid_angle)
    cos2 = (1-s.square())[:, None]
    zonal = (br[..., :-1]+br[..., 1:])*.5
    meridional = (br[:, :-1]+br[:, 1:])*.5
    center = (zonal[:, :-1]+zonal[:, 1:])*.5
    power = area_mean(center.square(),area,keepdim=True)+1.e-24
    ds = zonal.diff(dim=1)*(ny/2)
    dp = meridional.diff(dim=2)*(nx/(2*math.pi))
    if latitude_grid=="linear":
        slope2 = (zonal.diff(dim=1)*(ny/math.pi)).square()+dp.square()/cos2
    else:
        slope2 = cos2*ds.square()+dp.square()/cos2
    return torch.stack((center/power.sqrt(), slope2/power))


def reversal_weight(geometry,r,sine,phi,rin,rss,latitude_grid="equal_area"):
    """Smooth local proxy for proximity to a radial polarity reversal.

    Interpolate the signed field before applying the Gaussian. Outside rss
    continue the source surface pattern radially. The slope floor prevents
    singular distances and the gate suppresses flat, weak-field regions.
    """
    _,_,ny,nx = geometry.shape
    z = 2*torch.log(r/rin)/torch.log(torch.as_tensor(rss,dtype=r.dtype,device=r.device)/rin)-1
    coords = torch.stack((longitude(phi,nx),latitude_coordinate(sine,latitude_grid)*ny/(ny-1),z),-1)
    b,g2 = F.grid_sample(periodic(geometry)[None],coords[None,None],
                         align_corners=True,padding_mode='border')[0,:,0]
    den = g2+.5**2
    return (g2/den)*torch.exp(-.5*b.square()/(den*math.radians(2.5)**2))


def streamer_factor(c,s,core,r,rss):
    """Density in units of the spherical Saito profile, from 0.22 to 4.67."""
    h = ((r-1)/(rss-1)).clamp(0,1)
    broad = (1-h)*c+h*s
    return .22+1.45*broad+3.*(.35+.65*broad)*core


class StreamerTopology(SoftTopology):
    """Provide connectivity, source-sheet weight and volume reversal geometry."""
    def forward(self,magnetogram,rin,rss):
        field = physical_field(self.solver,magnetogram,rin,rss)
        ratio = field.radii[-1]/field.radii[0]
        br = self.solver.source_surface(magnetogram,ratio)
        return (self.closed(field.vectors,ratio.log()),self.sheet(br),
                reversal_geometry(field.Br,self.latitude_grid))


class StreamerSightlines(Sightlines):
    """Total or polarized radiance with a fixed two-scale density law."""
    def density_factor(self,maps,r,sine,phi,rin,rss):
        c,s = sample(maps[:2],r,sine,phi,rin,rss,self.latitude_grid)
        core = reversal_weight(maps[2],r,sine,phi,rin,rss,self.latitude_grid)
        return streamer_factor(c,s,core,r,rss)
