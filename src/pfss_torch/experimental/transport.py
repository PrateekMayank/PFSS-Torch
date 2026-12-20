"""A fixed field-aligned density closure for PFSS. No trainable plasma parameters."""
import math

import torch
from ..grid import area_mean, latitude_coordinate
import torch.nn.functional as F

from .white_light import SoftTopology, Sightlines, periodic, longitude, physical_field, sample
from .streamers import reversal_geometry, reversal_weight


def flux_expansion(log_foot, local_strength, log_relative_radius):
    """Area expansion relative to a radial tube, regularized at nulls."""
    return torch.exp(log_foot - 2*log_relative_radius) / local_strength.clamp_min(1.e-10)


def sheet_ridges(reach, slope2):
    """Distinct transitions in the two boundary-hit fields, sampled before sharpening."""
    # Local signed angular distance to each 50% transition. Avoid sheets in
    # uniform regions of uncertain connectivity or at saturated probabilities.
    width = math.radians(2.)
    dist2 = (reach-.5).square()/(slope2+1.)
    peak = torch.exp(-.5*dist2/width**2)
    return peak*(slope2/(slope2+4.))*4*reach*(1-reach)


def angular_slope2(x, sinlat, latitude_grid="equal_area"):
    """Squared norm of the gradient on the unit sphere, on the native grid."""
    ny,nx = x.shape[-2:]
    cos2 = 1-sinlat.square()
    dphi = (x.roll(-1,-1)-x.roll(1,-1))*(nx/(4*math.pi))
    if latitude_grid=="linear":
        dlat = torch.gradient(x,spacing=(math.pi/ny,),dim=(-2,))[0]
        return dlat.square()+dphi.square()/cos2
    ds = torch.gradient(x,spacing=(2/ny,),dim=(-2,))[0]
    return ds.square()*cos2+dphi.square()/cos2


class TransportTopology(SoftTopology):
    """Follow both directions on the staggered PFSS grid by short characteristics.

    Propagate the inner-hit weight, a footpoint loading tracer, and log |B0|.
    Averages condition on reaching the inner surface. Closed voxels can receive
    contributions from both footpoints. Continuation past Rss is radial.
    """
    def transport(self, grid, logratio, *, surface=None, rin=None, return_coordinates=False, footpoints=False):
        vec=grid[1::2,1::2,1::2]
        br,bt,bp=vec.unbind(-1)
        nr,ny,nx=br.shape
        s=self.sinlat
        ct=(1-s*s).sqrt()
        strength=(vec.square().sum(-1)+1.e-12).sqrt()
        ds=self.signs*(1.2*logratio/nr)/strength
        x=ct+ds*(br*ct+bt*s)
        y=ds*bp
        z=s+ds*(br*s-bt*ct)
        norm=(x*x+y*y+z*z).sqrt()
        if surface is None:
            dest=self.t+norm.log()/logratio
        else:
            # Short displacement is in a basis rotated by the current longitude.
            cp,sp=self.phi.cos(),self.phi.sin()
            unit=torch.stack((x*cp-y*sp,x*sp+y*cp,z),-1)/norm[...,None]
            dest=(self.t*logratio+norm.log())/(surface.radius(unit)/rin).log()
        coord=torch.stack((longitude(self.phi+torch.atan2(y,x),nx),
                           latitude_coordinate(z/norm,self.latitude_grid)*ny/(ny-1),(2*dest-1)*nr/(nr+1)),-1)
        # Inner values on the same angular columns as the transport grid.
        b0=(grid[0,1::2,1::2].square().sum(-1)+1.e-12).sqrt()
        area=None
        if self.latitude_grid=="linear":
            area=self.solver.cell_area.reshape(ny,2).sum(1,keepdim=True)*2
        scale=area_mean(b0.square(),area).sqrt()
        load=2*b0/(b0+scale)
        boundary=torch.stack((torch.ones_like(b0),load,b0.log()))
        if footpoints:
            # Advect Cartesian unit positions to avoid longitude discontinuities.
            ct0=ct[0].expand(ny,nx)
            xyz=torch.stack((ct0*self.phi[0].cos(),ct0*self.phi[0].sin(),s[0].expand(ny,nx)))
            boundary=torch.cat((boundary,xyz))
        lo=boundary[None,:,None].expand(2,-1,-1,-1,-1)
        # The initial reach matches the earlier soft connectivity solver.
        # Unsettled characteristics get a weak local prior instead of zero B.
        state=lo*(1-self.t)
        hi=torch.zeros_like(lo)
        for _ in range(2*nr+2):
            slab=periodic(torch.cat((lo,state,hi),dim=2))
            state=F.grid_sample(slab,coord,align_corners=True,padding_mode='border')
        reach=state[:,0]
        hits,mass,logb=state[:,:3].sum(0).unbind(0)
        confidence=hits+1.e-6
        loading=(mass+1.e-6)/confidence
        log_foot=(logb+1.e-6*scale.log())/confidence
        f=flux_expansion(log_foot,strength,self.t*logratio)
        # Saturation prevents unbounded amplification at magnetic nulls.
        expansion=f/(f+4.)
        volume=torch.cat((reach,angular_slope2(reach,s,self.latitude_grid),loading[None],expansion[None]),0)
        if footpoints:
            return volume,coord,state[:,3:]
        return (volume,coord) if return_coordinates else volume

    def forward(self,magnetogram,rin,rss):
        field=physical_field(self.solver,magnetogram,rin,rss)
        ratio=field.radii[-1]/field.radii[0]
        br=self.solver.source_surface(magnetogram,ratio)
        return self.transport(field.vectors,ratio.log()),self.sheet(br),reversal_geometry(field.Br,self.latitude_grid)


def transport_samples(volume,r,sine,phi,rin,rss,latitude_grid="equal_area"):
    _,nz,ny,nx=volume.shape
    z=(torch.log(r/rin)/torch.log(torch.as_tensor(rss,dtype=r.dtype,device=r.device)/rin)*2-1)*nz/(nz-1)
    coord=torch.stack((longitude(phi,nx),latitude_coordinate(sine,latitude_grid)*ny/(ny-1),z),-1)
    return F.grid_sample(periodic(volume)[None],coord[None,None],
                         align_corners=True,padding_mode='border')[0,:,0]


def density_terms(q,core,loading,expansion,ridges):
    """Fixed dimensionless background, reversal core and two boundary sheets."""
    tubes=(.65+.35*loading)*(.70+.60*expansion)
    background=.20+1.10*q*tubes
    reversal=2.7*(.35+.65*q)*core*tubes
    sheets=1.65*ridges*tubes
    return background,reversal,sheets


class TransportSightlines(Sightlines):
    """Predict Thomson brightness from the fixed transported density closure."""
    allow_exterior = True

    def density_factor(self,maps,r,sine,phi,rin,rss):
        vol,sheet,geom=maps
        features=transport_samples(vol,r,sine,phi,rin,rss,self.latitude_grid)
        reach=features[:2]
        ridges=sheet_ridges(reach,features[2:4])
        # Retain the previous closed-occupancy interpolation convention.
        c,s=sample((vol[0]*vol[1],sheet),r,sine,phi,rin,rss,self.latitude_grid)
        h=((r-1)/(rss-1)).clamp(0,1)
        q=(1-h)*c+h*s
        core=reversal_weight(geom,r,sine,phi,rin,rss,self.latitude_grid)
        bg,rev,layers=density_terms(q,core,features[4],features[5],ridges)
        return bg+rev+layers.sum(0)
