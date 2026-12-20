"""Differentiable PFSS topology relaxation and two finite-disk radiance operators.

Radii are absolute in solar radii. The magnetogram specifies Br (G) on rin.
There are no fitted plasma or photometric parameters in this module.
"""
import math
import torch
from ..grid import area_mean, latitude_coordinate, validate_grid
from torch import nn
import torch.nn.functional as F
from ..core import PFSS
from .structured import nodes
from .scattering import density


def physical_field(solver, magnetogram, rin, rss, **kwargs):
    """PFSS in units of rin; preserve Br in G, restore physical grid radii."""
    return solver(magnetogram,rss,rin=rin,**kwargs)


def periodic(x):
    return torch.cat((x[..., -1:],x,x[..., :1]),-1)


def longitude(phi,n):
    return (torch.remainder(phi/(2*math.pi),1.)*n+.5)*2/(n+1)-1


def sample(maps,r,s,phi,ri,ro,latitude_grid="equal_area"):
    """Trilinear sampling on log-r, native latitude, periodic longitude centers."""
    ri=torch.as_tensor(ri,dtype=r.dtype,device=r.device)
    ro=torch.as_tensor(ro,dtype=r.dtype,device=r.device)
    c,sheet=maps
    nz,ny,nx=c.shape
    x=longitude(phi,nx)
    s=latitude_coordinate(s,latitude_grid)
    y=s*ny/(ny-1)
    z=((r/ri).log()/(ro/ri).log()*2-1)*nz/(nz-1)
    coords=torch.stack((x,y,z),-1)
    cv=F.grid_sample(periodic(c)[None,None],coords[None,None],align_corners=True,
                     padding_mode='border')[0,0,0]
    ys=s*sheet.shape[0]/(sheet.shape[0]-1)
    xy=torch.stack((longitude(phi,sheet.shape[-1]),ys),-1)
    sv=F.grid_sample(periodic(sheet)[None,None],xy[None],align_corners=True,
                     padding_mode='border')[0,0]
    return cv,sv


def multiplier(c,s,r,rss):
    # Keep the density height scale anchored at the actual photosphere.
    h=((r-1)/(rss-1)).clamp(0,1)
    return .5+1.5*((1-h)*c+h*s)


class SoftTopology(nn.Module):
    """Continuous approximation to the two discontinuous topology diagnostics.

    Solve two short-characteristic transport problems. A boundary value of 1
    denotes reaching the inner surface and 0 reaching the outer one. Propagate
    both along local field directions using trilinear interpolation. Multiply
    the two inner-hit weights to estimate closed occupancy. A spherical Gaussian
    average of smooth polarity estimates proximity to the inversion line.
    """
    def __init__(self,nlon=120,nlat=60,nr=24,*,latitude_grid='equal_area',dtype=torch.float64,device='cpu'):
        super().__init__()
        if nlon%2 or nlat%2 or nr%2 or min(nr,nlat)<6:raise ValueError('even dimensions >= 6 required')
        self.latitude_grid=validate_grid(latitude_grid)
        self.solver=PFSS(nlon,nlat,nr,latitude_grid=latitude_grid,dtype=dtype,device=device)
        def centers(n):return (torch.arange(n,dtype=dtype,device=device)+.5)/n
        def reg(name,t):self.register_buffer(name,t,persistent=False)
        # Gaussian averaging on the source sphere. Circular convolution in longitude.
        s=self.solver.s_centers if latitude_grid=="linear" else 2*centers(nlat)-1
        ct=(1-s*s).sqrt()
        phi=torch.arange(nlon,dtype=dtype,device=device)*(2*math.pi/nlon)
        dot=s[:,None,None]*s[None,:,None]+ct[:,None,None]*ct[None,:,None]*phi.cos()
        kernel=(-.5*(dot.clamp(-1,1).acos()/math.radians(12))**2).exp()
        if latitude_grid=="linear":
            kernel=kernel*self.solver.cell_area[None]
        kernel=kernel/kernel.sum((1,2),keepdim=True)
        reg('kernel',torch.fft.rfft(kernel).permute(2,0,1).contiguous())
        half=2*centers(nlat//2)-1
        if latitude_grid=="linear":
            half=self.solver.s_edges[1::2]
        reg("sinlat",half[None,:,None])
        reg('phi',(centers(nlon//2)*2*math.pi)[None,None,:])
        reg('t',centers(nr//2)[:,None,None])
        reg('signs',s.new_tensor([-1.,1.])[:,None,None,None])

    def sheet(self,br):
        # For a locally straight polarity reversal the smoothed sign is
        # erf(distance/(sqrt(2)*sigma)). Its Gaussian profile is exp(-erfinv^2).
        area=self.solver.cell_area if self.latitude_grid=="linear" else None
        eps=.035*(area_mean(br.square(),area)+1.e-24).sqrt()
        sign=br/(br.square()+eps.square()).sqrt()
        spectrum=torch.fft.rfft(sign).T.contiguous()
        mean=torch.fft.irfft(torch.bmm(self.kernel,spectrum[...,None]).squeeze(-1).T,n=br.shape[-1])
        return (-torch.erfinv(mean.clamp(-1+1.e-7,1-1.e-7)).square()).exp()

    def closed(self,grid,logratio):
        # Odd solver nodes coincide with centers of this half-resolution grid.
        br,bt,bp=grid[1::2,1::2,1::2].unbind(-1)
        nr,ny,nx=br.shape
        s=self.sinlat
        ct=(1-s*s).sqrt()
        # One short Cartesian displacement in a local longitude frame.
        step=1.2*logratio/nr
        ds=self.signs*step/(br.square()+bt.square()+bp.square()+1.e-12).sqrt()
        x=ct+ds*(br*ct+bt*s)
        y=ds*bp
        z=s+ds*(br*s-bt*ct)
        norm=(x*x+y*y+z*z).sqrt()
        dest=self.t+norm.log()/logratio
        coord=torch.stack((longitude(self.phi+torch.atan2(y,x),nx),
                           latitude_coordinate(z/norm,self.latitude_grid)*ny/(ny-1),(2*dest-1)*nr/(nr+1)),-1)
        reach=(1-self.t).expand_as(x)
        lo=torch.ones_like(x[:,:1])
        hi=torch.zeros_like(lo)
        for _ in range(2*nr+2):
            vol=periodic(torch.cat((lo,reach,hi),dim=1))
            reach=F.grid_sample(vol[:,None],coord,align_corners=True,padding_mode='border')[:,0]
        return reach[0]*reach[1]

    def forward(self,magnetogram,rin,rss):
        field=physical_field(self.solver,magnetogram,rin,rss)
        ratio=field.radii[-1]/field.radii[0]
        br=self.solver.source_surface(magnetogram,ratio)
        return self.closed(field.vectors,ratio.log()),self.sheet(br)


class Sightlines(nn.Module):
    """Fixed observer and pixel locations; both integration limits remain live."""
    allow_exterior = False

    def __init__(self,foot,look,polarized=False,n=32,no=12,*,latitude_grid="equal_area"):
        super().__init__()
        self.latitude_grid=validate_grid(latitude_grid)
        self.polarized=polarized
        self.n,self.no=n,no
        b=foot.norm(dim=1)
        uq,ix=torch.unique(b.round(decimals=10),return_inverse=True)
        for k,a in [('foot',foot),('look',look),('b',uq),('ix',ix)]:
            self.register_buffer(k,a,persistent=False)

    def density_factor(self,maps,r,sine,phi,rin,rss):
        c,s=sample(maps,r,sine,phi,rin,rss,self.latitude_grid)
        return multiplier(c,s,r,rss)

    def forward(self,maps,rin,rss):
        if (self.b<rin).any():raise ValueError('sightline crosses inner PFSS boundary')
        d,w=nodes(self.b,self.n,self.no,rss=rss,polarized=self.polarized,u=.55 if self.polarized else .63,
                  allow_exterior=self.allow_exterior)
        rad=(self.b[:,None]**2+d**2).sqrt()
        xyz=self.foot[:,None]+d[self.ix,:,None]*self.look[:,None]
        r=rad[self.ix]
        factor=self.density_factor(maps,r,xyz[...,2]/r,torch.atan2(xyz[...,1],xyz[...,0]),rin,rss)
        return ((w*density(rad))[self.ix]*factor).sum(-1)
