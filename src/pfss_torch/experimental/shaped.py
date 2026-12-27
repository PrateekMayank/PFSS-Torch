"""Differentiable equipotential non-spherical outer boundary in the native PFSS basis.

The ordinary spherical solution supplies all angular modes. A band-limited
homogeneous Laplace correction cancels the potential on a radial graph by collocation.
See docs/shapes.md for conventions, resolution and validation.
"""
import math
import torch
from ..grid import area_mean, LatitudeGrid
from torch import nn
from ..core import PFSS, Field
from .transport import TransportTopology, TransportSightlines
from .streamers import reversal_geometry
from .scattering import RSUN_CM, gauss, density, thomson

shape_names=('dx','dy','dz','qxx_yy','qzz','qxy','qxz','qyz')

def xyz(s,phi):
    c=(1-s.square()).clamp_min(0).sqrt()
    return torch.stack(torch.broadcast_tensors(c*phi.cos(),c*phi.sin(),s),-1)

def directions(ny,nx,like,edges=False,latitude_grid="equal_area"):
    y=torch.arange(ny+int(edges),device=like.device,dtype=like.dtype)
    x=torch.arange(nx+int(edges),device=like.device,dtype=like.dtype)
    d=0 if edges else .5
    s=2*(y[:,None]+d)/ny-1
    if latitude_grid=="linear":
        grid=LatitudeGrid(ny,nx,latitude_grid)
        s=like.new_tensor(grid.edges if edges else grid.centers)[:,None]
    return xyz(s,2*math.pi*(x+d)/nx)

class Ellipsoid:
    """x^T A x + 2 c d^T x = c^2. Positive definite A and origin inside."""
    def __init__(self,mean,controls,unit,area=None,*,distortion=.10):
        if controls.shape!=(8,): raise ValueError("Eight shape controls required")
        if not 1.5<=mean<=3.5: raise ValueError("Mean radius outside [1.5,3.5]")
        # Orthonormal trace-free tensor basis. Norm limiter guarantees pointwise bounds.
        if not 0 <= distortion <= .6: raise ValueError("Expected distortion in [0, 0.6]")
        eps=distortion*torch.tanh((mean-1.5)/(.24*mean))*torch.tanh((3.5-mean)/(.24*mean))
        v=eps*controls/(1+controls.square().sum()).sqrt()
        self.d=v[:3]/math.sqrt(2)
        a,b,h,j,k=v[3:].unbind()
        t=b/math.sqrt(3)
        self.A=torch.eye(3,device=v.device,dtype=v.dtype)+torch.stack(
            (a-t,h,j,h,-a-t,k,j,k,2*t)).view(3,3)
        self.latitude_grid="linear" if area is not None else "equal_area"
        self.mean=mean
        self.c=mean/area_mean(self._ratio(unit),area)
    def _ratio(self,u):
        z=u@self.d
        return 1/(((u@self.A*u).sum(-1)+z.square()).sqrt()+z)
    def radius(self,u):
        return self.c*self._ratio(u)
    def outward(self,u):
        return self.radius(u)[...,None]*(u@self.A)+self.c*self.d
    def roots(self,foot,look):
        a=(look@self.A*look).sum(-1)
        b=(foot@self.A*look).sum(-1)+self.c*(look@self.d)
        g=(foot@self.A*foot).sum(-1)+2*self.c*(foot@self.d)-self.c.square()
        disc=b.square()-a*g
        good=disc>0
        w=torch.where(good,torch.where(good,disc,1.).sqrt(),0.)
        return (-b-w)/a,(-b+w)/a

def remap(values,loc):
    """Cubic Hermite interpolation along each log-r column, local centered slopes."""
    i=loc.floor().long().clamp(0,values.shape[0]-3)
    t=loc-i
    if values.ndim==loc.ndim+1:
        i=i[...,None].expand(*i.shape,values.shape[-1])
        t=t[...,None]
    x0=values.gather(0,(i-1).clamp_min(0))
    x1=values.gather(0,i)
    x2=values.gather(0,i+1)
    x3=values.gather(0,i+2)
    return x1+.5*t*(x2-x0+t*(2*x0-5*x1+4*x2-x3+t*(3*(x1-x2)+x3-x0)))

class Extension(PFSS):
    """Continue the original radial recurrence beyond the reference sphere."""
    def _spectrum(self,state,indices,radial=False,*,differences=False):
        coeff,a,b,ratio,denom,end,delta=state
        k=indices[:,None,None,None]
        transfer=((-k*a).exp()+ratio*(-end*a+(k-end)*b).exp())/denom
        z=((k-end)*b).clamp_max(70).exp()-(-end*b-k*a).exp()
        def order(x):return x.permute(2,1,0,3).unsqueeze(-2)
        packed=coeff[:,:,None]*order(transfer)+delta[:,:,None]*order(z)
        if not radial: packed=packed/self.lam[:,None,None,None,:]
        return self._angular_modes(packed,differences)

class ShapedPFSS(nn.Module):
    """Single-map solve, length units of R_sun. Radius array has shape (nr+1,ny+1,nx+1)."""
    def __init__(self,nlon=360,nlat=180,nr=48,*,degree=16,surface_factory=Ellipsoid,latitude_grid="equal_area",dtype=torch.float64,device='cpu'):
        super().__init__()
        self.latitude_grid=latitude_grid
        self.surface_factory=surface_factory
        self.base=PFSS(nlon,nlat,nr,latitude_grid=latitude_grid,dtype=dtype,device=device)
        self.ext=Extension(nlon,nlat,2*nr+6,latitude_grid=latitude_grid,dtype=dtype,device=device)
        self.nr=nr
        q=self.base.q
        self.register_buffer('cells',directions(nlat,nlon,q,latitude_grid=latitude_grid),persistent=False)
        self.register_buffer('edges',directions(nlat,nlon,q,True,latitude_grid),persistent=False)
        L=min(degree,nlon//2-1,nlat-1)
        modes=[(m,j,f) for m in range(L+1) for j in range(L+1-m)
               if m+j>0 for f in range(1+(m>0))]
        m,j,f=torch.tensor(modes,device=q.device).T
        for key,val in zip(['m','j','f'],[m,j,f]):self.register_buffer(key,val,persistent=False)
        # Oversample the polar caps because the eigenvectors use equal-area latitudes.
        iy=torch.linspace(0,nlat-1,min(3*L+1,nlat),device=q.device).round().long()
        if latitude_grid=="equal_area":
            iy=torch.cat((iy,torch.arange(min(5,nlat),device=q.device),nlat-1-torch.arange(min(5,nlat),device=q.device))).unique()
        ix=torch.arange(0,nlon,max(1,nlon//(3*L+1)),device=q.device)
        phi=(2*math.pi/nlon)*ix.to(dtype)[:,None]*m
        lat=q[m,:,j].T[iy]
        lon=torch.where(f==0,phi.cos(),-phi.sin())*torch.where(m==0,1.,2.)/nlon
        Y=(lat[:,None,:]*lon[None,:,:]).flatten(0,1)
        if latitude_grid=="linear":
            # Weight each sampled strip by its represented solid angle.
            cut=(iy[1:]+iy[:-1]+1)//2
            boundaries=torch.cat((iy[:1],cut,iy[-1:]+1))
            weights=self.base.s_edges[boundaries].diff().sqrt()
            self.register_buffer("row_weight",weights.repeat_interleave(len(ix))[:,None],persistent=False)
        self.register_buffer('Y',Y,persistent=False)
        self.register_buffer('points',self.cells[iy[:,None],ix].reshape(-1,3),persistent=False)

    def correction(self,state,h,surface):
        # Scalar potential is proportional to exp(-k*h)*(F[k+1]-F[k])/lambda.
        # For a sphere the difference vanishes at k=end. Solve for the
        # amplitude of a homogeneous radial transfer with F[0]=0.
        coeff,a,b,ratio,denom=state
        m,j,f=self.m,self.j,self.f
        end=self.nr-1
        aa=a[0,m,j]
        bb=b[0,m,j]
        la=self.base.lam[m,j]
        step=(surface.radius(self.points)/surface.mean).log()[:,None]
        d=step/h
        fac=torch.exp(-step)
        xp=(d*bb).exp()
        xm=(-d*aa).exp()
        weight=coeff[m,0,f,j]*(-end*aa).exp()*(-aa).expm1()/denom[0,m,j]/la
        rhs=(fac*self.Y*(xm-xp))@weight
        neg=(-end*(bb+aa)).exp()*(-aa).expm1()
        norm=(bb.expm1()-neg)/la
        mat=fac*self.Y*(xp*bb.expm1()-xm*neg)/(norm*la)
        # Free gauge absorbs the monopole of potential without introducing flux.
        mat=torch.cat((mat,self.Y.new_full((len(mat),1),1/(self.base.nlon*math.sqrt(self.base.nlat)))),1)
        if self.latitude_grid=="linear":
            mat=mat*self.row_weight
            rhs=rhs*self.row_weight[:,0]
        sol=torch.linalg.solve(mat.T@mat,-mat.T@rhs)
        delta=torch.zeros_like(coeff)
        delta[m,0,f,j]=sol[:-1]/norm
        return delta

    def normal(self,surf):
        u=self.edges
        s=u[...,2]
        phi=torch.linspace(0,2*math.pi,u.shape[1],dtype=u.dtype,device=u.device)
        n=surf.outward(u)
        nr=(n*u).sum(-1)
        nt=(n[...,0]*phi.cos()+n[...,1]*phi.sin())*s-n[...,2]*(1-s*s).clamp_min(0).sqrt()
        np_=n[...,1]*phi.cos()-n[...,0]*phi.sin()
        return torch.stack((torch.ones_like(nr),nt/nr,np_/nr),-1)

    def forward(self,magnetogram,rin,mean,controls,*,project=True):
        surf=self.surface_factory(mean,controls,self.cells,self.base.cell_area if self.latitude_grid=="linear" else None)
        _,_,h,state=self.base._prepare(magnetogram,mean/rin)
        for directions_ in (self.cells, self.edges):
            radii=surf.radius(directions_)
            if not (torch.isfinite(radii) & (radii > rin)).all():
                raise ValueError("Surface must enclose the inner boundary")
        if magnetogram.ndim != 2:
            raise ValueError("ShapedPFSS takes one two-dimensional map")
        delta=self.correction(state,h,surf)
        args=(*state,self.nr-1,delta)
        nr=self.nr
        def index(unit):
            return nr+(surf.radius(unit)/mean).log()/h
        end=index(self.edges)
        ec=index(self.cells)
        count=max(nr+3,int(torch.maximum(end.max(),ec.max()).detach().ceil())+3)
        if count>self.ext.nr:raise ValueError('Insufficient radial extension')
        grid=torch.cat([self.ext._grid_block(args,h,i,min(i+16,count)) for i in range(0,count,16)],1)[0]
        k=torch.arange(nr+1,device=h.device,dtype=h.dtype)
        indices=k[:,None,None]*(end/nr)
        field=remap(grid,indices)
        # Surface face values for the density law, with the same angular conventions.
        start=max(0,int(ec.min().detach().floor())-1)
        ids=torch.arange(start,count,device=h.device,dtype=h.dtype)
        faces=self.ext._synthesize(args,ids,True)[0]/(2*h*ids).exp()[:,None,None]
        br=remap(faces,ec[None]-start)[0]
        if project:
            # The spherical implementation uses an outer ghost cell for this
            # boundary value. Here impose the exact normal at the last nodes.
            field=torch.cat((field[:-1],field[-1:,...,:1]*self.normal(surf)),0)
        return Field(field,rin*(indices*h).exp()),br,surf


class ShapedTopology(TransportTopology):
    def __init__(self,nlon=360,nlat=180,nr=48,*,degree=16,latitude_grid="equal_area",dtype=torch.float64,device='cpu'):
        super().__init__(nlon,nlat,nr,latitude_grid=latitude_grid,dtype=dtype,device=device)
        self.shaped=ShapedPFSS(nlon,nlat,nr,degree=degree,latitude_grid=latitude_grid,dtype=dtype,device=device)

    def forward(self,magnetogram,rin,mean,controls):
        field,br,surf=self.shaped(magnetogram,rin,mean,controls)
        lr=(field.radii[-1,1::2,1::2]/rin).log()
        vol=self.transport(field.vectors,lr,surface=surf,rin=rin)
        return (vol,self.sheet(br),reversal_geometry(field.Br,self.latitude_grid)),surf

class ShapedSightlines(TransportSightlines):
    """Integrate along the two unequal exterior segments and the chord if present."""
    def forward(self,maps,rin,mean):
        state,surface=maps
        if surface.latitude_grid != self.latitude_grid:
            raise ValueError("Use the same latitude_grid for topology and sightlines")
        b=self.b[self.ix,None]
        if (b<rin).any():raise ValueError('line of sight crosses inner boundary')
        lo,hi=surface.roots(self.foot,self.look)
        a=torch.atan(lo[:,None]/b)
        z=torch.atan(hi[:,None]/b)
        limit=torch.acos(b/100.)
        t=(torch.arange(self.n,device=b.device,dtype=b.dtype)+.5)/self.n
        x,w=gauss(self.no,b)
        p=(x+1)*.5
        angles=torch.cat((a+(z-a)*t,a-(limit+a)*p,z+(limit-z)*p),-1)
        dt=torch.cat(((z-a).expand(-1,self.n)/self.n,(limit+a)*(.5*w),(limit-z)*(.5*w)),-1)
        r=b/angles.cos()
        u=self.foot[:,None]/b[...,None]*angles.cos()[...,None]+self.look[:,None]*angles.sin()[...,None]
        local=surface.radius(u)
        factor=self.density_factor(state,r,u[...,2],torch.atan2(u[...,1],u[...,0]),rin,local)
        signal=RSUN_CM*thomson(r,angles.sin(),u=.55 if self.polarized else .63,
                               polarized=self.polarized)*(r*r/b)*density(r)
        return (signal*dt*factor).sum(-1)
