"""White-light total radiance and an axial orientation proxy. Distances in solar radii."""
import math
import numpy as np
import torch

SIGMA_T = 6.6524587321e-25  # cm^2
RSUN_CM = 6.957e10
PROFILES = {'Saito': ((1.36e6,2.14),(1.68e8,6.13)),
            'Leblanc': ((3.3e5,2.),(4.1e6,4.),(8.e7,6.)),
            'Baumbach-Allen': ((1.55e8,6.),(2.99e8,16.))}


def density(r, profile='Saito'):
    """Spherical empirical number density in cm^-3. A callable can supply its own law."""
    if callable(profile):
        return profile(r)
    return sum(a*r.pow(-p) for a,p in PROFILES[profile])


def gauss(n,like):
    x,w=np.polynomial.legendre.leggauss(n)
    return like.new_tensor(x),like.new_tensor(w)


def thomson(r, cos_chi, u=.63, order=12, *, polarized=False):
    """Finite solar disk kernel for total brightness or tangential minus radial pB in cm².

    Integrate the incident limb-darkened solar disk over its surface-normal
    cosine m. The azimuth average of 1+cos(scattering angle)^2 is analytic.
    The unit of radiance is the mean brightness of the unobscured disk.
    """
    x,w=gauss(order,r)
    m=(x+1)*.5
    inv_r2=r[...,None].pow(-2)
    sin2=(1-m*m)*inv_r2
    c2=cos_chi[...,None].square()
    if polarized:
        # Azimuthal mean of the tangential minus radial Thomson intensities.
        phase=(1-1.5*sin2)*(1-c2)
    else:
        phase=1+(1-sin2)*c2+.5*sin2*(1-c2)
    integral=(phase*(1-u+u*m)*m*inv_r2/torch.sqrt(1-sin2)*(.5*w)).sum(-1)
    return (3*SIGMA_T/8)/(1-u/3)*integral


def column(b,rss,n=64,profile='Saito',outer=100.,u=.63,order=12):
    """Ray impacts b. Return signed distances from closest approach, inner and
    summed outer radiances. Arrays are differentiable in b and source radius.
    Use midpoint integration in alpha=atan(s/b) inside, Gaussian outside.
    """
    if not n>0 or not (torch.all(b>1) and torch.all(b<rss) and rss<outer):
        raise ValueError('Require positive n and 1 < impact < rss < outer')
    b=b[...,None]
    end=torch.acos(b/rss)
    alpha=end*((torch.arange(n,dtype=b.dtype,device=b.device)+.5)*2/n-1)
    def weight(t):
        r=b/t.cos()
        return density(r,profile)*thomson(r,t.sin(),u,order)*(RSUN_CM*r**2/b)
    inner=weight(alpha)*(2*end/n)
    x,w=gauss(24,b)
    span=torch.acos(b/outer)-end
    # Same radial law on front and back. Exterior field is assumed radial.
    outer_sum=(weight(end+span*(x+1)*.5)*w*span).sum(-1)
    return b*alpha.tan(),inner,outer_sum


def axial(v,eps=1.e-4):
    """Spin-two encoding of an unoriented tangent with soft suppression near zero."""
    x,y=v.unbind(-1)
    return torch.stack(((x-y)*(x+y),2*x*y),-1)/(x*x+y*y+eps**2)[...,None]


def integrate(v,weights,exterior):
    """Weighted double-angle moment. exterior already includes fractional weight.

    This is a proxy for visible structure axes. It is not photon polarization.
    """
    return (axial(v)*weights[...,None]).sum(-2)+exterior


def axis_loss(q,target,eps=.01):
    """Smooth sin² angular error with neutral loss for a cancelling ensemble."""
    return .5*(1-(q*target).sum(-1)/(q.square().sum(-1)+eps**2).sqrt())


def orientation_error(q,target):
    """Acute degrees between double-angle encodings, neutral at exact cancellation."""
    cross=q[...,0]*target[...,1]-q[...,1]*target[...,0]
    a=.5*torch.atan2(cross.abs(),(q*target).sum(-1)).rad2deg()
    return torch.where(q.square().sum(-1)>0,a,45.)
