"""Empirical 3D corona anchored to one PFSS solution. Units are R_sun, G and cm^-3."""
import torch
from .scattering import density,thomson,gauss,RSUN_CM

NAMES=['log_gain','radial_tilt','closed','sheet','magnetic','latitude']
BOUNDS=[(-2.,2.),(-2.,2.),(0.,2.),(0.,2.),(0.,1.5),(-1.,1.)]


def features(r,s,closed,sheet,magnetic,rss=2.5):
    """Maps are sampled at each 3D location. s is sine latitude.
    The sheet rises toward the source surface. The tilt stops there and the
    inner magnetic and closed-field terms fade out continuously.
    """
    height=((rss-r)/(rss-1)).clamp(0,1)
    return torch.stack([torch.ones_like(r),(r.clamp_max(rss)/1.6).log(),
                        closed*(height*5).clamp_max(1),sheet*(1-height),
                        magnetic*height,1.5*s.square()-.5],-1)


def electron_density(r,features,coeff):
    """Local electron density in cm^-3, differentiable in the log-density parameters."""
    return density(r)*(features@coeff).exp()


def nodes(impact,n=64,no=24,rss=2.5,*,polarized=False,u=.63,allow_exterior=False):
    """Distances and finite-disk intensity per unit density at each node.
    Interior samples first, followed by the far and near exterior branches.
    """
    b=impact[:,None]
    if allow_exterior:
        if not torch.all((b>1)&(b<100)):
            raise ValueError('Impacts must be in (1,100) solar radii')
        # Grazing and exterior rays have zero interior weight. Avoid evaluating
        # acos at or above 1 even in the unused branch of the reverse pass.
        inside_mask=b<rss
        safe=torch.where(inside_mask,b/rss,torch.zeros_like(b))
        end=torch.where(inside_mask,torch.acos(safe),torch.zeros_like(b))
    else:
        if not torch.all((b>1)&(b<rss)):
            raise ValueError('Rays must intersect the PFSS shell outside the photosphere')
        end=torch.acos(b/rss)
    inside=end*((torch.arange(n,dtype=b.dtype,device=b.device)+.5)*2/n-1)
    x,w=gauss(no,b)
    span=torch.acos(b/100.)-end
    outside=end+span*(x+1)*.5
    t=torch.cat([inside,-outside,outside],dim=-1)
    dt=torch.cat([(end*2/n).expand_as(inside),span*w*.5,span*w*.5],dim=-1)
    r=b/t.cos()
    coeff=RSUN_CM*thomson(r,t.sin(),u=u,polarized=polarized)*(r*r/b)*dt
    return b*t.tan(),coeff


def synthesize(base,features,coeff):
    """base already includes the radial density. Return brightness and normalized contributions."""
    signal=base*(features@coeff).exp()
    intensity=signal.sum(-1)
    return intensity,signal/intensity[...,None]
