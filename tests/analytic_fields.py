"""Independent analytic fields and staggered integral identities."""
import math
import torch


def harmonic(degree, ns, nr, rss, tilt=0.0, *, latitude_grid="equal_area"):
    """Zonal harmonic rotated about y. Returns input, exact grid vectors, flux."""
    def basis(s, p):
        z = s * math.cos(tilt) + (1 - s**2).clamp_min(0).sqrt() * p.cos() * math.sin(tilt)
        if degree == 1:
            return z, torch.ones_like(z)
        if degree == 2:
            return 0.5 * (3 * z**2 - 1), 3*z
        if degree == 3:
            return 0.5 * (5 * z**3 - 3*z), 0.5*(15*z**2 - 3)
        raise ValueError("degree must be 1, 2 or 3")
    s = torch.linspace(-1, 1, ns+1, dtype=torch.float64)[:, None]
    p = torch.linspace(0, 2*math.pi, 2*ns+1, dtype=torch.float64)[None]
    mid = (s[:-1]+s[1:])/2
    if latitude_grid == "linear":
        s, mid = (s*math.pi/2).sin(), (mid*math.pi/2).sin()
    m, _ = basis(mid, (p[:, :-1]+p[:, 1:])/2)
    y, dy = basis(s, p)
    sn = (1-s**2).clamp_min(0).sqrt()
    yt = dy * (s * p.cos()*math.sin(tilt) - sn*math.cos(tilt))
    yp = -dy * p.sin()*math.sin(tilt)
    r = torch.linspace(0, math.log(rss), nr+1, dtype=torch.float64).exp()[:, None, None]
    l = degree
    den = l + (l+1)*rss**(2*l+1)
    c = (l*r**(l-1) + (l+1)*rss**(2*l+1)*r**(-l-2))/den
    d = (r**(l-1) - rss**(2*l+1)*r**(-l-2))/den
    # Integrals on [-1,1] of |P_l|.
    integral = {1: 1., 2: 4/(3*math.sqrt(3)), 3: 13/20}[degree]
    return m, torch.stack((c*y, d*yt, d*yp), -1), float(2*math.pi*integral*rss**2*c[-1])


def physics(faces, rss, *, latitude_grid="equal_area"):
    """Maximum absolute integral residuals, normalized by largest participating term."""
    br, bt, bp = faces
    nr, ns1, np_ = bt.shape
    s = torch.linspace(-1, 1, ns1, dtype=br.dtype, device=br.device)
    sc = (s[1:]+s[:-1])/2
    dp = 2*math.pi/np_
    h = math.log(rss)/nr
    r = (torch.arange(nr+1, dtype=br.dtype, device=br.device)*h).exp()[:, None, None]
    rc = (r[:-1]*r[1:]).sqrt()
    area = r.square().diff(dim=0)/2
    if latitude_grid == "linear":
        s, sc = (s*math.pi/2).sin(), (sc*math.pi/2).sin()
    fr = br * r.square() * (s.diff()[:,None]*dp)
    fs = -bt * area * (1-s**2).sqrt()[:, None] * dp
    fp = bp * area * s.asin().diff()[:, None]
    div = fr.diff(dim=0) + fs.diff(dim=1) + fp.diff(dim=2)
    # Dual-edge circulations in r, s and phi. Exclude degenerate polar edges.
    lr = br[1:-1] * r[1:-1] * (2*math.sinh(h/2))
    ls = -bt[:, 1:-1] * rc * sc.asin().diff()[:, None]
    lp = bp[:, :, :-1] * rc * (1-sc**2).sqrt()[:, None] * dp
    def dphi(x):
        return x - x.roll(1, -1)
    jr = lp.diff(dim=1) - dphi(ls)
    js = dphi(lr) - lp.diff(dim=0)
    jp = ls.diff(dim=0) - lr.diff(dim=1)
    def peak(*x):
        return max(float(t.abs().max()) for t in x)
    scale = peak(lr, ls, lp)
    return dict(divergence=peak(div)/peak(fr, fs, fp),
                curl_r=peak(jr)/scale, curl_s=peak(js)/scale, curl_phi=peak(jp)/scale,
                net_flux=peak(fr.sum((1, 2))/fr.abs().sum((1, 2))),
                outer_tangent=peak(bt[-1], bp[-1])/peak(br[-1]))
