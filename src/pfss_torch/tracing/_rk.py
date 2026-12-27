"""Cartesian, normalized-field RK4 in solar radii, including exact sphere cuts."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
try:
    from numba import njit
except ImportError as exc:
    raise ImportError("Tracing requires Numba. Install 'pfss-torch[trace]'.") from exc


def cartesian(vectors, linear=False):
    """Convert local node vectors to a frame whose x axis is the map edge."""
    _, ny, nx, _ = vectors.shape
    s = np.linspace(-1., 1., ny)[:, None]
    if linear:
        s = np.sin(s*np.pi/2)
    t = np.sqrt(1 - s*s)
    p = np.arange(nx)[None, :] * (2 * np.pi / (nx-1))
    c, u = np.cos(p), np.sin(p)
    field = np.empty(vectors.shape, dtype=np.float64)
    for i, layer in enumerate(vectors):
        br, bt, bp = np.moveaxis(layer, -1, 0)
        field[i, ..., 0] = (br*t + bt*s)*c - bp*u
        field[i, ..., 1] = (br*t + bt*s)*u + bp*c
        field[i, ..., 2] = br*s - bt*t
    return field


@njit(cache=True)
def _surface_radius(x,y,z,g):
    if g[0] < 0:
        # Degree <=4 real spherical harmonic graph, grouped by order.
        v=g[1]+z*(g[2]+z*(g[3]+z*(g[4]+z*g[5])))
        re,im=x,y
        k=6
        for m in range(1,5):
            a=b=0.
            for j in range(4-m,-1,-1):
                a=a*z+g[k+2*j]
                b=b*z+g[k+2*j+1]
            v+=a*re+b*im
            k+=2*(5-m)
            re,im=x*re-y*im,x*im+y*re
        return v
    return 1/math.sqrt((x*x+y*y)*g[0] + z*z*g[1])


@njit(cache=True)
def _local_radius(x, y, z, shape):
    r = math.sqrt(x*x+y*y+z*z)
    return _surface_radius(x/r, y/r, z/r, shape)


@njit(cache=True)
def direction(field, x, y, z, scale, linear=False, shape=None):
    nr, ns, np_ = field.shape[0]-1, field.shape[1]-1, field.shape[2]-1
    r = math.sqrt(x*x + y*y + z*z)
    if shape is not None:
        scale = nr / math.log(_local_radius(x, y, z, shape))
    rho = min(float(nr), max(0., scale*math.log(r)))
    u = min(1., max(-1., z/r))
    if linear:
        u = math.asin(u)*(2/math.pi)
    s = (1 + u) * (ns * .5)
    phi = (math.atan2(y, x) * (np_ / (2*math.pi))) % np_
    k, j, i = min(int(rho), nr-1), min(int(s), ns-1), min(int(phi), np_-1)
    vx, vy, vz = 0., 0., 0.
    for a in range(2):
        for b in range(2):
            w = (1 - abs(rho-k-a)) * (1 - abs(s-j-b))
            for c in range(2):
                weight = w * (1 - abs(phi-i-c))
                vx += weight * field[k+a, j+b, i+c, 0]
                vy += weight * field[k+a, j+b, i+c, 1]
                vz += weight * field[k+a, j+b, i+c, 2]
    norm = math.sqrt(vx*vx + vy*vy + vz*vz)
    if norm < 1e-12 or not math.isfinite(norm):
        return 0., 0., 0., False
    return vx/norm, vy/norm, vz/norm, True


@njit(cache=True, nogil=True)
def follow(field, seed, h, rss, scale, limit, path, linear=False, shape=None):
    """Return boundary code and last index. Empty path enables endpoint-only use."""
    x, y, z = seed
    save = len(path) > 0
    if save:
        path[0] = seed
    for step in range(1, limit+1):
        a, b, c, ok1 = direction(field, x, y, z, scale, linear, shape)
        d, e, f, ok2 = direction(field, x+h*a/2, y+h*b/2, z+h*c/2, scale, linear, shape)
        g, i, j, ok3 = direction(field, x+h*d/2, y+h*e/2, z+h*f/2, scale, linear, shape)
        k, m, n, ok4 = direction(field, x+h*g, y+h*i, z+h*j, scale, linear, shape)
        if not (ok1 and ok2 and ok3 and ok4):
            return -1, step-1
        dx = (a + 2*d + 2*g + k)*(h/6)
        dy = (b + 2*e + 2*i + m)*(h/6)
        dz = (c + 2*f + 2*j + n)*(h/6)
        aa = dx*dx + dy*dy + dz*dz
        if aa < 1e-22:
            return -1, step-1
        X, Y, Z = x+dx, y+dy, z+dz
        r2 = X*X + Y*Y + Z*Z
        if shape is not None:
            rss = _local_radius(X, Y, Z, shape)
        if r2 <= 1 or r2 >= rss*rss:
            inner = r2 <= 1
            if save:
                bb = x*dx + y*dy + z*dz
                cc = x*x + y*y + z*z - (1. if inner else rss*rss)
                root = math.sqrt(max(bb*bb-aa*cc, 0.))
                t = min(1., max(0., (-bb + (-root if inner else root))/aa))
                if shape is not None and not inner:
                    lo, hi = 0., 1.
                    for _ in range(32):
                        mid = (lo + hi)/2
                        u, v, w = x+mid*dx, y+mid*dy, z+mid*dz
                        if u*u+v*v+w*w >= _local_radius(u,v,w,shape)**2:
                            hi = mid
                        else:
                            lo = mid
                    t = hi
                path[step, 0] = x+t*dx
                path[step, 1] = y+t*dy
                path[step, 2] = z+t*dz
            return (1 if inner else 2), step
        x, y, z = X, Y, Z
        if save:
            path[step, 0], path[step, 1], path[step, 2] = x, y, z
    return -2, limit


@njit(cache=True, nogil=True)
def classify(field, seeds, rss, h, scale, limit, linear=False):
    codes = np.empty(len(seeds), dtype=np.int8)
    empty = np.empty((0, 3))
    for q in range(len(seeds)):
        x, y, z = seeds[q]
        a, b, c, ok = direction(field, x, y, z, scale, linear)
        br = x*a + y*b + z*c
        if not ok or abs(br) < 1e-14:
            codes[q] = -1 if not ok else -3
        else:
            codes[q] = follow(field, seeds[q], h if br > 0 else -h, rss,
                              scale, limit, empty, linear)[0]
    return codes


def mask(field, seeds, rss, h, scale, limit, linear=False):
    """Distribute short strips across a bounded CPU pool without grid copies."""
    args = (rss, h, scale, limit, linear)
    if len(seeds) < 2048:
        return classify(field, seeds, *args)
    classify(field, seeds[:1], *args)
    with ThreadPoolExecutor(max_workers=4) as pool:
        strips = np.array_split(seeds, 80)
        return np.concatenate(list(pool.map(lambda p: classify(field, p, *args), strips)))
