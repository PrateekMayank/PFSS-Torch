"""Forward tracing in a volume whose upper radius varies with direction."""
from dataclasses import dataclass

import numpy as np
import torch

from . import CoronalHoles, _array, _codes, _physical, _seeds, _settings, _xyz
from ._rk import _local_radius, cartesian, direction, follow


@dataclass(frozen=True)
class SurfaceLines:
    """Paths in (solar radii, latitude degrees, Carrington longitude degrees)."""
    paths: tuple
    status: np.ndarray
    polarity: np.ndarray


def _geometry(surface):
    if hasattr(surface, "inverse_squared"):
        return _array(surface.inverse_squared)[[0, 2]]
    # Convert the degree-four graph to a Cartesian polynomial once for Numba.
    i = torch.arange(128, dtype=surface.mean.dtype, device=surface.mean.device)
    z = 1 - (2*i+1)/128
    t = (1-z*z).sqrt()
    phi = i * (np.pi*(3-np.sqrt(5)))
    u = torch.stack((t*phi.cos(), t*phi.sin(), z), -1)
    x, y, z = _array(u).T
    cols = [z**j for j in range(5)]
    for m in range(1, 5):
        for j in range(5-m):
            p = (x+1j*y)**m * z**j
            cols.extend([p.real, p.imag])
    mat = np.column_stack(cols)
    values = _array(surface.radius(u))
    coeff = np.linalg.lstsq(mat, values, rcond=None)[0]
    if not np.allclose((mat * coeff).sum(axis=1), values, rtol=1.e-11, atol=1.e-12):
        raise ValueError("Could not represent harmonic boundary for tracing.")
    return np.r_[-1., coeff]


def _prepare(s, step, limit):
    linear = s.magnetogram.latitude_grid == "linear"
    nodes = s.field.radii[-1]
    settings = _settings(len(s.field.radii)-1, nodes.min().item(), step, limit)
    field = cartesian(s.field.vectors.detach().cpu().numpy(), linear)
    return field, _geometry(s._surface), settings, linear


@torch.no_grad()
def trace(s, seeds, count, step, limit):
    field, g, (rss, h, scale, limit), linear = _prepare(s, step, limit)
    origin = s.magnetogram.lon0
    points = _seeds(seeds, count, float("inf"), origin)
    xyz = _xyz(points[:, 0], np.sin(np.radians(points[:, 1])), np.radians(points[:, 2]-origin))
    ends = np.empty((len(xyz), 2), dtype=int)
    paths = []
    buf = np.empty((limit+1, 3))
    for i, seed in enumerate(xyz):
        if not 1 < points[i, 0] < _local_radius(*seed, g):
            raise ValueError("Seeds must lie strictly inside the local shell.")
        pieces = []
        for j, sign in enumerate((-1, 1)):
            ends[i, j], k = follow(field, seed, h*sign, rss, scale, limit, buf, linear, g)
            pieces.append(buf[:k+1].copy())
        paths.append(_physical(np.vstack((pieces[0][:0:-1], pieces[1])), origin))
    status = _codes(ends)
    polarity = np.where(status == "open", ends[:, 1]-ends[:, 0], 0)
    return SurfaceLines(tuple(paths), status, polarity)


@torch.no_grad()
def holes(s, step, limit):
    field, g, (rss, h, scale, limit), linear = _prepare(s, step, limit)
    mag = s.magnetogram
    phi, sine = np.meshgrid(np.radians(mag.longitude-mag.lon0), np.sin(np.radians(mag.latitude)))
    xyz = _xyz(1+min(1.e-7, (rss-1)/10), sine, phi).reshape(-1, 3)
    ends = np.ones((len(xyz), 2), dtype=int)
    empty = np.empty((0, 3))
    polarity = np.zeros(len(xyz), dtype=np.int8)
    for i, seed in enumerate(xyz):
        a, b, c, valid = direction(field, *seed, scale, linear, g)
        if not valid:
            ends[i, 1] = -1
            continue
        sign = 1 if a*seed[0]+b*seed[1]+c*seed[2] > 0 else -1
        ends[i, 1], _ = follow(field, seed, h*sign, rss, scale, limit, empty, linear, g)
        if ends[i, 1] == 2:
            polarity[i] = sign
    status = _codes(ends).reshape(mag.shape)
    opened = status == "open"
    return CoronalHoles(opened, opened | (status == "closed"), polarity.reshape(mag.shape),
                        status, _array(mag.br), mag.lon0, mag.latitude_grid)
