"""Forward topology diagnostics in physical Carrington coordinates."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch


@dataclass(frozen=True, eq=False)
class Contour:
    """One seam-joined source-surface neutral curve in degrees."""
    longitude: np.ndarray
    latitude: np.ndarray
    radius: float


@dataclass(frozen=True, eq=False)
class CoronalHoles:
    """Connectivity at photospheric pixel centers. Use valid before negating open."""
    open: np.ndarray
    valid: np.ndarray
    polarity: np.ndarray
    status: np.ndarray
    magnetogram: np.ndarray
    lon0: float
    latitude_grid: str = "equal_area"

    def plot(self, background="magnetogram"):
        """Overlay positive and negative open-region boundaries on the input."""
        from ..visualization.topology import plot_holes
        return plot_holes(self, background)


@dataclass(frozen=True, eq=False)
class FieldLines:
    """Paths in (radius, latitude, longitude), ordered along the field."""
    paths: tuple
    footpoints: np.ndarray
    footpoint_valid: np.ndarray
    is_open: np.ndarray
    valid: np.ndarray
    polarity: np.ndarray
    expansion_factor: np.ndarray
    expansion_status: np.ndarray
    status: np.ndarray
    endpoints: np.ndarray
    seeds: np.ndarray
    magnetogram: np.ndarray
    lon0: float
    rss: float
    latitude_grid: str = "equal_area"

    def __len__(self):
        return len(self.paths)

    def write_html(self, path, *, longitude=0., latitude=20., overwrite=False):
        """Write a self-contained, rotatable offline viewer of the traced paths."""
        from ..visualization.viewer import write_html
        write_html(self, path, longitude, latitude, overwrite)

    def plot_3d(self, *, longitude=0., latitude=20., ax=None):
        """Render magnetic paths and a textured solar sphere. Angles are degrees."""
        from ..visualization.topology import plot_lines
        return plot_lines(self, longitude, latitude, ax)


def _array(x):
    return x.detach().cpu().double().numpy().copy()


def _xyz(radius, s, phi):
    t = np.sqrt(np.maximum(0., 1-s*s))
    return np.stack([t*np.cos(phi), t*np.sin(phi), s], -1) * np.asarray(radius)[..., None]


def _physical(xyz, lon0):
    r = np.linalg.norm(xyz, axis=-1)
    lat = np.rad2deg(np.arctan2(xyz[..., 2], np.hypot(xyz[..., 0], xyz[..., 1])))
    lon = (np.rad2deg(np.arctan2(xyz[..., 1], xyz[..., 0])) + lon0) % 360
    return np.stack((r, lat, lon), -1)


def _codes(ends):
    a, b = ends.T
    status = np.full(len(a), "invalid_endpoint", dtype="U18")
    status[(a == 1) & (b == 1)] = "closed"
    status[((a == 1) & (b == 2)) | ((a == 2) & (b == 1))] = "open"
    status[(a == -2) | (b == -2)] = "integration_limit"
    status[(a == -1) | (b == -1)] = "weak_field"
    return status


def _settings(nr, rss, step_size, max_steps):
    if step_size is None:
        step_size = min(.003, (rss-1)/20)
    if not np.isscalar(step_size) or not np.isfinite(step_size) or not 0 < step_size < min(1., rss-1):
        raise ValueError("step_size must be positive and smaller than 1 and rss - 1.")
    if max_steps is None:
        max_steps = min(100000, int(np.ceil(max(12., 4*rss)/step_size)))
    if isinstance(max_steps, bool) or not isinstance(max_steps, Integral) or max_steps < 1:
        raise ValueError("Use a positive integer max_steps per branch.")
    return rss, float(step_size), nr/np.log(rss), int(max_steps)


def _holes(field, br, lon0, settings, latitude_grid="equal_area"):
    from ._rk import mask
    ny, nx = br.shape
    phi, s = np.meshgrid((np.arange(nx)+.5)*(2*np.pi/nx), (np.arange(ny)+.5)*(2/ny)-1)
    if latitude_grid=="linear":
        s = np.sin(s*np.pi/2)
    xyz = _xyz(1., s, phi).reshape(-1, 3)
    ends = mask(field, xyz, *settings, linear=latitude_grid=="linear")
    status = _codes(np.column_stack([np.ones_like(ends), ends])).reshape(br.shape)
    opened = status == "open"
    valid = opened | (status == "closed")
    polarity = np.where(opened, np.sign(br), 0).astype(np.int8)
    return CoronalHoles(opened, valid, polarity, status, br, lon0, latitude_grid)


@torch.no_grad()
def coronal_holes(solution, step_size, max_steps):
    from ._rk import cartesian
    model = solution.model
    mag = model.magnetogram
    settings = _settings(model.nr, model.rss.item(), step_size, max_steps)
    field = cartesian(solution.grid().vectors.cpu().numpy(), mag.latitude_grid=="linear")
    return _holes(field, _array(mag.balanced_br), mag.lon0, settings, mag.latitude_grid)


def _seeds(seeds, n_seeds, rss, lon0):
    if isinstance(seeds, str):
        if seeds != "uniform":
            raise ValueError("Supply 'uniform' or rows of (radius, latitude, longitude).")
        if isinstance(n_seeds, bool) or not isinstance(n_seeds, Integral) or n_seeds < 1:
            raise ValueError("n_seeds must be a positive integer.")
        idx = np.arange(n_seeds)
        s = 1 - 2*(idx + .5)/n_seeds
        lon = (lon0 + np.rad2deg(idx*np.pi*(3 - np.sqrt(5)))) % 360
        r = np.full(n_seeds, 1 + min(1e-5, (rss-1)/10))
        return np.column_stack([r, np.rad2deg(np.arcsin(s)), lon])
    if isinstance(seeds, torch.Tensor):
        if seeds.is_complex():
            raise TypeError("Seeds must be real.")
        seeds = _array(seeds)
    if np.ma.is_masked(seeds):
        raise ValueError("Supply complete unmasked seed coordinates.")
    seeds = np.asarray(seeds)
    if seeds.dtype.kind not in "iuf" or seeds.ndim != 2 or seeds.shape[1] != 3 or not len(seeds):
        raise ValueError("Use nonempty rows of (radius, latitude, longitude).")
    seeds = seeds.astype(float)
    if (not np.isfinite(seeds).all() or np.any(np.abs(seeds[:, 1]) > 90)
            or np.any((seeds[:, 0] < 1) | (seeds[:, 0] > rss))):
        raise ValueError("Use finite seeds, 1 <= radius <= rss and -90 <= latitude <= 90.")
    seeds[:, 2] %= 360
    return seeds


def _interpolate(br, points, lon0, linear=False):
    """Bilinear radial faces. Wrap longitude and clamp to extreme latitude centers."""
    ny, nx = br.shape
    x = ((points[:, 2] - lon0) % 360) * (nx/360) - .5
    y = np.clip((1 + (points[:, 1]/90 if linear else np.sin(np.deg2rad(points[:, 1])))) * ny/2 - .5, 0, ny-1)
    j, i = np.floor(y).astype(int), np.floor(x).astype(int)
    dx, dy = x-i, y-j
    def row(k):
        return (1-dx)*br[k, i % nx] + dx*br[k, (i+1) % nx]
    return (1-dy)*row(j) + dy*row(np.minimum(j+1, ny-1))


def _trace(field, points, br, source, lon0, settings, latitude_grid="equal_area"):
    linear = latitude_grid=="linear"
    from ._rk import direction, follow
    rss, h, scale, limit = settings
    xyz = _xyz(points[:, 0], np.sin(np.deg2rad(points[:, 1])),
               np.deg2rad((points[:, 2] - lon0) % 360))
    paths = []
    labels = np.empty((len(xyz), 2), dtype=np.int8)
    endpoints = np.empty((len(xyz), 2, 3))
    buffers = np.empty((2, limit+1, 3))
    for q, seed in enumerate(xyz):
        r = points[q, 0]
        boundary = 1 if r == 1 else (2 if r == rss else 0)
        if boundary:
            a, b, c, ok = direction(field, *seed, scale, linear)
            radial = a*seed[0] + b*seed[1] + c*seed[2]
        count = [0, 0]
        for side, sign in enumerate((-1, 1)):
            buffers[side, 0] = seed
            if boundary and (not ok or abs(radial) < 1e-14):
                labels[q, side] = -1 if not ok else -3
            elif boundary and ((sign*radial > 0) == (boundary == 2)):
                labels[q, side] = boundary
            else:
                labels[q, side], count[side] = follow(
                    field, seed, sign*h, rss, scale, limit, buffers[side], linear)
        path = _physical(np.concatenate([buffers[0, count[0]:0:-1],
                                         buffers[1, :count[1]+1]]), lon0)
        for side, index in enumerate((0, -1)):
            if labels[q, side] > 0:
                path[index, 0] = 1 if labels[q, side] == 1 else rss
        endpoints[q] = path[[0, -1]]
        paths.append(path)

    status = _codes(labels)
    opened = status == "open"
    valid = opened | (status == "closed")
    feet = (labels == 1) & valid[:, None]
    footpoints = np.where(feet[..., None], endpoints, np.nan)
    photosphere = endpoints[feet & opened[:, None]]
    outer = endpoints[(labels == 2) & opened[:, None]]
    inner_br = _interpolate(br, photosphere, lon0, linear)
    outer_br = _interpolate(source, outer, lon0, linear)
    polarity = np.zeros(len(status), dtype=np.int8)
    polarity[opened] = np.sign(inner_br).astype(np.int8)
    expansion = np.full(len(status), np.nan)
    reason = status.copy()
    good = (np.abs(outer_br) > 1e-12) & (np.abs(inner_br) > 1e-12)
    ids = np.flatnonzero(opened)[good]
    reason[opened] = "weak_boundary"
    reason[ids] = "ok"
    expansion[ids] = np.abs(inner_br[good])/(rss**2*np.abs(outer_br[good]))
    return FieldLines(tuple(paths), footpoints, feet, opened, valid, polarity,
                      expansion, reason, status, endpoints, points, br, lon0, rss, latitude_grid)


@torch.no_grad()
def trace(solution, seeds, n_seeds, step_size, max_steps):
    from ._rk import cartesian
    m = solution.model
    mag = m.magnetogram
    settings = _settings(m.nr, m.rss.item(), step_size, max_steps)
    points = _seeds(seeds, n_seeds, settings[0], mag.lon0)
    field = cartesian(solution.grid().vectors.cpu().numpy(), mag.latitude_grid=="linear")
    return _trace(field, points, _array(mag.balanced_br),
                  _array(solution.source_surface_br), mag.lon0, settings, mag.latitude_grid)


def _periodic_contours(z, lon0, level):
    """Join crossing segments on a one-period strip with a duplicate first column."""
    try:
        from contourpy import contour_generator
    except ImportError as exc:
        raise ImportError("Install 'pfss-torch[trace]' for contours.") from exc
    ny, nx = z.shape
    x = lon0 + (np.arange(nx+1)+.5)*(360/nx)
    y = (np.arange(ny)+.5)*(2/ny)-1
    extended = np.ma.concatenate([z, z[:, :1]], axis=1)
    parts = contour_generator(x=x, y=y, z=extended, corner_mask=False).lines(level)
    while parts:
        curve = parts.pop()
        # A contour can cross the seam repeatedly or wind all the way around.
        for _ in range(2):
            curve = curve[::-1]
            while True:
                end = curve[-1]
                # The last appended segment can lie one or more turns away.
                last = curve[-2, 0] if len(curve) > 1 else end[0]
                other = x[-1] if last > end[0] else x[0]
                if abs((end[0]-x[0]+180) % 360 - 180) > 1e-8:
                    break
                hit = next(((i, j) for i, piece in enumerate(parts) for j in (0, -1)
                            if abs(piece[j, 0]-other) < 1e-8 and abs(piece[j, 1]-end[1]) < 1e-10), None)
                if hit is None:
                    break
                i, j = hit
                piece = parts.pop(i)
                if j == -1:
                    piece = piece[::-1]
                piece = piece.copy()
                piece[:, 0] += end[0] - piece[0, 0]
                curve = np.concatenate([curve, piece[1:]])
        curve[:, 0] -= 360 * np.floor((curve[0, 0]-lon0)/360)
        yield curve


def neutral_line(solution):
    z = _array(solution.source_surface_br)
    if not z.min() < 0 < z.max():
        return ()
    lon0 = solution.model.magnetogram.lon0
    linear = solution.model.magnetogram.latitude_grid == "linear"
    return tuple(Contour(p[:, 0], p[:,1]*90 if linear else np.rad2deg(np.arcsin(p[:, 1])),
                         solution.model.rss.item())
                 for p in _periodic_contours(z, lon0, 0.) if len(p) > 1)
