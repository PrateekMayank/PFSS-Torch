"""Orthographic rendering of physical paths with solar occultation."""

import numpy as np

from . import _pyplot, _INK
from ..tracing import _xyz


def plot_holes(holes, background):
    if background not in ("magnetogram", None):
        raise ValueError("Choose background='magnetogram' or None.")
    plt = _pyplot()
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(9.5, 4.9), layout="constrained")
    lon = holes.lon0
    extent = (lon, lon+360, -1, 1)
    if background:
        lim = np.percentile(abs(holes.magnetogram), 90) or 1.
        ax.imshow(holes.magnetogram, extent=extent, origin="lower", cmap="Greys_r",
                  vmin=-lim, vmax=lim, interpolation="nearest", aspect="auto", alpha=.56)
    ny, nx = holes.open.shape
    colors = {1: "#cf3b24", -1: "#0068b0"}
    x = lon + (np.arange(-1, nx+1)+.5)*360/nx
    y = (np.arange(ny)+.5)*2/ny-1
    for sign, color in colors.items():
        region = holes.open & (holes.polarity == sign)
        if not region.any():
            continue
        a = np.ma.masked_where(~np.pad(holes.valid, ((0, 0), (1, 1)), mode="wrap"),
                               np.pad(region.astype(float), ((0, 0), (1, 1)), mode="wrap"))
        ax.contourf(x, y, a, levels=[.5, 1.5], colors=[color], alpha=.55, corner_mask=False)
        ax.contour(x, y, a, levels=[.5], colors=[color], linewidths=1, corner_mask=False)
    labels = [Patch(color=colors[1], label="Open +"), Patch(color=colors[-1], label="Open −")]
    if (~holes.valid).any():
        j, i = np.where(~holes.valid)
        ax.scatter(lon+(i+.5)*360/nx, (j+.5)*2/ny-1, s=10, c="#54276e", marker="x")
        labels.append(Patch(color="#54276e", label="Unresolved"))
    ax.set(xlim=(lon, lon+360), ylim=(-1, 1), ylabel="Latitude (°)",
           xlabel="Carrington longitude (°)", xticks=lon+np.arange(0, 361, 60))
    ax.set_yticks([-1, -.5, 0, .5, 1], ["−90", "−45", "0", "45", "90"] if holes.latitude_grid=="linear" else ["−90", "−30", "0", "30", "90"])
    ax.set_title("Open photospheric footpoints", loc="left", pad=12, color=_INK)
    ax.legend(handles=labels, frameon=False, ncol=len(labels), loc="lower right",
              bbox_to_anchor=(1, 1), borderaxespad=.2, fontsize=9)
    return fig, ax


def _camera(lon, lat):
    if not np.isfinite([lon, lat]).all() or abs(lat) > 90:
        raise ValueError("Supply finite viewing angles and latitude within ±90 degrees.")
    p, b = np.deg2rad([lon, lat])
    east = [-np.sin(p), np.cos(p), 0]
    pole = [-np.sin(b)*np.cos(p), -np.sin(b)*np.sin(p), np.cos(b)]
    view = [np.cos(b)*np.cos(p), np.cos(b)*np.sin(p), np.sin(b)]
    return np.array([east, pole, view])


def _surface(lines, camera, size=640):
    # Invert the orthographic projection onto the visible hemisphere.
    xy = np.linspace(-1, 1, size)
    x, y = np.meshgrid(xy, xy)
    z = np.sqrt(np.maximum(0., 1-x*x-y*y))
    u, v, w = np.moveaxis(np.einsum("...j,jk->...k", np.stack((x, y, z), -1), camera), -1, 0)
    lon = (np.rad2deg(np.arctan2(v, u)) - lines.lon0) % 360
    br = lines.magnetogram
    ny, nx = br.shape
    i = (lon*nx/360).astype(int) % nx
    if lines.latitude_grid=="linear":
        w = np.arcsin(np.clip(w,-1,1))*(2/np.pi)
    j = np.clip(((w+1)*ny/2).astype(int), 0, ny-1)
    scale = np.percentile(abs(br), 90) or 1.
    b = np.clip(br[j, i]/scale, -1., 1.)
    tint = np.where((b > 0)[..., None], [1., .44, .28], [.1, .46, .86])
    color = [.44, .50, .58] + np.abs(b[..., None])*(tint - [.44, .50, .58])
    color *= (.47 + .48*z + .12*y - .06*x)[..., None]
    return np.dstack([np.clip(color, 0., 1.), (x*x+y*y <= 1)])


def _paths(lines):
    for path, valid, opened, sign in zip(lines.paths, lines.valid, lines.is_open, lines.polarity):
        if valid and (not opened or sign):
            r, lat, lon = path.T
            yield _xyz(r, np.sin(np.deg2rad(lat)), np.deg2rad(lon)), (int(sign) if opened else 0)


def plot_lines(lines, longitude, latitude, ax):
    """Project actual 3D paths into the specified view, hiding far-side segments."""
    plt = _pyplot()
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle
    camera = _camera(longitude, latitude)
    bg = "#081729"
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 7.7), facecolor=bg, layout="constrained")
    fig = ax.figure
    ax.set_facecolor(bg)
    rss = lines.rss
    span = 1.035*rss
    ax.set(xlim=(-span, span), ylim=(-span, span), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.add_patch(Circle((0, 0), rss, facecolor="#0b2036", edgecolor="#506884",
                        linewidth=.7, linestyle=(0, (3, 5)), zorder=0))
    ax.imshow(_surface(lines, camera), extent=(-1, 1, -1, 1), origin="lower", zorder=2)
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#ccd6df", alpha=.8, lw=.85, zorder=2))
    colors = {0: "#ffe9b2", 1: "#ff805e", -1: "#54dafa"}
    groups = {(front, k): [] for front in (False, True) for k in colors}
    for path, k in _paths(lines):
        projected = np.einsum("vj,kj->vk", path, camera)
        front = projected[:, 2] >= 0
        start = 0
        for stop in [*np.flatnonzero(np.diff(front)), len(front)-1]:
            groups[front[start], k].append(projected[start:stop+2, :2])
            start = stop+1
    for (front, k), pieces in groups.items():
        alpha = (.74 if k else .56) if front else (.41 if k else .32)
        ax.add_collection(LineCollection(pieces, colors=colors[k], linewidths=.93 if k else .66,
                                         alpha=alpha, zorder=3 if front else 1))
    handles = [Line2D([], [], color=colors[key], lw=2, label=name)
               for key, name in [(1, "Open +"), (-1, "Open −"), (0, "Closed")]]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, 0),
              frameon=False, labelcolor="#92aec6", ncol=3, fontsize=10)
    return fig, ax
