"""Optional, noninteractive map views. Import Matplotlib only on demand."""

import math
import numpy as np
import torch

from ..solution import _coordinate

_LABEL = {"br": r"$B_r$", "btheta": r"$B_\theta$", "bphi": r"$B_\phi$", "bmag": r"$|B|$"}
_INK = "#172e44"


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Install 'pfss-torch[plot]' to plot field maps.") from exc
    return plt


def _map(solution, radius, component):
    if component not in _LABEL:
        raise ValueError("Choose br, btheta, bphi or bmag.")
    m = solution.model
    r = _coordinate(radius, m.rss, "radius")
    if r.ndim or not (1 <= r <= m.rss):
        raise ValueError("Specify a scalar radius in [1, rss].")
    if r == 1 or r == m.rss:
        if component != "br":
            raise ValueError("Only br is available at the physical boundaries.")
        field = m.magnetogram.balanced_br if r == 1 else solution.source_surface_br
        nodes = False
    else:
        field = getattr(solution.shell(r), component)
        nodes = True
    return r.item(), field.detach().cpu().numpy().copy(), nodes


def _scale(z, *, photosphere):
    # A few strong active-region pixels can obscure the large-scale pattern.
    high = np.percentile(np.abs(z), 90 if photosphere else 99)
    if not high:
        return np.max(np.abs(z)) or 1.
    step = 10**(math.floor(math.log10(high)) - 1)
    return math.ceil(high / step) * step


def _draw(ax, data, lon0, component, title=None, neutral=False, linear=False):
    from matplotlib.colors import LinearSegmentedColormap

    r, z, nodes = data
    ny, nx = z.shape
    if nodes:
        # Interior grid nodes reach both poles and repeat the longitude seam.
        half_x, half_y = 180 / (nx - 1), 1 / (ny - 1)
        stats = z[1:-1, :-1]
    else:
        half_x = half_y = 0
        stats = z
    extent = (lon0 - half_x, lon0 + 360 + half_x, -1 - half_y, 1 + half_y)
    hi = _scale(stats, photosphere=(r == 1))
    lo = 0 if component == "bmag" else -hi
    cmap = "viridis" if lo == 0 else LinearSegmentedColormap.from_list(
        "polarity", ["#123966", "#2273a2", "#8cc7da", "#f8f9f5",
                     "#f4bb90", "#d45b40", "#8d2030"], N=257)
    image = ax.imshow(z, origin="lower", extent=extent, aspect="auto",
                      cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    if neutral and z.min() < 0 < z.max():
        x = lon0 + (np.arange(-1, nx + 1) + .5) * 360 / nx
        y = (np.arange(ny) + .5) * 2 / ny - 1
        ax.contour(x, y, np.pad(z, ((0, 0), (1, 1)), mode="wrap"),
                   levels=[0], colors=_INK, linewidths=.9)
    ax.set_xlim(lon0, lon0 + 360)
    ax.set_ylim(-1, 1)
    ax.set_xticks(lon0 + np.arange(0, 361, 60))
    ax.set_yticks([-1, -.5, 0, .5, 1], ["−90", "−45", "0", "45", "90"] if linear else ["−90", "−30", "0", "30", "90"])
    ax.set_xlabel("Carrington longitude (°)", color=_INK)
    ax.set_ylabel("Latitude (°)", color=_INK)
    ax.set_title(title or rf"{_LABEL[component]} at {r:g} $R_\odot$",
                 loc="left", color=_INK, weight="normal", pad=8)
    ax.tick_params(colors=_INK, labelsize=9, length=3)
    for spine in ax.spines.values():
        spine.set_color("#91a6b5")
    below, above = z.min() < lo, z.max() > hi
    extend = ("both" if above else "min") if below else ("max" if above else "neither")
    bar = ax.figure.colorbar(image, ax=ax, orientation="horizontal", shrink=.78,
                             pad=.065, aspect=36, extend=extend)
    bar.set_label(_LABEL[component] + " (G)", color=_INK)
    bar.ax.tick_params(labelsize=9, colors=_INK, length=2)
    bar.outline.set_linewidth(.45)


@torch.no_grad()
def plot_map(solution, *, radius, component="br", ax=None):
    plt = _pyplot()
    data = _map(solution, radius, component)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 4.65), layout="constrained")
    _draw(ax, data, solution.model.magnetogram.lon0, component, linear=solution.model.magnetogram.latitude_grid=="linear")
    return ax.figure, ax


@torch.no_grad()
def plot_maps(solution, *, radii, component="br", overview=False):
    plt = _pyplot()
    data = [_map(solution, radius, component) for radius in radii]
    if not data:
        raise ValueError("Supply at least one radius.")
    n = len(data)
    cols = min(n, 2 if n % 3 else 3)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout="constrained",
                             figsize=(min(16, 6.2 * cols), 3.95 * rows))
    for ax in axes.flat[n:]:
        ax.remove()
    axes = axes.ravel()[:n]
    for i, (ax, item) in enumerate(zip(axes, data)):
        title = None
        if overview:
            title = ("Balanced photosphere" if i == 0 else
                     rf"Source surface at {item[0]:g} $R_\odot$")
        _draw(ax, item, solution.model.magnetogram.lon0, component,
              linear=solution.model.magnetogram.latitude_grid=="linear", title=title, neutral=overview and i == 1)
    return fig, axes
