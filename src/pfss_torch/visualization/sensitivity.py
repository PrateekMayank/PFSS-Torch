"""Matplotlib views of detached derivatives and radius optimization diagnostics."""

import numpy as np

from . import _pyplot, _INK


def _scale(values):
    peak = float(np.max(np.abs(values)))
    exponent = int(np.floor(np.log10(peak))) if peak else 0
    return (10.**exponent, f"× $10^{{{exponent}}}$ ") if abs(exponent) >= 3 else (1., "")


def _style(ax):
    ax.set_axisbelow(True)
    ax.tick_params(colors=_INK, length=3, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#a2b3c1")


def plot_sensitivity(result, kind, ax):
    if kind is None:
        kind = "magnetogram" if result.magnetogram is not None else "harmonics"
    if kind not in ("magnetogram", "harmonics") or getattr(result, kind) is None:
        raise ValueError("Request magnetogram or harmonics for plotting. Use summary() for rss.")
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(7.4, 4.45), layout="constrained")
    ref = result.reference
    unit = result.units[kind]
    label = {"open_flux": "Unsigned open flux", "bphi_normalized": "Normalized azimuthal field",
             "br": "Radial field", "bphi": "Azimuthal field", "btheta": "Southward field",
             "bmag": "Field magnitude"}.get(ref["observable"], ref["observable"])
    if "radius" in ref:
        label += f" at {ref['radius']:g} R☉"
    ax.set_title(label, loc="left", weight="normal", pad=9, color=_INK)
    if kind == "magnetogram":
        values = result.magnetogram.cpu().numpy()
        factor, prefix = _scale(values)
        limit = np.percentile(np.abs(values), 99.5) or np.abs(values).max() or 1.
        lon = ref["lon0"]
        image = ax.imshow(values/factor, origin="lower", extent=(lon, lon+360, -1, 1),
                          aspect="auto", cmap="RdBu_r", interpolation="nearest",
                          vmin=-limit/factor, vmax=limit/factor)
        if "radius" in ref:
            x = (ref["longitude"] - lon) % 360 + lon
            ax.scatter(x, ref["latitude"]/90 if ref.get("latitude_grid")=="linear" else np.sin(np.deg2rad(ref["latitude"])), marker="P", c=_INK,
                       s=85, linewidths=1, edgecolor="white")
        ax.set_xticks(lon + np.arange(0, 361, 60))
        ax.set_yticks([-1, -.5, 0, .5, 1], ["−90", "−45", "0", "45", "90"] if ref.get("latitude_grid")=="linear" else ["−90", "−30", "0", "30", "90"])
        ax.set(xlabel="Carrington longitude (°)", ylabel="Latitude (°)")
        below, above = values.min() < -limit, values.max() > limit
        extend = ("both" if above else "min") if below else ("max" if above else "neither")
        bar = ax.figure.colorbar(image, ax=ax, orientation="horizontal",
                                 fraction=.07, pad=.09, shrink=.78, aspect=36, extend=extend)
        bar.set_label(f"Pixel derivative ({prefix}{unit})")
        bar.ax.tick_params(labelsize=9)
    else:
        names = list(result.harmonics)
        values = np.array([v.item() for v in result.harmonics.values()])
        factor, prefix = _scale(values)
        ax.bar(np.arange(len(names)), values/factor,
               color=np.where(values >= 0, "#c74d30", "#226ba0"), width=.74)
        ax.axhline(0, lw=.8, color=_INK)
        ax.set_xticks(range(len(names)), names, rotation=55, ha="right")
        ax.set(ylabel=f"Derivative ({prefix}{unit})", xlabel="Real harmonic coefficient")
        ax.grid(axis="y", color="#e1e7ec")
    _style(ax)
    return ax.figure, ax


def plot_history(fit):
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    steps = np.arange(len(fit.history))
    values = [t.rss for t in fit.history]
    residuals = np.abs([t.residual for t in fit.history])
    for ax in axes:
        _style(ax)
        ax.grid(axis="y", color="#e1e7ec")
        ax.set_xlabel("Step")
        ax.set_xticks(steps[::max(1, len(steps)//10)])
    axes[0].plot(steps, values, "o-", color="#007a78")
    axes[0].set_ylabel("Source radius (R☉)")
    axes[1].plot(steps, residuals, "o-", color="#c74d30")
    if np.all(residuals > 0):
        axes[1].set_yscale("log")
    elif np.any(residuals > 0):
        axes[1].set_yscale("symlog", linthresh=min(residuals[residuals > 0]))
    axes[1].set_ylabel("Absolute fractional flux error")
    fig.suptitle(f"Radius fit · {fit.status.replace('_', ' ')}", color=_INK)
    return fig, axes
