"""Differentiable potential field source surface extrapolation."""

from ._version import __version__
from . import data
from .io import read
from .magnetogram import Magnetogram
from .model import Model
from .surfaces import solve_spheroid, solve_harmonic, SurfaceSolution, HarmonicSurface
from .analysis import Sensitivity
from .optimize import Perturbation, RadiusFit, FitStep
from .solution import Solution, Shell, Samples, Volume

from .tracing import CoronalHoles, FieldLines, Contour
from .controls import MagnetogramControls, Responses, balance
from .core import Field, PFSS

_EXPERIMENTAL = ("ShapedPFSS", "ShapedTopology", "ShapedSightlines", "Ellipsoid")
__all__ = ["solve_spheroid", "solve_harmonic", "SurfaceSolution", "HarmonicSurface",
           "Sensitivity", "Perturbation", "RadiusFit", "FitStep",
           "CoronalHoles", "FieldLines", "Contour",
           "Model", "Solution", "Shell", "Samples", "Volume",
           "Magnetogram", "read", "data", "PFSS", "Field", "MagnetogramControls", "Responses", "balance", *_EXPERIMENTAL]


def __getattr__(name):
    """Retain the original shaped-surface imports without eager loading."""
    if name in _EXPERIMENTAL:
        from . import experimental

        return getattr(experimental, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()).union(__all__))
