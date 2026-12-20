"""Full-sphere latitude metrics. s always denotes the physical sine of latitude."""
from dataclasses import dataclass
import math

import numpy as np
import torch


def validate_grid(name):
    if name not in ("equal_area", "linear"):
        raise ValueError("latitude_grid must be 'equal_area' or 'linear'")
    return name


@dataclass(frozen=True)
class LatitudeGrid:
    nlat: int
    nlon: int
    latitude_grid: str = "equal_area"

    def __post_init__(self):
        validate_grid(self.latitude_grid)
        if self.nlat < 2 or self.nlon < 1:
            raise ValueError("Invalid angular dimensions")

    @property
    def edges(self):
        u = np.linspace(-1., 1., self.nlat+1)
        return u if self.latitude_grid == "equal_area" else np.sin(u * (math.pi/2))

    @property
    def centers(self):
        d = 1/self.nlat
        u = np.linspace(-1+d, 1-d, self.nlat)
        return u if self.latitude_grid == "equal_area" else np.sin(u * (math.pi/2))

    @property
    def solid_angle(self):
        """Per-pixel area in steradians as a broadcastable (nlat, 1) array."""
        if self.latitude_grid == "equal_area":
            return np.full((self.nlat, 1), 4*math.pi/(self.nlat*self.nlon))
        return np.diff(self.edges)[:, None]*(2*math.pi/self.nlon)


def area_mean(x, area=None, *, keepdim=False):
    """Mean over the last two axes, with area per pixel of shape (ny, 1)."""
    if area is None:
        return x.mean((-2, -1), keepdim=keepdim)
    return (x*area).sum((-2, -1), keepdim=keepdim)/(area.sum()*x.shape[-1])


def latitude_coordinate(s, latitude_grid):
    """Map physical sine latitude to the uniform interpolation axis [-1,1]."""
    if validate_grid(latitude_grid) == "equal_area":
        return s
    # At the exact poles use a constant branch to avoid an infinite asin VJP.
    pole = s.abs() >= 1
    return torch.where(pole, s.sign(), torch.where(pole, 0., s).asin()*(2/math.pi))
