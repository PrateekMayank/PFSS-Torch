"""One differentiable spherical PFSS configuration."""

from dataclasses import dataclass, field
from numbers import Integral

import torch

from .core import PFSS
from .magnetogram import Magnetogram
from .solution import Solution, _coordinate

RSUN_CM = 6.957e10


def _device(device, dtype):
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Use torch.float64 or torch.float32.")
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("Choose cpu, an available cuda device or mps.") from exc
    if dev.type == "mps":
        if dtype != torch.float32:
            raise ValueError("Use torch.float32 on MPS or select CPU for float64.")
        if not torch.backends.mps.is_available() or dev.index not in (None, 0):
            raise ValueError("MPS unavailable. Select device='cpu'.")
    elif dev.type == "cuda":
        if not torch.cuda.is_available() or (dev.index or 0) >= torch.cuda.device_count():
            raise ValueError("CUDA device unavailable. Select device='cpu'.")
    elif dev.type != "cpu":
        raise ValueError("Choose cpu, an available cuda device or mps.")
    return dev


@dataclass(frozen=True, eq=False, init=False)
class Model:
    """A snapshot of a radial Magnetogram or SunPy map and solver settings.

    rss is a scalar in solar radii. Rebuild after changing inputs or taking
    an optimizer step. Treat tensors as read-only. No volume is precomputed.
    """

    magnetogram: Magnetogram
    rss: torch.Tensor
    nr: int
    device: torch.device
    dtype: torch.dtype
    chunk_size: int
    _solver: PFSS = field(repr=False)

    def __init__(self, magnetogram, *, rss=2.5, nr=100, device="cpu",
                 dtype=torch.float64, chunk_size=16):
        if not isinstance(magnetogram, Magnetogram):
            if not hasattr(magnetogram, "meta"):
                raise TypeError("Use Magnetogram.from_array(br, unit=..., lon0=...) for arrays.")
            magnetogram = Magnetogram.from_sunpy(magnetogram)
        for name, value, lower in (("nr", nr, 2), ("chunk_size", chunk_size, 1)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f"{name} must be an integer >= {lower}.")
        dev = _device(device, dtype)
        mag = magnetogram._copy_to(device=dev, dtype=dtype)
        r = _coordinate(rss, mag.br, "rss").clone()
        if r.ndim or r <= 1:
            raise ValueError("rss must be a finite scalar greater than 1 solar radius.")
        ny, nx = mag.shape
        solver = PFSS(nx, ny, int(nr), latitude_grid=mag.latitude_grid, device=dev, dtype=dtype, chunk_size=int(chunk_size))
        object.__setattr__(self, "magnetogram", mag)
        object.__setattr__(self, "rss", r)
        object.__setattr__(self, "nr", solver.nr)
        object.__setattr__(self, "device", mag.br.device)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "chunk_size", solver.chunk_size)
        object.__setattr__(self, "_solver", solver)

    def solve(self) -> Solution:
        """Compute the direct radial source map. Interior products are on demand."""
        br = self._solver.source_surface(self.magnetogram.br, self.rss)
        return Solution(self, br)

    def open_flux(self) -> torch.Tensor:
        """Full unsigned open flux in Mx, including both polarities and moving area."""
        return self._solver.unsigned_open_flux(self.magnetogram.br, self.rss) * RSUN_CM**2

    def _at(self, magnetogram, rss):
        """Build a fresh snapshot with the same discrete settings."""
        return Model(magnetogram, rss=rss, nr=self.nr, device=self.device,
                     dtype=self.dtype, chunk_size=self.chunk_size)

    def sensitivity(self, observable, *, wrt=("magnetogram", "rss"),
                    radius=None, latitude=None, longitude=None, lmax=3, threshold=1e-6):
        """Differentiate a scalar at the current, pre-balance magnetogram and radius."""
        from .analysis import sensitivity
        return sensitivity(self, observable, wrt, radius, latitude, longitude, lmax, threshold)

    def fit_radius(self, *, target_open_flux, bounds=(1.6, 4.), rtol=1e-8, max_iter=30):
        """Match unsigned flux in Mx with a bounded derivative-based radius fit."""
        from .optimize import fit_radius
        return fit_radius(self, target_open_flux, bounds, rtol, max_iter)

    def constrained_perturbation(self, observable, *, constraint="open_flux", radius,
                                 latitude, longitude, amplitude, basis="harmonics",
                                 lmax=3, threshold=1e-6):
        """Maximize the first-order point response at fixed first-order open flux."""
        from .optimize import constrained_perturbation
        return constrained_perturbation(self, observable, constraint, radius, latitude,
                                        longitude, amplitude, basis, lmax, threshold)
