"""One full-Sun radial magnetogram on a Carrington grid."""

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import ClassVar, Mapping

import numpy as np
import torch

from .grid import LatitudeGrid, validate_grid, area_mean
from .controls import balance
from .controls.adjustments import Adjustments


def _array(br):
    """Copy without aliasing user data or severing the autograd graph."""
    if isinstance(br, torch.Tensor):
        if br.layout != torch.strided or not br.is_floating_point():
            raise TypeError("Supply a dense real floating-point tensor.")
        return br.clone()
    if np.ma.is_masked(br):
        raise ValueError("Resolve masked pixels explicitly before loading.")
    arr = np.asarray(br)
    if arr.dtype.kind not in "iuf":
        raise TypeError("Supply a real numeric field array.")
    # FITS is big-endian. Reversing either axis can also leave negative strides.
    return torch.from_numpy(np.array(arr, dtype=np.float64, order="C", copy=True))


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    return value


@dataclass(frozen=True, eq=False, init=False, repr=False)
class Magnetogram(Adjustments):
    """One (latitude, longitude) Br array in G. Treat tensors as read-only.

    Rows increase uniformly in sine latitude or latitude, columns in Carrington longitude.
    lon0 is the leading edge in degrees, not the center of the first column.
    Use from_array for a caller-verified grid, or read for a FITS file.
    """

    latitude_grid: str
    br: torch.Tensor
    lon0: float
    obstime: str | None
    meta: Mapping
    history: tuple[str, ...]
    _header: str | None
    frame: ClassVar[str] = "carrington"
    unit: ClassVar[str] = "G"

    def __init__(self, br, *, unit, lon0, frame="carrington", obstime=None,
                 latitude_grid="equal_area", _meta=None, _history=(), _header=None):
        if str(frame).lower() != self.frame:
            raise ValueError("Provide a Carrington map. Reproject other frames first.")
        if not math.isfinite(float(lon0)):
            raise ValueError("lon0 must be a finite leading edge in degrees.")
        field = _array(br)
        if field.ndim != 2 or field.shape[0] < 2 or field.shape[1] < 4 or field.shape[1] % 2:
            raise ValueError("Expected (nlat >= 2, even nlon >= 4) without a duplicate seam.")
        history = list(_history)
        name = str(unit).strip().lower()
        if name in ("t", "tesla"):
            field = field * 1e4
            history.append("Converted tesla to gauss")
        elif name not in ("g", "gauss"):
            raise ValueError("Specify field unit G (gauss) or T (tesla).")
        if not torch.isfinite(field).all():
            raise ValueError("Nonfinite field in G. Resolve missing pixels or overflow first.")
        object.__setattr__(self, "latitude_grid", validate_grid(latitude_grid))
        object.__setattr__(self, "br", field)
        object.__setattr__(self, "lon0", float(lon0) % 360)
        object.__setattr__(self, "obstime", None if obstime is None else str(obstime))
        object.__setattr__(self, "meta", _freeze(_meta or {}))
        object.__setattr__(self, "history", tuple(history))
        object.__setattr__(self, "_header", _header)

    @classmethod
    def from_array(cls, br, *, unit, lon0, frame="carrington", obstime=None, latitude_grid="equal_area"):
        """Caller asserts radial, full-Sun, south-to-north geometry."""
        return cls(br, unit=unit, lon0=lon0, frame=frame, obstime=obstime,
                   latitude_grid=latitude_grid, _meta={"BUNIT": str(unit)},
                   _history=("Loaded caller-specified "+("CEA" if latitude_grid=="equal_area" else "linear")+" grid",))

    @classmethod
    def from_sunpy(cls, smap):
        """Read a radial synoptic SunPy Map using the FITS coordinate checks."""
        from .io.maps import from_sunpy
        return from_sunpy(smap)

    @property
    def shape(self):
        return tuple(self.br.shape)

    @property
    def latitude(self):
        """Pixel centers in degrees, south to north."""
        n = self.shape[0]
        if self.latitude_grid == "linear":
            return (np.arange(n)+.5)*(180/n)-90
        return np.degrees(np.arcsin((np.arange(n) + 0.5) * (2 / n) - 1))

    @property
    def longitude(self):
        """Unwrapped Carrington pixel centers in degrees, starting after lon0."""
        n = self.shape[1]
        return self.lon0 + (np.arange(n) + 0.5) * (360 / n)

    @property
    def cell_area(self):
        """Solid angle per pixel in steradians, shape (nlat, 1)."""
        return self.br.new_tensor(LatitudeGrid(*self.shape, self.latitude_grid).solid_angle)

    @property
    def mean_field(self):
        return area_mean(self.br, self.cell_area if self.latitude_grid=="linear" else None)

    @property
    def balanced_br(self):
        """Remove the area-weighted mean without changing the original field."""
        return self.br-self.mean_field

    @property
    def rotation(self):
        return self.meta.get("CAR_ROT", self.meta.get("CARROT"))

    @property
    def instrument(self):
        return self.meta.get("INSTRUME") or self.meta.get("TELESCOP")

    @property
    def original_header(self):
        """A fresh copy of the selected FITS header, or None for other inputs."""
        if self._header is None:
            return None
        from .io.maps import fits_module
        return fits_module().Header.fromstring(self._header)

    def write(self, path, *, overwrite=False):
        """Write the unbalanced field in G to a canonical CEA or CAR FITS image."""
        from .io.maps import write
        write(self, path, overwrite=overwrite)

    def to_sunpy(self):
        """Return a detached SunPy map with a standard degree-based CEA or CAR header."""
        from .io.maps import to_sunpy
        return to_sunpy(self)

    def _with_field(self, br, record=None):
        history = self.history if record is None else (*self.history, record)
        return Magnetogram(br, unit="G", lon0=self.lon0, obstime=self.obstime,
                           latitude_grid=self.latitude_grid, _meta=self.meta, _history=history, _header=self._header)

    def _copy_to(self, *, device, dtype):
        return Magnetogram(self.br.to(device=device, dtype=dtype), unit="G", lon0=self.lon0,
                           obstime=self.obstime, latitude_grid=self.latitude_grid, _meta=self.meta, _history=self.history,
                           _header=self._header)

    def summary(self):
        nlat, nlon = self.shape
        source = f"{self.instrument or 'Radial field'} | CR {self.rotation or 'unknown'}"
        if str(self.meta.get("MODEL", "")).upper() == "ADAPT":
            source = "ADAPT"
            if "REALIZATION" in self.meta:
                source += f" member {self.meta['REALIZATION']} (zero based)"
            if self.obstime:
                source += f" | {self.obstime}"
        return (f"{source} | "
                f"{nlat} x {nlon} (lat x lon) | Carrington {'CEA' if self.latitude_grid=='equal_area' else 'CAR'} | "
                f"lon0={self.lon0:g} deg | mean removed by PFSS={self.mean_field.item():.6g} G")

    def __repr__(self):
        return f"Magnetogram({self.summary()})"
