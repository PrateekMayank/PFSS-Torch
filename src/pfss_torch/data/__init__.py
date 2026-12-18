"""Deterministic examples, with no downloads."""

from ..controls import MagnetogramControls
from ..magnetogram import Magnetogram


def example() -> Magnetogram:
    """A 1 G polar dipole tilted 30 degrees toward longitude 45 degrees."""
    controls = MagnetogramControls(nlon=180, nlat=90)
    br = controls.dipole(1.0, tilt_deg=30, longitude_deg=45)
    return Magnetogram(br, unit="G", lon0=0, _meta={"BUNIT": "G", "INSTRUME": "Synthetic"},
                       _history=("Tilted dipole, polar strength 1 G, tilt 30 deg, longitude 45 deg",))
