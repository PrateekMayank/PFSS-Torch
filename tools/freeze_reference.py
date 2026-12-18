"""Regenerate the synthetic regression fixture with the validation extra."""

from pathlib import Path

import astropy.units as u
import numpy as np
import pfsspy
import sunpy.map
from pfsspy.utils import carr_cea_wcs_header


def main():
    if pfsspy.__version__ != "1.2.0":
        raise RuntimeError("Use pfsspy 1.2.0 to freeze this fixture")
    x = np.random.default_rng(41).normal(size=(12, 24))
    header = carr_cea_wcs_header("2020-01-01", x.shape[::-1], map_center_longitude=180*u.deg)
    ref = pfsspy.pfss(pfsspy.Input(sunpy.map.Map(x, header), 9, 2.35))
    target = Path(__file__).resolve().parents[1] / "tests" / "pfsspy_1_2_0.npz"
    np.savez_compressed(target, m=x, br=ref.bc[0].value.T, bt=ref.bc[1].value.T,
                        bp=ref.bc[2].value.T, bg=ref.bg.value.transpose(2, 1, 0, 3)[..., ::-1])


if __name__ == "__main__":
    main()
