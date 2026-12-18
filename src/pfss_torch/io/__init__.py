"""I/O entry points. Astropy and SunPy are imported only when needed."""


def read(path, *, hdu=None):
    """Read one full-Sun radial CEA image from FITS or FITS.gz.

    Supply a zero-based HDU index when multiple images are present.
    """
    from .maps import read_fits
    return read_fits(path, hdu=hdu)
