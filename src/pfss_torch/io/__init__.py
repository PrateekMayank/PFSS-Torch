"""I/O entry points. Astropy and SunPy are imported only when needed."""


def read(path, *, hdu=None, realization=None):
    """Read one full-Sun radial CEA or linear-latitude image from FITS or FITS.gz.

    For an ADAPT cube select one zero-based realization explicitly.
    Supply a zero-based HDU index when multiple images are present.
    """
    from .maps import read_fits
    return read_fits(path, hdu=hdu, realization=realization)
