"""Adapters for radial synoptic images. No resampling or missing-data repair."""

import math
from numbers import Integral
import re

import numpy as np
import torch

from ..magnetogram import Magnetogram


def fits_module():
    try:
        from astropy.io import fits
    except ImportError as exc:
        raise ImportError("FITS requires Astropy. Install 'pfss-torch[io]'.") from exc
    return fits


def _sunpy():
    try:
        import sunpy.map
    except ImportError as exc:
        raise ImportError("SunPy maps require 'pfss-torch[io]'.") from exc
    return sunpy.map


def _number(meta, key, default=None):
    try:
        value = float(meta.get(key, default))
        if math.isfinite(value):
            return value
    except (TypeError, ValueError):
        pass
    raise ValueError(f"Missing or invalid {key}. Supply an explicit CEA WCS.")


def _degrees(unit):
    name = str(unit).strip().lower()
    if name in ("deg", "degree", "degrees"):
        return 1.
    if name in ("rad", "radian", "radians"):
        return 180 / math.pi
    raise ValueError(f"Unsupported angular unit {unit!r}. Use degrees or radians.")


def _geometry(meta, shape, gong, linear=False):
    ny, nx = shape
    axes = ("CRLN-CAR", "CRLT-CAR") if linear else ("CRLN-CEA", "CRLT-CEA")
    for i, (ctype, size) in enumerate(zip(axes, (nx, ny)), 1):
        if str(meta.get(f"CTYPE{i}", "")).strip().upper() != ctype:
            raise ValueError("Expected Carrington CRLN-CEA, CRLT-CEA. Reproject explicitly.")
        if _number(meta, f"NAXIS{i}", size) != size:
            raise ValueError("WCS dimensions disagree with the image.")
    if (any(_number(meta, key, 0) for key in ("CROTA1", "CROTA2", "LONPOLE"))
            or _number(meta, "LATPOLE", 90) != 90 or _number(meta, "WCSAXES", 2) != 2
            or any(re.fullmatch(r"(?:PV[12]_\d+|CPDIS[12]|[AB]_ORDER)", k)
                   and k != "PV2_1" for k in meta)):
        raise ValueError("Only undistorted, unrotated equatorial CEA maps are supported.")
    cd = any(re.fullmatch(r"CD[12]_[12]", k) for k in meta)
    if cd and any(re.fullmatch(r"PC[12]_[12]|CDELT[12]", k) for k in meta):
        raise ValueError("Ambiguous CD and PC/CDELT scales. Supply one WCS transform.")
    matrix = "CD" if cd else "PC"
    if _number(meta, matrix + "1_2", 0) or _number(meta, matrix + "2_1", 0):
        raise ValueError("Rotated or skewed axes require explicit reprojection.")
    if cd:
        dx, dy = _number(meta, "CD1_1"), _number(meta, "CD2_2")
    else:
        dx = _number(meta, "CDELT1") * _number(meta, "PC1_1", 1)
        dy = _number(meta, "CDELT2") * _number(meta, "PC2_2", 1)
    xunit = _degrees(meta.get("CUNIT1", "deg"))
    dx *= xunit
    if linear:
        dy *= _degrees(meta.get("CUNIT2", "deg"))
        if ("PV2_1" in meta or not math.isclose(abs(dx)*nx, 360, rel_tol=2e-6)
                or not math.isclose(abs(dy)*ny, 180, rel_tol=2e-6)
                or _number(meta, "CRVAL2") != 0
                or not math.isclose(_number(meta, "CRPIX2"), (ny+1)/2, abs_tol=1e-6)):
            raise ValueError("Expected full-Sun linear latitude with edges at both poles.")
        edge = .5 if dx > 0 else nx+.5
        lon0 = (_number(meta, "CRVAL1")*xunit+(edge-_number(meta, "CRPIX1"))*dx)%360
        for key in ("LONG0", "CRLNGEDG"):
            if abs(math.remainder(_number(meta, key, lon0)-lon0, 360)) > 1e-5:
                raise ValueError(f"{key} disagrees with Carrington longitude.")
        return lon0, dx < 0, dy < 0, False
    lam = _number(meta, "PV2_1", 1)
    if not 0 < lam <= 1:
        raise ValueError("CEA requires 0 < PV2_1 <= 1.")
    # Original GONG synoptic headers use a dimensionless step in sin(latitude).
    native = gong and not meta.get("CUNIT2")
    if native and lam != 1:
        raise ValueError("GONG sine-latitude steps require PV2_1=1.")
    ds = dy if native else math.radians(dy * _degrees(meta.get("CUNIT2", "deg"))) * lam
    if (not math.isclose(abs(dx) * nx, 360, rel_tol=2e-6)
            or not math.isclose(abs(ds) * ny, 2, rel_tol=2e-6)
            or not math.isclose(_number(meta, "CRPIX2"), (ny + 1) / 2, abs_tol=1e-6)
            or _number(meta, "CRVAL2") != 0):
        raise ValueError("Expected full-Sun CEA coverage with no repeated longitude endpoint.")
    edge = 0.5 if dx > 0 else nx + 0.5
    lon0 = (_number(meta, "CRVAL1") * xunit + (edge - _number(meta, "CRPIX1")) * dx) % 360
    if abs(math.remainder(_number(meta, "LONG0", lon0) - lon0, 360)) > 1e-5:
        raise ValueError("LONG0 conflicts with the longitude edge in the primary WCS.")
    return lon0, dx < 0, ds < 0, native


def _time(meta):
    from astropy.time import Time

    stamp = meta.get("DATE-OBS") or meta.get("DATE_OBS")
    if not stamp:
        return None
    stamp = str(stamp).strip()
    if len(stamp) == 10 and meta.get("TIME-OBS"):
        stamp += "T" + str(meta["TIME-OBS"]).strip()
    try:
        scale = str(meta.get("TIMESYS", "utc")).lower()
        return Time(stamp, scale=scale, precision=9).isot.rstrip("0").rstrip(".")
    except ValueError as exc:
        raise ValueError("Invalid DATE-OBS, TIME-OBS or TIMESYS. Supply an ISO timestamp.") from exc


def _adapt(data, meta, header, realization):
    """Native Carrington ADAPT maps. Do not apply FLUXSCAL a second time."""
    if (str(meta.get("MAPPARAM", "")).strip().lower() != "mag"
            or meta.get("LATTYPE") != 0 or meta.get("LNGTYPE") != 0
            or str(meta.get("CTYPE1", "")).upper() not in ("LONG", "CRLN-CAR")
            or str(meta.get("CTYPE2", "")).upper() not in ("LAT", "CRLT-CAR")):
        raise ValueError("Expected a Carrington ADAPT magnetic map on linear latitude.")
    if data.ndim not in (2, 3):
        raise ValueError("ADAPT requires a 2D map or a 3D ensemble.")
    if data.ndim == 3:
        if meta.get("NREAL", len(data)) != len(data):
            raise ValueError("NREAL disagrees with ADAPT cube.")
        if (isinstance(realization, bool) or not isinstance(realization, Integral)
                or not 0 <= realization < len(data)):
            raise ValueError(f"Set realization to a zero-based index in [0, {len(data)-1}].")
        data = data[int(realization)]
    elif realization is not None:
        raise ValueError("realization requires an ADAPT cube.")
    if "MISSING" in meta and np.any(data == meta["MISSING"]):
        raise ValueError("ADAPT realization contains missing pixels.")
    wcs = dict(meta, CTYPE1="CRLN-CAR", CTYPE2="CRLT-CAR")
    lon0, fx, fy, _ = _geometry(wcs, data.shape, False, linear=True)
    record = ["Native ADAPT Carrington map, linear latitude"]
    if realization is not None:
        record.append(f"ADAPT realization {realization} (zero based)")
        meta = dict(meta, REALIZATION=int(realization))
    if fx or fy:
        record.append(f"Reversed longitude={fx}, latitude={fy}")
    return Magnetogram(data[::(-1 if fy else 1), ::(-1 if fx else 1)],
                       unit=meta.get("BUNIT"), lon0=lon0, latitude_grid="linear",
                       obstime=meta.get("MAPTIME") or _time(meta), _meta=meta,
                       _history=record, _header=header)


def _load(data, metadata, header=None, realization=None):
    meta = {k.upper(): v for k, v in metadata.items() if k}
    if str(meta.get("MODEL", "")).strip().upper() == "ADAPT":
        return _adapt(data, meta, header, realization)
    if realization is not None:
        raise ValueError("realization requires an ADAPT cube.")
    if np.ndim(data) != 2:
        raise ValueError("Select one two-dimensional radial image.")
    gong = str(meta.get("TELESCOP", "")).upper().endswith("GONG")
    labels = " ".join(str(meta.get(k, "")) for k in
                      ("BTYPE", "CONTENT", "OBSERVBL", "IMTYPE", "BNAME")).lower()
    labels = re.sub(r"[_-]", " ", labels)
    if re.search(r"\b(b?los|longitudinal)\b|line\s*of\s*sight", labels):
        raise ValueError("Line-of-sight data require explicit conversion to a radial field.")
    if re.search(r"\b(non\s*radial|transverse|azimuthal|horizontal|b\s*(theta|phi))\b", labels):
        raise ValueError("Only the radial component Br is supported.")
    gong_field = gong and str(meta.get("IMTYPE", "")).upper() == "MAGNETIC"
    if not (gong_field or re.search(r"\b(radial|b\s*r)\b", labels)):
        raise ValueError("Cannot establish radial field. Supply a verified Br map with BTYPE.")
    linear = str(meta.get("CTYPE2", "")).upper() == "CRLT-CAR"
    lon0, flip_x, flip_y, native = _geometry(meta, data.shape, gong, linear)
    prior = meta.get("HISTORY", ())
    history = [prior] if isinstance(prior, str) else list(prior)
    if native:
        history.append("Interpreted GONG CDELT2 as a step in sine latitude")
    if flip_x:
        data = data[:, ::-1]
        history.append("Reversed longitude axis")
    if flip_y:
        data = data[::-1, :]
        history.append("Reversed latitude axis")
    return Magnetogram(data, unit=meta.get("BUNIT"), lon0=lon0, obstime=_time(meta),
                       latitude_grid="linear" if linear else "equal_area",
                       _meta=meta, _history=history, _header=header)


def read_fits(path, *, hdu, realization=None):
    fits = fits_module()
    with fits.open(path, memmap=False) as hdus:
        images = [i for i, entry in enumerate(hdus)
                  if entry.is_image and (entry.header.get("NAXIS") == 2 or
                  (entry.header.get("NAXIS") == 3 and
                   str(entry.header.get("MODEL", "")).strip().upper() == "ADAPT"))]
        if hdu is None:
            cubes = [i for i in images if hdus[i].header["NAXIS"] == 3]
            if len(cubes) == 1:
                images = cubes
            if len(images) != 1:
                raise ValueError(f"Select one 2D image or ADAPT cube with hdu=INDEX. Candidates {images}.")
            hdu = images[0]
        if isinstance(hdu, bool) or not isinstance(hdu, Integral) or hdu not in images:
            raise ValueError(f"hdu must index a 2D image or ADAPT cube. Candidates {images}.")
        image = hdus[int(hdu)]
        # Reading scaled data can mutate the in-memory FITS header.
        header = image.header.copy()
        meta = {}
        for card in header.cards:
            key = card.keyword
            if key in ("COMMENT", "HISTORY"):
                meta.setdefault(key, []).append(card.value)
            elif key:
                if key in meta and card.value != meta[key] and re.match(
                        r"CTYPE|CUNIT|CRPIX|CRVAL|CDELT|PC\d|CD\d|PV\d|BUNIT|BTYPE", key):
                    raise ValueError(f"Conflicting FITS values for {key}. Resolve the header first.")
                meta[key] = card.value
        return _load(image.data, meta, header.tostring(), realization)


def from_sunpy(smap):
    if not isinstance(smap, _sunpy().GenericMap):
        raise TypeError("Supply one sunpy.map.GenericMap.")
    if smap.mask is not None and np.any(smap.mask):
        raise ValueError("Resolve masked pixels explicitly before loading.")
    return _load(smap.data, smap.meta)


def _image(mag, *, br=None):
    fits = fits_module()
    ny, nx = mag.shape
    # Use standard FITS degrees. Retaining TELESCOP=NSO-GONG here would make
    # SunPy apply the GONG sine-latitude correction a second time.
    header = fits.Header(dict(
        ORIGIN="PFSS-Torch", BTYPE="Radial magnetic field", BUNIT="G",
        CTYPE1="CRLN-CEA", CTYPE2="CRLT-CEA", CUNIT1="deg", CUNIT2="deg",
        CRPIX1=(nx + 1) / 2, CRPIX2=(ny + 1) / 2, CRVAL1=(mag.lon0 + 180) % 360,
        CRVAL2=0., CDELT1=360 / nx, CDELT2=math.degrees(2 / ny), PV2_1=1.,
    ))
    if mag.latitude_grid == "linear":
        header.update(CTYPE1="CRLN-CAR", CTYPE2="CRLT-CAR", CDELT2=180/ny)
        del header["PV2_1"]
    for key, value in (("INSTRUME", mag.instrument), ("CAR_ROT", mag.rotation),
                       ("DATE-OBS", mag.obstime), ("TIMESYS", mag.meta.get("TIMESYS")),
                       ("SRCTELE", mag.meta.get("SRCTELE", mag.meta.get("TELESCOP")))):
        if value is not None:
            header[key] = value
    for line in mag.history:
        header.add_history(str(line))
    field = mag.br if br is None else br
    data = field.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
    return fits.PrimaryHDU(data, header)


def write(mag, path, *, overwrite):
    _image(mag).writeto(path, overwrite=overwrite, checksum=True)


def to_sunpy(mag):
    smap = _sunpy()
    image = _image(mag)
    return smap.Map(image.data, image.header)


def write_source_surface(solution, path, *, overwrite):
    """Use the direct outer faces and retain the original angular pixel centers."""
    from .._version import __version__

    model = solution.model
    mag = model.magnetogram
    br = solution.source_surface_br
    if (mag.frame != "carrington" or not math.isfinite(mag.lon0)
            or br.shape != mag.shape or not torch.isfinite(br).all()):
        raise ValueError("A finite source field and matching Carrington grid are required.")
    image = _image(mag, br=br)
    header = image.header
    header["CONTENT"] = "PFSS source surface radial magnetic field"
    header["PFSSVER"] = (__version__, "PFSS-Torch version")
    header["RSS"] = (model.rss.item(), "Source surface radius in solar radii")
    header["NR"] = (model.nr, "Number of logarithmic radial cells")
    header["MEANBR"] = (mag.mean_field.item(), "Mean removed from input in G")
    header.add_history("Subtracted the area-weighted mean of the photospheric radial field.")
    header.add_history("PFSS-Torch extrapolation to direct source-surface radial faces.")
    image.writeto(path, overwrite=overwrite, checksum=True)
