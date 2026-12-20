# Working with radial magnetograms

Install the FITS extra with `python -m pip install 'pfss-torch[io]'` to use FITS and SunPy. The synthetic map and array interface run with the base installation. If another copy of pfss_torch is in the current directory, run examples from outside that directory and check `pfss.__file__`.

See [Native ADAPT maps](adapt.md) for linear latitude, realization selection and flux conventions.

## An offline dipole

```python
import pfss_torch as pfss

mag = pfss.data.example()
ny, nx = mag.shape
solver = pfss.PFSS(nlon=nx, nlat=ny, nr=100)
source = solver.source_surface(mag.br, 2.5)
print(mag.summary(), source.shape)
```

This example has 90 rows and 180 columns. The 1 G polar dipole tilts 30° toward Carrington longitude 45°. The source map has the same angular pixels as the input.

## A GONG synoptic observation

```python
import pfss_torch as pfss

mag = pfss.read("mrnqs250826t1321c2301_000.fits.gz")
print(mag.summary(), mag.obstime)
print(mag.latitude[[0, -1]], mag.longitude[[0, -1]])
print(mag.history)
ny, nx = mag.shape
solver = pfss.PFSS(nlon=nx, nlat=ny, nr=100)
flux = solver.unsigned_open_flux(mag.br, 2.5)
print(f"{flux.item() * 6.957e10**2:.6e} Mx")
```

For this CR 2301 file the mean is +0.143739 G and the unsigned flux is 4.550065 × 10²² Mx. The tensor solver returns G R☉² for inputs in G. The conversion uses the nominal solar radius in cm and counts both polarities.

- `mag.br` is the original field after unit and axis normalization. The solver subtracts the area-weighted mean internally. Inspect `mag.mean_field` and `mag.balanced_br` to see the correction. Treat tensors as read-only.
- `mag.longitude` gives unwrapped pixel centers in degrees. Use `mag.longitude % 360` for wrapped labels. `lon0` is the leading edge. The tensor solver uses longitude relative to that edge in radians when sampling. Pass `lon0=mag.lon0` to MagnetogramControls for absolute harmonic phases.
- `mag.meta` holds read-only source metadata with upper-case keys. `mag.original_header` returns a fresh copy of a FITS input header. The observation time joins DATE-OBS and TIME-OBS when separate. Missing times stay unknown. A synoptic image combines observations from different times.
- One 2D image is selected automatically. For multiple images specify the zero-based index, for example `pfss.read(path, hdu=1)`.

## Exchange with SunPy or save FITS

```python
from sunpy.map import Map
import pfss_torch as pfss

smap = Map("mrnqs250826t1321c2301_000.fits.gz")
mag = pfss.Magnetogram.from_sunpy(smap)
canonical = mag.to_sunpy()
mag.write("canonical.fits.gz")
reopened = pfss.read("canonical.fits.gz")
assert (mag.br == reopened.br).all()
```

Exports detach and copy the unbalanced field to float64 G. They include a standard degree-based CEA or CAR header, instrument and time when known, Carrington rotation and processing history. A new FITS file includes a checksum. Existing files require explicit `overwrite=True`. Keep the source file for the original header and any other HDUs. The canonical header carries the source telescope in SRCTELE to avoid a second GONG latitude correction in SunPy.

## Differentiate through an array in tesla

```python
import torch
import pfss_torch as pfss

tesla = (pfss.data.example().br / 1e4).requires_grad_()
mag = pfss.Magnetogram.from_array(tesla, unit="T", lon0=0)
flux = pfss.PFSS(180, 90, 100).unsigned_open_flux(mag.br, 2.5)
gradient, = torch.autograd.grad(flux, tesla)
print(gradient.shape)
```

The gradient includes the T-to-G factor of 10,000. Floating tensors retain dtype, device and gradient connections. NumPy arrays are copied into native float64 storage. Array callers certify the radial interpretation and full-Sun grid. Rows run south to north uniformly in sine latitude by default or in latitude with `latitude_grid="linear"`, and columns increase in Carrington longitude. Omit the repeated endpoint. Supply at least two rows and an even number of columns of at least four. A bare array cannot establish a sky projection.

## Accepted images

The FITS and SunPy adapters support unrotated, full-Sun CRLN-CEA and CRLT-CEA axes or a matching CRLN-CAR and CRLT-CAR pair with an equatorial reference. They accept field units G and T, including gauss and tesla, and reverse decreasing axes. Use a radial field label such as BTYPE = Br for general images. The [NSO GONG synoptic product](https://nso.edu/data/nisp-data/synoptic-maps/) is identified by its GONG telescope, magnetic image type and Carrington CEA grid. Explicit line-of-sight labels are rejected.

In the tested GONG files CDELT2 lacks CUNIT2 and gives the sine-latitude step. This follows the convention handled by [SunPy's GONG adapter](https://docs.sunpy.org/en/stable/generated/api/sunpy.map.sources.GONGSynopticMap.html). A relative extent tolerance of 2 × 10⁻⁶ accommodates rounded header steps. Coordinates use exact equal-area centers after validation. Standard CEA angular scales are in degrees by default, with explicit radians also supported.

Resolve masked pixels, nonfinite data, partial coverage, ambiguous coordinates or unsupported projections before import. No gap filling, resampling or line-of-sight correction is performed. Only use from_array when the geometry is independently known.
