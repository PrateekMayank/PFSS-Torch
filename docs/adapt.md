# Native ADAPT magnetograms

PFSS-Torch reads an individual Carrington realization from an [NSO ADAPT ensemble](https://nso.edu/data/nisp-data/adapt-maps/). The solver keeps the original latitude rows, including the finer sampling near the poles relative to an equal-area grid with the same dimensions. GONG synoptic maps continue to use equal area by default.

## From an ensemble to a coronal field

Install from GitHub in a fresh Python environment with Git available. The current PyPI distribution predates native ADAPT support. For reproducible work, record the Git commit because the package version alone does not distinguish this source build.

```sh
python -m pip install "pfss-torch[io] @ git+https://github.com/PrateekMayank/PFSS-Torch.git@main"
```

Download a [sample Carrington ensemble](https://gong.nso.edu/adapt/maps/gong/2026/adapt40311_044012_202607310200_i00005600n1.fts.gz) or supply your own file. The [example script](../examples/adapt.py) takes a FITS path and `--realization 0` for the first member.

```python
import pfss_torch as pt

path = "adapt40311_044012_202607310200_i00005600n1.fts.gz"
mag = pt.read(path, realization=0)
print(mag.latitude_grid, mag.latitude[[0, -1]], mag.lon0)
model = pt.Model(mag, rss=2.5, nr=100)
field = model.solve()
print(model.open_flux().item())                   # Mx
print(field.source_surface_br.shape)              # (180, 360)
print(field.sample(radius=1.5, latitude=50, longitude=30).br)
response = model.sensitivity("open_flux", wrt=("rss", "harmonics"), lmax=6)
print(response.summary())
```

The member index is zero based. Index 0 selects M01 and index 4 selects M05. The loader selects the magnetic ensemble even when a standard deviation image is present. It requires a member for a cube and checks the field units, full-sphere coverage and coordinate axes. The July file has MODEL=ADAPT, MAPPARAM=mag, LATTYPE=0 and LNGTYPE=0. Its GONG data source does not make the map equal area. The stored field is treated as radial. FLUXSCAL describes processing already applied. Missing pixels must be handled explicitly. Central-meridian ensembles and incomplete maps are outside this reader's scope.

For the tensor interface use the following.

```python
solver, br = pt.PFSS.from_fits(path, realization=0, nr=100)
flux = solver.unsigned_open_flux(br, rss=2.5)      # G times solar radius squared
controls = pt.MagnetogramControls(360, 180, lmax=6, latitude_grid="linear",
                                  lon0=solver.lon0)
adjusted = controls(br, coefficients={"C1_0": 0.1})
shell = solver.shells(adjusted, [1.5], rss=2.5)
```

For raw arrays use `pt.PFSS(360, 180, 100, latitude_grid="linear")` or `pt.Magnetogram.from_array(br, unit="G", lon0=0, latitude_grid="linear")`. Supply rows south to north and columns in increasing longitude with no repeated endpoint. The low-level sampler still accepts (radius, sine latitude, longitude in radians relative to the leading edge). The high-level sampler uses Carrington degrees. Use the same latitude_grid for any independently constructed controls, topology and sightline objects. Tracing classifies connectivity discretely. Differentiate continuous field quantities or the experimental smooth transport model instead.

## Area and gradients

Linear grid edges in latitude are −π/2 + jπ/N. Pixel centers are halfway between these angles. Each row has solid angle per pixel Δφ [sin(λ upper) − sin(λ lower)]. The sum over all pixels is 4π. The solver uses that area for monopole removal and unsigned flux. Controls use it for the harmonic mean, RMS, dipole fit and bipole normalization. An ordinary pixel mean biases the polar contribution. The stored map is unchanged by the solver.

For a longitude Fourier mode, the angular matrix K and diagonal pixel areas W define KQ = WQΛ. The solver diagonalizes the symmetric matrix W⁻¹ᐟ² K W⁻¹ᐟ² and projects with QᵀW. The inactive constant mode is omitted. The equal-area path retains its original normalization. Source faces have the same dimensions as the input, while field nodes include both poles and a repeated longitude. FITS export uses Carrington CAR for linear latitude and CEA for equal area.

An autograd pixel derivative gives the change per gauss at that pixel. Do not multiply this derivative by area a second time. The constrained optimizer uses the physical RMS norm by transforming map increments with √W and derivatives with 1/√W. Use float64 for scientific work, especially near the poles. Native sampling retains the rows, but it cannot recover information missing from the observations.
