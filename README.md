![PFSS-Torch](docs/assets/wordmark.svg)

# PFSS-Torch

Extrapolate the Sun’s coronal magnetic field from a full-Sun radial magnetogram. Follow field lines, measure the magnetic flux reaching the heliosphere, and use PyTorch gradients to see how the result depends on the photosphere, source surface radius and shape.

[Documentation](https://www.prateekmayank.com/pfss-torch-docs.html) · [Project website](https://www.prateekmayank.com/projects-pfss-torch.html) · [PyPI](https://pypi.org/project/pfss-torch/)

[Source surface shape](docs/shapes.md) · [Field maps](docs/products.md) · [Field lines](docs/topology.md) · [Sensitivity and fitting](docs/sensitivity.md) · [Numerical validation](docs/validation.md) · [Cite the software](CITATION.cff)

## Non-spherical source surfaces

Use `pf.solve_spheroid(mag, equatorial=3., polar=2.)` for a boundary closer to the poles. Reverse the axes for a prolate surface. Use `pf.solve_harmonic` for longitude-dependent shapes. Both return flux maps, a three-dimensional field and a spherical control at the same mean radius. Compare [matched solutions](examples/surfaces.py), [differentiate the boundary](examples/shape_gradients.py) or [trace shaped fields](examples/shape_tracing.py).

## Interactive PFSS-Torch Explorer

[**Open the Explorer in your browser**](https://www.prateekmayank.com/pfss-torch-explorer.html) — no installation required.

Rotate the 3D corona and change the source-surface radius to see how coronal-hole boundaries shift across three GONG magnetograms. In **Expansion**, press **Play** to follow open magnetic regions from the photosphere to the source surface.

[![PFSS-Torch Explorer showing open and closed magnetic field lines above the CR 2301 GONG magnetogram, with coronal-hole boundaries outlined in yellow](docs/assets/pfss-torch-explorer.png)](https://www.prateekmayank.com/pfss-torch-explorer.html)

## Native ADAPT maps

PFSS-Torch reads Carrington ADAPT realizations on their original, uniformly spaced latitude rows. The solver accounts for the smaller cell areas near the poles, so you can use the map without remapping it. GONG synoptic maps retain their equal-area grid.

Starting with v1.1.0, install the FITS extra directly from PyPI.

```sh
python -m pip install --upgrade "pfss-torch[io]>=1.1.0"
```

Select a member with `mag = pfss.read(path, realization=0)` and pass it to `pfss.Model(mag, nr=100, rss=2.5)`. See the [ADAPT guide](docs/adapt.md) and [runnable example](examples/adapt.py).

## Install from PyPI

Use Python 3.10 or newer. The solar extra includes FITS, SunPy, plotting and field-line tracing.

```sh
python -m pip install "pfss-torch[solar]"
```

For numerical work with NumPy and PyTorch alone, use `python -m pip install pfss-torch`. The example below needs no downloaded data.

## Start with a field map

```python
import pfss_torch as pfss

mag = pfss.data.example()  # or pfss.read("gong.fits.gz")
model = pfss.Model(mag, rss=2.5, nr=100)
solution = model.solve()
print(model.open_flux().item(), "Mx")
point = solution.sample(radius=1.5, latitude=20, longitude=140)
print(point.vectors, "G")
```

With plotting installed, use `fig, axes = solution.plot()` for an overview. Run `python examples/field_products.py --plots maps` to save two PDFs. See [Field products](docs/products.md) for maps, shells, point sampling, the full grid and source-surface FITS export.

The example is a tilted dipole with a 1 G polar field. Its unsigned open flux is approximately 1.77547 × 10²² Mx.

![A tilted synthetic field with open and closed paths, a source-surface map and its open-flux sensitivity](docs/assets/overview.png)

## Trace the corona

With the solar extra installed, continue from the solution above.

```python
lines = solution.trace(n_seeds=500)
fig, ax = lines.plot_3d(longitude=135, latitude=16)
lines.write_html("corona.html")
holes = solution.coronal_holes()
print(holes.open[holes.valid].mean())
curves = solution.neutral_line()
```

The HTML viewer works offline. Drag to rotate the Sun and toggle open or closed lines. See [Tracing and topology](docs/topology.md) for explicit seeds, masks and flux-tube expansion. Run `python examples/topology.py --out demo` for a synthetic example or supply a local GONG file.

## Tensor interface

```python
import torch
from pfss_torch import PFSS, MagnetogramControls

solver = PFSS(nlon=180, nlat=90, nr=100)
controls = MagnetogramControls(nlon=180, nlat=90)
m = controls.dipole(1.0, tilt_deg=30, longitude_deg=45).requires_grad_()
r = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
flux = solver.unsigned_open_flux(m, r)
dm, dr = torch.autograd.grad(flux, (m, r))
print(flux.item(), dr.item(), dm.shape)
```

For a 1 G polar field the unsigned flux is approximately 3.66833288 G R☉² and its radius derivative is −1.32215125 G R☉² per solar radius. The map gradient contains one value per input pixel. Multiply flux by (6.957 × 10¹⁰)² for Mx with gauss input.

## Load a radial magnetogram

Install the optional readers with `python -m pip install 'pfss-torch[io]'`. Run `python examples/magnetograms.py` for the offline example or append a local GONG FITS path.

```python
import pfss_torch as pfss

mag = pfss.read("gong.fits.gz")  # or pfss.data.example()
print(mag.summary())
ny, nx = mag.shape
solver = pfss.PFSS(nlon=nx, nlat=ny, nr=100)
source = solver.source_surface(mag.br, 2.5)
```

See [Magnetograms](docs/magnetograms.md) for SunPy, FITS export, grid conventions and differentiable arrays in tesla.

## Choose the calculation

| Call | Product |
|---|---|
| `solver.source_surface(m, r)` | Radial field at the moving outer boundary |
| `solver.unsigned_open_flux(m, r)` | Integral of the absolute radial field over both polarities |
| `solver.shells(m, [1.1, 1.5], r)` | Interpolated vectors at fixed physical radii |
| `solver.sample(m, [[1.5, 0., 0.]], r)` | Local components at radius, sine latitude and longitude in radians from the map edge |
| `solver(m, r)` | Full collocated volume with Br, Btheta, Bphi and radii |
| `solver.faces(m, r)` | Native staggered components for conservation tests |

By default, use a real finite cylindrical equal-area array of shape (nlat, nlon) with rows increasing south to north in sine latitude and columns increasing in longitude. Omit the repeated longitude endpoint. The solver removes each map's mean. Radii use solar radii. Positive Btheta points south. The grid repeats the longitude seam. Use the direct source map for flux because averaging on the collocated outer layer retains a small tangential residual.

The default is CPU float64. Set device and dtype explicitly for accelerators. Fixed-height shells use a common source radius within a batch. Point sampling accepts one map. Call block_value_and_grad for additive scalar losses when only first derivatives are needed.

## Sensitivity and calibration

```python
import pfss_torch as pf
mag = pf.data.example()
s = pf.Model(mag).sensitivity("open_flux", wrt=("magnetogram", "rss", "harmonics"))
print(s.summary())
changed = mag.add_harmonic(1, 0, amplitude=.1)
fit = pf.Model(changed).fit_radius(target_open_flux=s.value)
print(fit.status, fit.rss, fit.residual)
```

See [the sensitivity guide](docs/sensitivity.md) for local derivatives, constrained changes, fitting and [joint optimization](examples/invert.py).

The [orientation tutorial](https://www.prateekmayank.com/pfss-torch-docs.html#orientation) fits a magnetogram correction and radius together using synthetic projected field axes and open flux. Run [orientation_fit.py](examples/orientation_fit.py) with the bundled dipole or a local GONG file.

## Documentation

- [Numerical formulation and grid](docs/formulation.md)
- [Boundary controls and reusable responses](docs/controls.md)
- [Run the documentation and reproduce the 60-map results](docs/reproduction.md)
- [Testing and compatibility](docs/verification.md)
- [Interface design](docs/design.md)

## Scientific scope

The corona is current-free. The field is normal to the outer boundary, hence radial on a sphere. Spherical and shaped field calculations support autograd. Treat connectivity, masks and the outputs of the fitting helpers as diagnostics. A flux constraint holds to first order in a constrained step. Check the measured change before interpreting a finite perturbation. The low-level experimental modules and white-light calculations remain research interfaces.

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite this software and record the installed version. The staggered discretization follows Anthony R. Yeates and the [pfsspy contributors](https://github.com/dstansby/pfsspy). See [NOTICE](NOTICE), [the original attribution](LICENSE.pfsspy) and the [GNU GPL version 3](LICENSE). No observational magnetograms are distributed.

## Development

From a source checkout, install the development dependencies and run the offline suite.

```sh
python -m pip install -e '.[dev]'
python -m unittest discover -s tests -v
python -m build
```

The source distribution includes the guides, examples, tests and a synthetic regression fixture. See [contributing](CONTRIBUTING.md) for numerical changes and [security](SECURITY.md) for private reports.
