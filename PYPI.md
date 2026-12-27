![PFSS-Torch](https://raw.githubusercontent.com/PrateekMayank/PFSS-Torch/v1.2.0/docs/assets/wordmark.svg)

**Differentiable coronal magnetic field extrapolation in PyTorch**

PFSS-Torch reconstructs the Sun’s coronal magnetic field from a radial magnetogram using the potential field source surface (PFSS) model. Trace field lines from the photosphere, calculate the unsigned magnetic flux entering the heliosphere and find which parts of the input map most influence a coronal measurement.

[Documentation](https://www.prateekmayank.com/pfss-torch-docs.html) · [Project website](https://www.prateekmayank.com/projects-pfss-torch.html) · [GitHub](https://github.com/PrateekMayank/PFSS-Torch) · [Examples](https://www.prateekmayank.com/pfss-torch-docs.html#examples)

---

**New in 1.2.0** · Compare oblate and prolate source surfaces at fixed photospheric field. Use real harmonics through degree four to vary the radius with latitude and longitude. Differentiate flux in PyTorch and trace field lines to the local boundary. [Shape guide](https://www.prateekmayank.com/pfss-torch-docs.html#shapes) · [Runnable example](https://github.com/PrateekMayank/PFSS-Torch/blob/v1.2.0/examples/surfaces.py)

**Native ADAPT support since 1.1.0.** Select a realization from a Carrington FITS ensemble and extrapolate directly on its uniformly spaced latitude grid. The solver accounts for the smaller cell areas near the poles. GONG synoptic maps keep their equal-area grid. See the [ADAPT guide and example](https://www.prateekmayank.com/pfss-torch-docs.html#adapt).

## Install

Use Python 3.10 or newer. The solar extra includes FITS and SunPy support, plotting and field-line tracing.

```sh
python -m pip install --upgrade "pfss-torch[solar]"
```

For the numerical solver alone, use `python -m pip install pfss-torch`. The example below runs on a CPU with NumPy and PyTorch. It needs no downloaded magnetogram or trained weights.

## Run the model

Start with a 1 G dipole tilted 30° toward Carrington longitude 45°. The field becomes radial at the source surface, here set to 2.5 solar radii.

```python
import pfss_torch as pf

mag = pf.data.example()
model = pf.Model(mag, rss=2.5, nr=100)
sol = model.solve()
print(tuple(sol.source_surface_br.shape))
print(f"{model.open_flux().item():.6e} Mx")
```

Expect a map of shape `(90, 180)` and an unsigned open flux of about **1.775468 × 10²² Mx**. Both polarities contribute to this total.

## Input magnetogram

To use a GONG synoptic map, replace the example input with `mag = pf.read("gong.fits.gz")`, then rebuild the model. The reader expects a full-Sun radial field on a Carrington cylindrical equal-area grid. It accepts gauss and tesla and uses gauss internally.

| Input | Convention |
| --- | --- |
| Radial field | Latitude rows from south to north, uniformly spaced in sine latitude |
| Longitude | Increasing columns over one rotation, with no repeated endpoint |
| `rss` | Source-surface radius in solar radii, greater than 1 |
| `nr` | Number of radial grid cells, at least 2 |

For an array use `pf.Magnetogram.from_array(br, unit="G", lon0=0)` when the leading edge of column zero is 0°. The solver removes the equal-area mean before extrapolation.

## Field products

| Python expression | Result |
| --- | --- |
| `sol.source_surface_br` | Radial field at the outer boundary in G |
| `sol.shell(1.5)` | Vector field at 1.5 solar radii |
| `sol.sample(radius=1.5, latitude=20, longitude=140)` | Local field in spherical components at Carrington coordinates in degrees |
| `model.open_flux()` | Full unsigned magnetic flux in Mx |

With the solar extra installed, continue the example to save a pair of maps and a rotatable 3D view.

```python
fig, axes = sol.plot()
fig.savefig("field.png", dpi=180)
lines = sol.trace(n_seeds=500)
lines.write_html("corona.html")
```

## Sensitivity and optimization

Different magnetograms and source-surface radii can give the same total open flux while producing different field orientations in the corona. Calculate how open flux responds to a change in each pixel, the radius and the first 15 real spherical harmonic patterns.

```python
s = model.sensitivity("open_flux", wrt=("magnetogram", "rss", "harmonics"))
print(s.summary())

changed = mag.add_harmonic(1, 0, amplitude=0.1)
fit = pf.Model(changed).fit_radius(target_open_flux=s.value)
if fit.converged:
    print(f"Fitted radius: {fit.rss:.5f} solar radii")
```

For the synthetic dipole, adding a +0.1 G RMS axial dipole and fitting the radius restores the original open flux at about 2.91946 solar radii.

The [orientation tutorial](https://www.prateekmayank.com/pfss-torch-docs.html#orientation) shows how to fit a magnetogram correction and radius together using synthetic projected field directions and open flux. It includes a controlled test on a GONG background.

## Validation and scope

The spherical solver follows the staggered-grid formulation used by pfsspy. In a CPU float64 comparison across 60 GONG maps, the median relative grid vector-field difference was 9.36 × 10⁻¹³. This measures numerical agreement between implementations. For a shaped boundary the field is normal to the local surface. Check convergence for your chosen shape.

Use connected PyTorch tensors for gradient-based fitting. Field-line classifications and coronal-hole masks are discrete diagnostics. See the [numerical checks](https://www.prateekmayank.com/pfss-torch-docs.html#validation) and [Python API](https://www.prateekmayank.com/pfss-torch-docs.html#python).

## Source checks

From a source checkout with the solar and development dependencies installed, run

```sh
python -m unittest discover -s tests -v
python -m build
python -m twine check --strict dist/*
```

## Citation and attribution

Record the software version and input magnetogram used in your work. See [CITATION.cff](https://github.com/PrateekMayank/PFSS-Torch/blob/v1.2.0/CITATION.cff) for software credit. The discretization follows Anthony R. Yeates and the pfsspy contributors. The source includes the original license and attribution.
