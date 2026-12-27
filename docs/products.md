# Coronal field products

See [Source surface shape](shapes.md) for the non-spherical solver, its conventions and worked examples.

Install with `python -m pip install 'pfss-torch[solar]'` for FITS, SunPy and Matplotlib. The base installation covers the synthetic map and every numerical calculation on this page. Use `pfss-torch[plot]` for Matplotlib alone.

## Solve once and choose the output

```python
import pfss_torch as pfss

mag = pfss.data.example()             # or pfss.read("gong.fits.gz")
model = pfss.Model(mag, rss=2.5, nr=100)
sol = model.solve()
print(sol.source_surface_br.shape)
print(f"{model.open_flux().item():.6e} Mx")
```

The example gives 1.775468 × 10²² Mx. A supported SunPy map also works as the first argument to Model. For a bare array, specify units and the Carrington leading edge with [Magnetogram.from_array](magnetograms.md).

The model copies the inputs without severing gradients. It defaults to CPU, torch.float64 and chunk_size=16. Select torch.float32 explicitly for lower precision. A Solution holds the direct radial source map. Other products use the same model settings and compute the required layers on demand. Calling open_flux alone evaluates the direct radial field and counts both polarities. The conversion from G R☉² to Mx includes the moving area and the nominal solar radius of 6.957 × 10¹⁰ cm.

## Explore a shell or measure a point

```python
shell = sol.shell(1.5)
directions, valid = shell.unit_vector(threshold=1e-6)
point = sol.sample(radius=1.5, latitude=20, longitude=140)
print(point.br.item(), point.btheta.item(), point.bphi.item())

track = sol.sample(radius=[[1.2], [1.5]], latitude=20,
                   longitude=[359.9, 0, 0.1])
print(track.bmag.shape)               # (2, 3)
```

Radii use solar radii measured from Sun center. Angles use Carrington degrees. Positive br points outwards, positive btheta southward and positive bphi toward increasing longitude. All fields and thresholds use gauss. Invalid unit vectors and their local derivatives are zero. Use the mask when reducing directions.

Use 1 < radius < rss for shells and samples. Longitude wraps around the stored leading edge. Coordinates broadcast in the usual PyTorch way. At the poles longitude selects the local tangent basis. Point sampling interpolates Cartesian components in log radius, sine latitude and relative longitude before rotating to the local basis.

| Object | Vector or map shape for a 180 × 360 map with nr=100 |
|---|---|
| sol.source_surface_br | 180 × 360 |
| sol.shell(1.5).vectors | 181 × 361 × 3 |
| sol.sample with scalar coordinates | 3 |
| sol.grid().vectors | 101 × 181 × 361 × 3 |

Use `volume = sol.grid()` only when the entire collocated grid is needed. Its vectors alone occupy about 151 MiB at the above resolution in float64. Shells and volumes provide radius, latitude and longitude coordinates. Their final longitude column repeats the first and should be excluded from statistics. Exclude both poles for angular medians. Use the direct radial map for boundary diagnostics. The collocated outer layer retains the small transverse averaging residual of the original solver.

## Plot and export

```python
fig, axes = sol.plot()
fig.savefig("overview.pdf", dpi=200)
fig, ax = sol.plot_map(radius=1.5, component="btheta")
fig, axes = sol.plot_maps(radii=[1.1, 1.5, 2.0], component="br")
sol.write_source_surface("source.fits.gz")
```

The overview compares the balanced photospheric input with the direct source map. The dark contour marks the polarity reversal where both signs occur. The vertical ticks are latitude in degrees, spaced uniformly in sine latitude on the grid. Interior components are br, btheta, bphi and bmag. At either boundary only br is accepted. Each panel has an independent scale in G. Rounded limits use the 90th percentile of absolute photospheric field and the 99th percentile elsewhere. Colorbar extensions mark clipping. The data tensors retain the full range.

The plot functions return editable Matplotlib objects. Pass ax to plot_map to embed it. Call pyplot.show() yourself in an interactive session. Export writes detached source Br to FITS with CEA or CAR coordinates, RSS, NR, PFSSVER, MEANBR, history and available observation metadata. It preserves existing files unless overwrite=True. The exported field belongs to the outer boundary.

## Differentiate the full unsigned flux

```python
import torch
rss = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
model = pfss.Model(mag, rss=rss)
flux = model.open_flux()
dflux_drss, = torch.autograd.grad(flux, rss)
```

The derivative is in Mx per solar radius. An interior shell at fixed radius and a moving grid index describe different derivatives. Rebuild the model after modifying inputs or consuming a gradient graph. Display and FITS operations detach copies. The numerical products keep their tensor connections.
