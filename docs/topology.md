# Tracing and magnetic connectivity

See [Source surface shape](shapes.md) for the non-spherical solver, its conventions and worked examples.

Use `python -m pip install 'pfss-torch[solar]'` for the full interface. The trace extra alone installs Numba and ContourPy. Base imports keep these optional. The first trace compiles the CPU kernels.

## Start with field lines

```python
import numpy as np
import pfss_torch as pfss

mag = pfss.data.example()  # or pfss.read("gong.fits.gz")
solution = pfss.Model(mag, rss=2.5, nr=100).solve()
lines = solution.trace(n_seeds=500)
fig, ax = lines.plot_3d(longitude=135, latitude=16)
lines.write_html("corona.html")
print(np.unique(lines.status, return_counts=True))
```

Drag in the offline HTML viewer, or focus the canvas and rotate with the arrow keys. The static plot returns editable Matplotlib objects. Both render projected 3D paths with the far side occulted by the magnetogram. The dashed circle outlines the source sphere. Red and cyan show positive and negative open lines. Gold shows closed loops. Unresolved paths and open lines without a signed footpoint are omitted. HTML uses a downsampled display copy. Export to a new file or request overwrite=True.

The default 1,000 deterministic Fibonacci seeds sample equal areas at 1.00001 solar radii for ordinary source heights. For a thin shell the offset is limited to one tenth of the shell thickness. Choose an interior seeding sphere to emphasize long loops. A count of open lines from an interior sphere measures connectivity at that height. Use the photospheric mask for coronal-hole area.

## Choose physical seeds

```python
selected = solution.trace(seeds=[
    [1.0,  65,  20],
    [1.3, -20, 140],
    [2.5,  30, 275],
])
print(selected.footpoints, selected.footpoint_valid)
print(selected.expansion_factor, selected.expansion_status)
```

Explicit rows are (radius in solar radii, Carrington latitude in degrees, Carrington longitude in degrees). Longitudes wrap modulo 360°. The model uses the leading edge of the map in its internal transform. Explicit rows take precedence over n_seeds. Coordinates in each path follow the direction of the magnetic field and can wrap at zero longitude.

| FieldLines attribute | Interpretation |
|---|---|
| paths | Tuple of variable-length arrays with three physical coordinate columns |
| endpoints | Both terminal coordinates per line, including last positions of incomplete traces |
| footpoints, footpoint_valid | Shape (N, 2, 3) and (N, 2). Only valid photospheric ends are populated. Other slots contain NaN |
| valid, is_open | A closed line satisfies valid & ~is_open. A failed trace is excluded |
| status | open, closed, weak_field, integration_limit or invalid_endpoint |
| polarity | Sign of the interpolated photospheric radial field on open paths, zero for closed, unresolved or exact zero |
| expansion_factor | Dimensionless unsigned radial area expansion relative to geometric spreading |
| expansion_status | ok, weak_boundary or the reason the path is ineligible |

For open paths the factor is |Br(1)| / (rss² |Br(rss)|). Bilinear interpolation uses balanced photospheric and direct outer radial face centers in longitude and sine latitude, with periodic longitude and edge clamping beyond the last latitude centers. If either magnitude is at most 10⁻¹² G, the result is NaN. The pfsspy 1.2.0 expansion_factors property uses the magnitude of the collocated field at both ends. It can differ appreciably where the inner field is inclined or varies across a pixel. Polarity based on a radial face can also differ locally from the direction of the collocated trajectory.

## Find open regions and the neutral line

```python
holes = solution.coronal_holes()
if holes.valid.any():
    print("Resolved open area fraction", holes.open[holes.valid].mean())
fig, ax = holes.plot(background="magnetogram")
for curve in solution.neutral_line():
    print(curve.radius, curve.latitude.shape, curve.longitude.shape)
```

One trace starts at each photospheric pixel center. Pixel areas are equal. Masks and signed polarity have the shape of the magnetogram. Use holes.status to inspect unresolved pixels. The plot masks them and marks their locations with crosses. Pass background=None for a plain view. These regions describe PFSS magnetic connectivity, not an EUV intensity measurement.

Neutral curves follow the zero level of the direct source Br. They use a repeated longitude column and join matching segments across the seam. Longitudes remain continuous and can leave the interval [0, 360). A field without a sign change returns an empty tuple.

## Numerical choices

Tracing evaluates the collocated volume once per trace or coronal_holes call. It detaches the field, rotates it into Cartesian components and integrates in float64 on the CPU. A 360 × 180 × 100 grid occupies about 151 MiB per double-precision vector array. Conversion temporarily holds two arrays plus the solver workspace. Masks retain only termination codes. Contours use only the source map.

Cartesian RK4 follows the normalized field in each direction. Trilinear interpolation uses log radius, sine latitude and periodic longitude. Intermediate stages clamp to the radial domain. A segment crossing a boundary is cut at the sphere intersection. Interior seeds require two branches. Boundary seeds include that endpoint and follow the branch entering the domain. An open path joins the inner and outer spheres. A closed path reaches the inner sphere twice. Two outer endpoints or an indeterminate launch are invalid.

The default step is min(0.003, (rss − 1)/20) solar radii. The per-branch budget is ceil(max(12, 4 rss)/step), capped at 100,000 steps by default. Set step_size and max_steps explicitly to test convergence. A stage below 10⁻¹² G or a stalled step shorter than 10⁻¹¹ solar radii stops with weak_field. Boundary launch requires a normalized radial projection above 10⁻¹⁴ in absolute value. Never infer closure from a failed integration. Discrete connectivity and visualization are forward diagnostics. Numerical model fields and open flux remain differentiable.
