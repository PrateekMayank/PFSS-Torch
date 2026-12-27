# From a magnetogram to a fitted model

See [Source surface shape](shapes.md) for the non-spherical solver, its conventions and worked examples.

Start with a GONG FITS file using the solar extra, or use the synthetic example below. The sensitivity tells you how a small change to one input affects a scalar measurement while the other inputs stay fixed.

```python
import pfss_torch as pf
mag = pf.data.example()  # or pf.read("gong.fits.gz")
model = pf.Model(mag, rss=2.5)
s = model.sensitivity("open_flux", wrt=("magnetogram", "rss", "harmonics"))
print(s.summary())
print(s.harmonics["C1_0"])   # Mx per gauss of axial dipole RMS
```

To visualize the result, continue with the plotting extra.

```python
fig, ax = s.plot()          # needs the plot or solar extra
bars, ax = s.plot("harmonics")
```

Each pixel holds a derivative in Mx/G. To predict the change for a whole map, sum the products of pixel derivatives and pixel changes in G. Add `s.rss * delta_rss` for a small change in radius measured in solar radii. Unsigned flux involves an absolute value. A pixel crossing zero can spoil a finite difference check. At exactly zero PyTorch selects a zero slope for that absolute value.

## Change the photosphere

Each call returns a new magnetogram with a history entry. Calls compose in order. PFSS removes the mean at evaluation, so the gradients include that step. All angles use degrees.

| Example | Effect |
|---|---|
| `mag.scale(1.1)` | Increase the signed field by 10% everywhere. |
| `mag.adjust_poles(north=1.2, south=0.9)` | Taper the gains from zero adjustment at 55° absolute latitude to the specified factors at 70°. Override with start and full. |
| `mag.add_harmonic(2, 1, phase="sin", amplitude=.1)` | Add a quadrupole with signed RMS coefficient +0.1 G. The background retains all scales. |
| `mag.adjust_dipole(factor=1.1, tilt_change=5, longitude_change=2)` | Change the fitted degree-one field while preserving the residual. Tilt increases away from north. Use degree-one harmonics if the axis has undefined longitude. |
| `mag.add_bipole(flux_mx=1e22, latitude=20, longitude=140)` | Add opposite lobes with signed flux per lobe before overlap. Positive flux places the positive lobe along the heading. Defaults are separation 12°, width 4°, tilt 0° from increasing longitude toward north. |

Real modes omit the Condon–Shortley sign and have zero area-weighted mean and unit area-weighted RMS on this equal-area grid. For order zero only cosine contributes. Each positive order gives cosine and sine. The default lmax of 3 spans 15 modes. Keep lmax modest as the basis stores a map per mode and the constrained projection uses a QR decomposition.

## Local measurements and a flux constraint

```python
point = dict(radius=1.5, latitude=-15, longitude=150)
local = model.sensitivity("bphi_normalized", **point)
q = model.constrained_perturbation("bphi_normalized", **point,
                                   amplitude=.1, basis="harmonics", lmax=3)
if q.status == "ok":
    print(q.predicted_change, q.actual_change, 100*q.flux_change/s.value)
```

Choose br, btheta (southward), bphi or bmag in G, or the dimensionless signed component Bφ/|B|. This component measures a local direction, not an angle. A field at or below the threshold (default 1e-6 G) cannot be used for this direction. Point coordinates stay fixed as the source radius changes. To follow the moving boundary use a custom scalar such as `model.sensitivity(lambda sol: sol.source_surface_br.square().mean())`. Custom functions must return a finite real scalar tensor connected to the solution. Units are user-defined.

The constrained step removes the component along the flux gradient within the chosen space. Use `basis="pixels"` to access the full map. The RMS of delta_br equals the absolute amplitude in G and a negative amplitude reverses the perturbation. The flux constraint holds to first order. A fresh solve gives actual_change and flux_change in the observable's own units and Mx respectively. A degenerate objective or constraint returns a zero step and a diagnostic status.

## Match a target flux

```python
changed = mag.add_harmonic(1, 0, amplitude=.1)
fit = pf.Model(changed).fit_radius(target_open_flux=s.value, bounds=(1.6, 4.0))
if fit.converged:
    matched = pf.Model(changed, rss=fit.rss).solve()
print(fit.status, fit.residual)
```

With plotting installed, inspect the accepted steps.

```python
fig, axes = fit.plot_history()
```

The fit holds the changed map fixed and uses Newton steps with a bisection fallback. The signed residual is (flux − target) / target. Check for an unreachable target or exhausted iterations before using the result. Use float64 for tight tolerances. Many pairs of maps and radii can match one flux.

## Optimize several inputs with PyTorch

Sensitivity and fit results are detached diagnostics. To train through a control use the ordinary tensor path.

```python
import torch
a = mag.br.new_tensor(0., requires_grad=True)
trial = mag.add_harmonic(1, 0, amplitude=a)
slope, = torch.autograd.grad(pf.Model(trial).open_flux(), a)
torch.testing.assert_close(slope, s.harmonics["C1_0"])
```

[Joint inversion](../examples/invert.py) uses L-BFGS to recover a known axial error and radius from a noiseless synthetic source map. Its history includes line-search evaluations. That target carries spatial information absent from integrated flux. Recovery in this controlled test does not establish uniqueness or accuracy on observations.

Run `python examples/sensitivity.py --out plots` for three diagnostic plots, or insert a GONG path before --out.
