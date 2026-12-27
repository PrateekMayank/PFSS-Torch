# Numerical validation

See [Source surface shape](shapes.md) for the non-spherical solver, its conventions and worked examples.

The 1.0.0 numerical implementation is unchanged from the 0.8.0 validation run. The reference archive contains 60 GONG synoptic magnetograms from five intervals spanning CR 2080 to 2314. Each map has 360 longitudes, 180 equal-area latitude rows and 100 radial cells in the reference solve. All 60 input checksums were verified before comparison.

## Field agreement

Both solvers used a spherical source surface at 2.5 solar radii. The table compares PFSS-Torch with pfsspy 1.2.0 in CPU float64.

| Relative difference | Median | Maximum |
|---|---:|---:|
| Grid vector field | 9.36 × 10⁻¹³ | 9.55 × 10⁻¹² |
| Volume-weighted vector field | 9.72 × 10⁻¹³ | 5.57 × 10⁻¹² |
| Direct source map | 7.17 × 10⁻¹² | 1.34 × 10⁻¹¹ |
| Unsigned open flux | 1.82 × 10⁻¹³ | 5.70 × 10⁻¹³ |

The radial field signs agreed over 392,688,000 samples. The two solvers share a discretization. Analytic harmonic tests provide a separate check. Agreement between numerical methods does not measure accuracy against the Sun.

## Field lines and gradients

A common tracer on the two vector fields agreed on the connectivity of all 46,075 jointly resolved pairs. Five pairs were unresolved. With each package's own integrator, 52 of 45,896 valid pairs differed in open or closed status. Check validity flags near boundaries.

The checks covered 15 real harmonics, four source radii and constrained changes at 648 sites on each map. For 584 direct extrapolations the largest difference from the linearly superposed vector rotation was below 10⁻⁹ degrees. The normalized direction and absolute flux remain nonlinear. Inspect measured changes when using a finite step.

All 1,200 nonzero axial offsets admitted a bounded radius fit. Independent pfsspy extrapolations at the 120 endpoints gave a maximum fractional flux residual below 10⁻¹¹. This demonstrates a model calibration with a known perturbation. It does not establish a unique observational solution.

## Reproduce the checks

[Offline tests](verification.md) use synthetic inputs. [Full archive replay](reproduction.md) needs the separate research scripts, original data and reference environment. Those files are outside the software distribution. The hardware checks do not establish GPU precision or speed.
