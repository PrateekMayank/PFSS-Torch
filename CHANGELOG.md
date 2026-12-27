# Changes

## 1.2.0

- Added [spheroidal and harmonic boundaries](docs/shapes.md), local normal field, flux per steradian and spherical controls matched by mean radius.
- Added shape derivatives through PyTorch, forward field-line tracing and photospheric open masks on both latitude grids.
- Added three offline examples and an optional GONG comparison. Existing spherical and experimental imports remain available.

## 1.1.0

- Read individual Carrington ADAPT realizations and solve directly on their linear latitude grid. Flux integrals and magnetogram corrections account for the area of each cell. GONG synoptic maps retain the equal-area default. See the [ADAPT guide](docs/adapt.md).

## 1.0.0

First public release of the spherical PFSS solver and its Python interface.

- Solve on an equal-area grid, sample physical positions and compute unsigned open flux in Mx.
- Read and export FITS products, trace field lines and view them offline in 3D.
- Differentiate scalar observables, adjust a magnetogram and fit a bounded source radius.
- Include a reproducible synthetic example, regression tests and an external 60-map validation procedure.

The solver and public numerical methods are unchanged from the validated 0.8.0 build. The shaped-surface and white-light APIs remain experimental.

## 0.8.0 · Development build

- Run the README, Python guides and example programs in minimal and solar environments.
- Add an offline synthetic FITS fixture option and verify optional dependency errors.
- Replay the external GONG archive in isolated staging directories and compare results with the manuscript.
- Document numerical tolerances and the tested CPU configuration. Expose the all extra for stable runtime features.

## 0.7.0 · Development build

- Adjust scales, polar caps, real harmonics, dipole geometry and flux-balanced bipoles.
- Compute and plot pixel, harmonic and radius derivatives of scalar observables.
- Fit a source radius, project local adjustments at fixed first-order flux and run synthetic joint recovery.
- Add offline tests and four external GONG validation scripts.

## 0.6.0 · Development build

- Trace physical field-line paths and report validity, polarity, footpoints and radial expansion factors.
- Compute photospheric open-field masks and seam-joined source neutral curves.
- Render static 3D views and export self-contained interactive HTML. The solar extra now includes tracing.
- Add analytic tests and comparison tools for the external pfsspy and GONG archives.

## 0.5.0 · Development build

- Add Model and Solution for direct source fields, open flux in Mx and on-demand products.
- Expose shells, broadcast point samples in Carrington degrees and collocated volumes.
- Add Matplotlib map views and source-surface FITS export. The solar extra combines io and plot.
- Include the updated PFSS-Torch mark and field-product examples.

## 0.4.0 · Development build

- Add Magnetogram, data.example and read, with optional FITS and SunPy support through the io extra.
- Validate full-Sun radial CEA geometry, preserve original inputs and expose the mean correction.
- Add synthetic I/O and gradient tests and a separate 60-map archive comparison tool.

## 0.3.0 · Development build

- Migrate the spherical solver and magnetogram controls to an installable src layout.
- Keep the existing tensor API, including the optional inner radius, the original component order and native flux units.
- Load shaped-surface models only when requested. Keep their supporting modules under experimental with compatibility imports.
- Run numerical regression tests against a synthetic pfsspy 1.2.0 reference without the research archive.
