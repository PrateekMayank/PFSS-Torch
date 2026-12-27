# Numerical checks

Use the current interpreter to install this checkout, then run `python -m unittest discover -s tests -v`. Only NumPy and Torch are needed for the offline suite. The CUDA test skips when CUDA is unavailable.

- The analytic tests compare tilted harmonics with continuous solutions. Staggered face diagnostics check divergence, curl, net flux and outer tangential field.
- The small synthetic pfsspy 1.2.0 fixture uses a seed-41 normal map, 12 × 24 cells, 9 radial cells and rss = 2.35. Regeneration with `python tools/freeze_reference.py` requires the validation extra and replaces the fixture. Review numerical differences before accepting a new baseline.
- Gradient tests cover radius changes, map perturbations, forward and reverse derivatives, shell interpolation, point samples, controls and additive block objectives.
- The installed-wheel check should use an empty working directory with no checkout on PYTHONPATH. Extract the source distribution and run the tests from that archive against the installed wheel.
- The separate research archive supplies the GONG maps and the manuscript comparisons. A same-environment migration check can compare full-array hashes. Cross-platform tests use numerical tolerances because floating-point reductions can vary.

## Compatibility

The primary imports are PFSS, Field, MagnetogramControls, Responses and balance. The legacy solver and controls paths remain available. The public shape interface consists of solve_spheroid, solve_harmonic and SurfaceSolution. Low-level research modules remain experimental. Original import paths remain valid in this build. Importing the spherical solver alone does not load this family.

Study-specific coherent, separated and ridge_loss modules belong to the research workspace. They remain there with their tests. The standard package never imports those studies.

## Magnetogram checks

Install the io extra to run the FITS and SunPy tests. Synthetic cases cover a longitude wrap, all four axis directions, T-to-G conversion, autograd, HDU selection, missing times, invalid headers and masked or nonfinite data.

The external archive test takes a GONG directory, a Phase II reference directory with manifest.json and baseline.json, and a results directory.

```sh
python tools/validate_gong.py /path/to/gong /path/to/package_phase2 /path/to/results
```

This is a same-environment regression check using four CPU threads. It verifies the 60 input checksums, raw values, mean removal, SunPy conversion, coordinates and FITS round trips. It compares each full grid, three shells, source map, open flux, pixel and radius derivatives and 15 harmonic projections with saved values or SHA-256 hashes. The output files are rotations.csv and installed.json. Observational data and baselines remain external.

## Field products

Run the archive comparison with the solar extra in the reference environment.

```sh
python tools/validate_products.py /path/to/gong /path/to/package_phase2 products.csv
```

This checks the public source map, three shells and volume against the archived digests. It compares flux and radius gradients in Mx with converted tensor references. It also checks 147 physical samples per rotation, including both poles and both sides of the longitude seam, and reopens each exported source map. Synthetic tests independently cover nonzero longitude offsets, broadcasting, gradient preservation, masks and boundary restrictions. They disable grid construction when testing the direct source paths.

## Topology comparison

The offline tests include the last closed dipole line, polar expansion, the equatorial neutral curve, periodic contours, both magnetic signs, boundary launches and failure masks. The external comparison uses the Phase II manifest and 60 GONG files. Use a dedicated reference environment with pfsspy 1.2.0, streamtracer 2.3.0, SciPy and the solar extra. Allow about 10 GB for the temporary reference grids.

```sh
python tools/reference_topology.py GONG_DIR PHASE2_DIR/manifest.json CACHE
python tools/validate_topology.py GONG_DIR PHASE2_DIR/manifest.json CACHE RESULTS
python tools/topology_resolution.py GONG_DIR CACHE RESULTS
python tools/check_native.py GONG_DIR CACHE RESULTS
```

The 768 interior seeds per rotation match the manuscript convention at 1.3 solar radii. Both solvers use 100 radial cells and rss=2.5. One comparison holds the Cartesian integrator fixed on the two solver grids. A second uses pfsspy FortranTracer with step_size=0.25 radial cells and 6,000 steps. For the latter, require two endpoints within 0.01 solar radii of a boundary and no step-limit flag. Report invalid pairs separately. The last script tests the native expansion property and repeats limited traces with 24,000 steps. Full photospheric masks use the common Cartesian tracer. Compare the intersection and union only where both are resolved.

## Sensitivity and optimization

The offline suite includes synthetic controls, derivative checks, fitting failures and plotting. For external validation, set GONG to the input directory, A to the Phase II archive with manifest.json and baseline.json, M to the manuscript analysis directory, and O to an output directory. Each run checks input SHA-256 hashes.

```sh
python tools/validate_sensitivity.py "$GONG" "$A" "$O"
python tools/validate_derivatives.py "$GONG" "$A/manifest.json" "$O"
python tools/validate_constraints.py "$GONG" "$A/manifest.json" "$M/spatial/sample.npz" "$O"
python tools/validate_fits.py "$GONG" "$A/manifest.json" "$M/joint/curves.csv" "$O"
```

Compare the original fixed-step results in gradients.csv with polarity-aware steps in derivatives.csv. The local check samples three sites per map, two amplitudes and both parameter spaces. The radius check includes the zero control and every signed axial offset in the reference sweep. The joint test uses a synthetic full-map target and records every evaluation in recovery.csv.
