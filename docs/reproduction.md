# Reproducing the numerical results

For the new boundary tests and CR 2301 example see [Source surface shape](shapes.md). The original spherical analysis supports two levels of checks. The first runs without observations. The second uses the trusted external research tree and the original 60 GONG files. Neither requires changing the research tree. The runtime never imports the reference solver.

## Check the installed package

Build a wheel and source distribution with `python -m build`. Unpack the source distribution and use the paths below from an empty working directory. Set SRC to the unpacked source directory and WHEEL to the absolute path of the wheel. Use separate fresh environments for the two profiles.

**Minimal environment**

```sh
python -m pip install "$WHEEL"
python -m pip check
python -I -m unittest discover -s "$SRC/tests" -v
python -I "$SRC/tools/check_examples.py" minimal --report minimal.json
```

**Solar environment**

```sh
python -m pip install "$WHEEL[solar]"
python -m pip check
python -I -m unittest discover -s "$SRC/tests" -v
python -I "$SRC/tools/check_examples.py" solar --report solar.json
```

The checker reads Python blocks from the README and guides in order, then runs each standalone example. Each page has its own namespace and temporary output directory. The solar profile draws every Matplotlib figure with Agg and checks the exported products. Provide `--gong /path/to/CR2301.fits.gz` to exercise the GONG examples with an observation. Otherwise it generates a synthetic CEA file. The minimal profile runs all core examples and requires the expected missing dependency error for each optional block. Its JSON record distinguishes those checks from executed calculations.

## Replay the archive

This workflow **runs Python code from the supplied research tree**. Use a trusted copy of that tree. Set RESEARCH to its root, GONG to the raw input directory, and OUT to a fresh directory for results. Run from a separate reference environment with the wheel and the solar and validation dependencies. The reference solver is pfsspy 1.2.0. Allow additional disk space for temporary arrays.

```sh
set -e
for task in comparison controls local height radial isotropic spatial direct joint refine endpoints
do
    python -I "$SRC/tools/replay.py" "$RESEARCH" "$GONG" "$OUT/$task" "$task"
done
python -I "$SRC/tools/verify_archive.py" "$RESEARCH/manuscript/analysis" "$OUT"
```

Each job checks all 60 SHA-256 values, loads the installed package, and runs the original analysis in a temporary directory. The direct solves use the newly computed local and spatial results. The two endpoint checks depend on the new joint fits. The comparison writes a verification.json file with tolerances, checksums and maximum differences for each array or column. An error stops the workflow. Use a fresh output path for each new run.

| Test | Quantities checked |
|---|---|
| comparison | 60 independent vector solutions and 6,060 radial profiles, including staggered radial polarity |
| controls and local | 20 signed controls per map, three axial modes, local gradients and the constrained CR 2301 example |
| height, radial and isotropic | Four source radii, all 15 low-degree modes, finite rotations, weak-field exclusions and isotropic responses |
| spatial and direct | 648 locations on each map, two parameter spaces, four signed steps, then 584 independent solves plus eight CR 2301 controls |
| joint, refine and endpoints | 1,200 nonzero fits, 60 baselines, 240 geometries, 120 finer-grid fits and 120 independent pfsspy endpoint checks |

The full spatial sweep uses linearity at fixed source radius to avoid solving hundreds of thousands of separate fields. The direct solves test this shortcut. The angular metric is the rotation between vectors at a common physical radius. The constraint preserves unsigned flux only to first order.

## Acceptance thresholds

The comparison uses `absolute error ≤ atol + rtol × abs(reference)`. The reference is the stored measurement, which can itself be a difference between two solvers. Discrete labels, map identifiers and polarity changes must agree exactly. Tolerance for a relative field norm is separate from the accuracy of the field itself.

| Quantity | Acceptance criterion |
|---|---|
| Grid, weighted grid, direct outer field and unsigned flux against pfsspy | Each relative difference below 2 × 10⁻¹¹ |
| Archived field comparison numbers | atol 10⁻¹³, rtol 10⁻⁹ |
| Archived controls, height, spatial arrays and pfsspy endpoint statistics | atol 10⁻⁸, rtol 10⁻⁹ |
| Archived local diagnostics, independent spatial solves and joint fits | atol and rtol 10⁻⁹ |
| Direct spatial rotation versus linear superposition | Absolute difference below 10⁻⁹ degrees |
| Fitted fractional flux residual | At most 1.1 × 10⁻¹¹ |
| Independent pfsspy checks of the fitted endpoints | Fractional flux residual below 10⁻⁷ and median rotation difference below 10⁻⁶ degrees |

The reference run used macOS on an Apple M4 with ten CPU cores, 24 GiB memory, Python 3.10.12, PyTorch 2.6.0, NumPy 2.0.2 and CPU float64. The main experiments used four Torch threads, 360 × 180 angular cells and 100 radial cells. The standard radius was 2.5 solar radii. The resolution check used 200 radial cells. These comparisons measure numerical reproducibility on this configuration. They do not certify GPU accuracy or observational performance. Hardware-dependent timings are excluded from numerical equality tests.

See [additional checks](verification.md) for full-grid digests, public FITS, tracing and sensitivity checks.
