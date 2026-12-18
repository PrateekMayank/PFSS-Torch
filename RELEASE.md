# PFSS-Torch 1.0.0

PFSS-Torch computes a potential coronal field from a radial magnetogram. A single reverse pass can measure how a scalar such as unsigned open flux responds to every photospheric pixel and the source-surface radius.

## Getting started

```sh
python -m pip install "pfss-torch[solar]"
```

The [quick start](https://github.com/PrateekMayank/PFSS-Torch/blob/v1.0.0/README.md) uses a synthetic tilted dipole and runs offline. Install the base package for NumPy and PyTorch alone.

## Included in this release

- Read radial CEA FITS maps and work with SunPy.
- Evaluate field maps, shells and point samples. Trace open and closed paths and export a rotatable HTML view.
- Differentiate a scalar measurement, adjust polar fields or harmonic coefficients, and calibrate a source radius.
- Run offline tests and examples without downloading solar observations.

## Validation and scope

The core reproduces the 60-map comparison with pfsspy 1.2.0. The median relative vector-field difference was 9.36 × 10⁻¹³ on CPU in double precision. [Validation details](https://github.com/PrateekMayank/PFSS-Torch/blob/v1.0.0/docs/validation.md) describe the grids and unresolved traces. Tracing and discrete classifications do not propagate gradients. The shaped-surface and white-light modules remain experimental.

Please cite the software version used in your work. The repository includes a citation file, license and upstream attribution.
