# PFSS-Torch 1.1.0

PFSS-Torch now reads Carrington ADAPT magnetograms on their native, uniformly spaced latitude grid. Select a realization from a FITS ensemble and pass it to the same model interface you use for GONG. The solver accounts for differences in cell area when balancing the field, integrating open flux and normalizing magnetogram adjustments. GONG synoptic maps retain the equal-area default.

## Install or upgrade

```sh
python -m pip install --upgrade "pfss-torch[io]==1.1.0"
```

Use the `solar` extra for plotting and field-line tracing. The base package still requires only NumPy and PyTorch.

## Use a Carrington ensemble

```python
import pfss_torch as pt

mag = pt.read("adapt40311_044012_202607310200_i00005600n1.fts.gz", realization=0)
model = pt.Model(mag, nr=100, rss=2.5)
field = model.solve()
print(model.open_flux().item())  # Mx
```

The first member is indexed by zero. The reader supports full-Sun, fixed Carrington ADAPT products. Use the [guide and sample data](https://www.prateekmayank.com/pfss-torch-docs.html#adapt) or the [command-line example](https://github.com/PrateekMayank/PFSS-Torch/blob/v1.1.0/examples/adapt.py).

[PyPI](https://pypi.org/project/pfss-torch/1.1.0/) · [Documentation](https://www.prateekmayank.com/pfss-torch-docs.html) · [Changelog](https://github.com/PrateekMayank/PFSS-Torch/blob/v1.1.0/CHANGELOG.md)
