# PFSS-Torch 1.2.0

Change the shape of the source surface while keeping the photosphere fixed. Compare oblate and prolate spheroids with matched spheres, or fit smooth deformations with real harmonics through degree four. Differentiate the unsigned open flux in PyTorch, trace field lines and map open footpoints. Existing spherical Model calls and legacy experimental imports remain available.

```sh
python -m pip install --upgrade "pfss-torch[solar]==1.2.0"
```

The core installation suffices for fields and gradients. Tracing uses the trace or solar extra. Check convergence for large distortions. The validation against pfsspy applies to the spherical solver.

[Shape guide](https://www.prateekmayank.com/pfss-torch-docs.html#shapes) · [Examples](https://github.com/PrateekMayank/PFSS-Torch/tree/v1.2.0/examples) · [PyPI](https://pypi.org/project/pfss-torch/1.2.0/)
