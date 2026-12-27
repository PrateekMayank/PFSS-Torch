# PFSS-Torch documentation

Start with the [offline example](../README.md) and a 1 G tilted dipole. The [example programs](../examples) can also run on local radial magnetograms.

| Task | Guide |
|---|---|
| Prepare a magnetogram or convert units | [FITS and SunPy](magnetograms.md) |
| Select a Carrington ensemble member on a linear latitude grid | [Native ADAPT maps](adapt.md) |
| Vary the boundary and compute shape gradients | [Source surface shape](shapes.md) |
| Sample fields, plot shells and export maps | [Field products](products.md) |
| Trace open and closed lines | [Topology](topology.md) |
| Differentiate an observable or calibrate a radius | [Sensitivity and optimization](sensitivity.md) |
| Work with control bases in PyTorch | [Tensor controls](controls.md) |
| Examine the staggered grid and mathematical conventions | [Formulation](formulation.md) |
| Check the numerical comparisons | [Validation](validation.md) |
| Run the offline tests or the external analyses | [Testing](verification.md) and [reproduction](reproduction.md) |

The original [interface design](design.md) records the development decisions. Use the guides above for current examples.
