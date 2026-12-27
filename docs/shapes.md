# Source surface shape

A sphere moves every point of the boundary together. A spheroid can bring the poles closer to the Sun while moving the equator outward. Both use the same flux-balanced radial field on the spherical photosphere. The field meets the outer surface at right angles, so on a slope it has a transverse component in spherical coordinates.

## Compare two shapes on one map

Install `pfss-torch>=1.2.0`. The built-in map is a tilted dipole. No download or optional dependency is needed.

```python
import pfss_torch as pf

mag = pf.data.example()
for e, p in [(3., 2.), (2., 3.)]:
    s = pf.solve_spheroid(mag, equatorial=e, polar=p)
    control = s.matched_model()
    print(s.mean_radius.item(), s.open_flux().item(), control.open_flux().item())
```

The first case is oblate and the second prolate. Radii are in solar radii. The reference sphere uses the solid-angle mean of the radius at angular cell centers. Even when the two extrema are identical, the mean depends on which axis is longer. Each control uses its own radius, the same map and radial resolution. Equal axes recover the sphere. For a fixed 2.5 reference use `pf.Model(mag, rss=2.5)`.

## Boundary maps and volume

Both `solve_spheroid(magnetogram, *, equatorial, polar, nr=100, degree=24)` and `solve_harmonic(magnetogram, *, mean_radius, coefficients, nr=100, degree=24)` return a `SurfaceSolution` in double precision. Use a Magnetogram from `pf.read`, `pf.data.example` or `pf.Magnetogram.from_array`. GONG and native linear-latitude ADAPT grids retain their pixel weights.

| Quantity | Meaning |
|---|---|
| `radius`, `mean_radius` | Outer radius map and angular mean in solar radii |
| `br`, `bn` | Signed radial and outward normal field on the boundary in G |
| `solid_angle` | Pixel solid angles in sr, summing to 4π |
| `flux_density` | Unsigned flux per unit solid angle in Mx/sr |
| `open_flux()` | Integral over the surface in Mx, including both polarities |
| `matched_model()` | Spherical Model with the same angular mean radius |
| `field.vectors`, `field.radii` | Node components (radial, colatitudinal, azimuthal) in G and local radii in solar radii |

Maps follow the magnetogram's latitude and longitude order. The volume has nr + 1 layers, both polar edges and the repeated longitude edge. A fixed layer generally samples different heights in different directions. Use the local radii when comparing fields at a given physical height.

For outward unit normal n and radial unit vector u, let μ = n · u. The normal field is Br/μ and the physical area per steradian is (S R☉)²/μ for local radius S. Thus the unsigned flux per steradian is |Br| (S R☉)²/μ². The package uses R☉ = 6.957 × 10¹⁰ cm. Multiply by solid_angle once before summing. This counts changes in surface area as well as field strength.

## Shape gradients

Real spherical harmonics give smooth longitude-dependent boundaries. Pass 3, 8, 15 or 24 coefficients for degrees 1 through 1, 2, 3 or 4, respectively. Within each degree ℓ, orders run from −ℓ to ℓ. Index ℓ² + ℓ + m − 1 is zero based. Negative orders use sine, positive orders cosine, with the Condon–Shortley phase and orthonormal real normalization. Longitude starts at the map's leading edge. We subtract the sampled solid-angle mean of the expansion before adding mean_radius.

```python
import torch
import pfss_torch as pf

c = torch.zeros(8, dtype=torch.float64)
c[5] = -0.12
c.requires_grad_()
s = pf.solve_harmonic(pf.data.example(), mean_radius=2.5,
                      coefficients=c, nr=32, degree=12)
gradient, = torch.autograd.grad(s.open_flux(), c)
print(gradient[5].item())
```

This is the derivative in Mx per solar radius of the axisymmetric quadrupole coefficient. Tensor axes, harmonic coefficients, mean radius and input field retain gradients. Recompute after an optimizer step. The absolute value has a kink at zero field. Large perturbations can reverse polarity. Compare gradients with small finite steps using [shape_gradients.py](../examples/shape_gradients.py).

## Trace the field

Install `pfss-torch[trace]` and run [shape_tracing.py](../examples/shape_tracing.py). Both geometries support `s.trace(n_seeds=128)` or `s.trace([[1.16, -15., 150.]])`. Explicit seeds are rows of radius, latitude and Carrington longitude in degrees, strictly between the photosphere and the local boundary. The returned paths use the same coordinates. Each path has a status and polarity. The default RK4 step is 0.004 solar radii. Check smaller steps near boundaries. For `h = s.coronal_holes()`, use `h.valid` before interpreting `h.open`. Tracing runs on the CPU and is a forward diagnostic. The spherical expansion factor and spherical shell exports do not apply to this geometry.

## Resolution and scope

The solver starts from the spherical solution at the mean radius and fits a homogeneous Laplace correction that preserves the inner radial field. It minimizes variations in the outer potential using a finite set of angular modes. The degree argument truncates this correction, independently of the surface coefficients. Use a positive degree below both the latitude count and half the longitude count. Start with a smooth boundary well outside the photosphere. The solver checks cell centers and vertices, and requires enough radial extent for interpolation. These checks do not guarantee enclosure between samples or convergence for every deformation. Increase nr and degree separately and check the observable of interest. A full volume and its gradients can require substantial memory. Use torch.no_grad() for forward studies.

## Reproduce the comparison

Run [surfaces.py](../examples/surfaces.py) with no arguments or supply the GONG CR 2301 map after installing the io extra.

```sh
python examples/surfaces.py mrnqs250826t1321c2301_000.fits.gz
```

With 360 × 180 cells, nr = 100 and degree = 24, the oblate and prolate means are 2.58246 and 2.25680. The corresponding unsigned fluxes are 4.576 and 5.381 × 10²² Mx. Their matched spheres give 4.378 and 5.150 × 10²² Mx. Summing absolute differences in pixel flux before dividing by the matched total gives 31.40% and 24.08%. Summing signed differences in those unsigned pixel fluxes gives net increases of 4.52% and 4.47%. Repeat the calculation per map before taking medians. These prescribed shapes test sensitivity. They do not establish which boundary best represents the Sun.
