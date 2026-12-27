# Differentiable magnetogram controls

See [Source surface shape](shapes.md) for the non-spherical solver, its conventions and worked examples.

## Quick start

Use a synthetic tilted dipole or a full-Sun equal-area or linear latitude map in gauss. Rows increase from south to north and columns cover one period in increasing longitude.

```python
import torch
from pfss_torch import MagnetogramControls, PFSS

s = PFSS()
c = MagnetogramControls(lmax=3)
M = c.dipole(1., tilt_deg=30., longitude_deg=45.)
north = M.new_tensor(0., requires_grad=True)
coeff = M.new_zeros(len(c.names), requires_grad=True)
m = c(M, north=north, coefficients=coeff)
flux = s.unsigned_open_flux(m)
dn, dc = torch.autograd.grad(flux, (north, coeff))
print(flux.item(), dn.item(), dict(zip(c.names, dc.tolist())))
```

The derivative `dn` is per unit gain fraction. Multiply by 0.10 for the first-order prediction of a 10% gain. For a finite change recompute the observable. A slope for an unsigned quantity can change when polarities switch.

```python
# One experiment at a time, with no change to the original M.
polar = c(M, north=.10)
harmonic = c(M, coefficients={"C2_0": .1})
rotated = c(M, pixels=c.dipole_adjustment(M, tilt_change_deg=5.))
patch = c.bipole(.10, lon_deg=140., lat_deg=-15., separation_deg=12.,
                 tilt_deg=25., width_deg=4.)
batch = torch.stack([polar, harmonic, rotated, c(M, pixels=patch)])
print(s.unsigned_open_flux(batch, 2.5))
directions, valid = s.shells(batch, [1.1, 1.5, 2.1]).unit_vector(1.e-6)
```

## Definition and defaults

For the original signed input $M$, global fractional gain $a$, fractional cap gains $p_N,p_S$, additive real harmonic coefficients $c_i$ and pixel correction $D$,

$$M_{\rm eff}=\Pi_0\left[(1+a+p_Nw_N+p_Sw_S)M+\sum_i c_iY_i+D\right],\qquad
\Pi_0 X = X-\langle X\rangle_{\rm pixels}.$$

- All gains refer to the same original map. They add, with no cross terms. A global gain of 0.10 multiplies the original map by 1.10. For a positive multiplier this preserves orientation. The solver removes the remaining numerical mean again. A zero-control pass returns the mean-free version of the map and the reference PFSS solution.
- Northern and southern masks are mirror images. Let t be the cap latitude minus cap_start divided by (cap_full − cap_start), clipped to [0,1]. Use the northern latitude for north and its negative for south. The weight is (1 − cos πt)/2. Defaults are 55° and 70°. The weighted correction is zero outside the cap before balancing. Removing the mean adds a constant compensation everywhere. The masks act on the raw unbalanced input.
- On a grid with centers s = sin(latitude) and longitude φ, Cℓ_m and Sℓ_m are proportional to associated Legendre functions of s times cos(mφ) and sin(mφ). The Condon–Shortley sign is omitted. Subtract the area-weighted mean and rescale each pattern to unit area-weighted RMS on the chosen grid. The coefficient unit is the field unit of M. These are additive perturbations, not the tabulated coefficients of a different normalization. Orthogonality between degrees need not hold exactly after sampling. Never treat the parameters as independent uncertainties by default.
- Degree one comprises z, x and y in the order C1_0, C1_1, S1_1. C2_0 compares poles with equator. Order one quadrupoles change sign across the equator and order two has four sectors. The axial octupole has four latitude bands. Higher orders add more alternating longitude sectors. For m > 0 the sine pattern is shifted by 90°/m from the cosine pattern. Axisymmetric modes have no sine partner.
- Angles use degrees. Set lon0 to the longitude of the leading edge of the first column, default 0°. The maximum degree is configurable. It limits the perturbation basis only. The original map is never truncated. Use c.names for the coefficient order. A tensor or partial dictionary is accepted, with optional leading batch dimension. The basis size is L(L+2) maps for degree limit L. Large L uses proportional memory and discrete sampling matters.
- c.dipole(strength, tilt_deg=..., longitude_deg=...) adds a field equal to the strength times the dot product of its axis and the local radial unit vector. Strength is the continuous polar peak, distinct from an RMS-normalized coefficient. Tilt runs from north. c.dipole_components(M) returns the Cartesian least-squares dipole on the cell centers. c.dipole_adjustment(M, gain=..., tilt_change_deg=..., lon_change_deg=...) returns the difference between the new and old fitted dipoles. Add that difference as pixels. The residual map is preserved. For purely axial or zero dipoles choose an explicit axis or Cartesian modes because longitude is undefined.
- c.bipole(flux, lon_deg=..., lat_deg=..., separation_deg=..., tilt_deg=..., width_deg=...) uses two spherical exponential lobes. Their centers are at opposite half-separations from the chosen location along the same great circle. Tilt runs from local east toward north. Each density is proportional to exp(dot(center, radial unit vector)/σ²), with width σ converted to radians. Each lobe integrates to the specified absolute flux before overlap. Positive flux places the positive lobe along the heading. Overlap reduces total unsigned flux. The signed sum is zero on the discrete grid, including across the longitude seam. Choose widths resolved by the local cells. To vary shape, start from a nonzero flux.
- Any map or pixel tensor can receive gradients. Differentiating through a single pixel also includes global compensation. The default grid has 64,800 pixels. Fields use the same units as M. Integrating unsigned flux over the sphere gives G R☉² for gauss. To obtain Mx multiply by the chosen solar radius squared in cm².

## Reuse exact unit responses

The field is linear in the boundary at fixed geometry. This allows mixtures of precomputed responses without a new PFSS solve. Use a snapshot for a fixed background, source radius and requested heights.

```python
table = c.responses(s, M, radii=[1.1, 1.5], rss=2.5,
                    modes=["C1_0", "C2_0"], extra={"patch": patch})
weights = {"north": .10, "C1_0": .05, "patch": .5}
field = table.shells(weights)
outer = table.source_surface(weights)
print(table.names, table.unsigned_open_flux(weights))
direct = c(M, north=.10, coefficients={"C1_0": .05}, pixels=.5*patch)
torch.testing.assert_close(outer, s.source_surface(direct))
```

The amplitude, north and south patterns are always first. Extras are scaled by their weights without automatic normalization. Rebuild for new geometry, background, masks or patterns. Only mixture weights remain differentiable through a snapshot. Use c(M, ...) followed by the regular solver for gradients with respect to the original map, spot geometry, dipole orientation or source radius. A common scalar radius can be used for a batch or a different radius per map for the native grid and direct source path.

## Interpretation

Let $\delta\mathbf B=P_R\,\delta M$. The signed field strength derivative is $\hat{\mathbf B}\cdot\delta\mathbf B$. The angle derivative magnitude in radians is
$$
\frac{\left|\delta\mathbf B-\hat{\mathbf B}(\hat{\mathbf B}\cdot\delta\mathbf B)\right|}{|\mathbf B|}.
$$
For a finite change, compute $\mathrm{atan2}(|\mathbf B\times\mathbf B'|,\mathbf B\cdot\mathbf B')$. The angular rate can become large near nulls. The open flux derivative at fixed $R$ is
$$
\delta\Phi=R^2\Delta\Omega \sum \mathrm{sign}(B_r)\delta B_r.
$$
For radius differentiation, include the changing sphere area. At exact zero the absolute value uses a zero subgradient. Flux and direction are nonlinear observables and must be evaluated after mixing fields.
