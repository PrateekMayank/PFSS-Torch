# Original interface design

> Historical design record. For current behavior and working examples, see the [user guides](README.md).

**Decision record 01 · Target v1.0 · 17 December 2026**

This document fixes the intended public names, defaults, scientific conventions and compatibility requirements for implementation. Executable Python blocks are checked against the installed package. Signature blocks record the original design targets. See the topic guides for current defaults.

## 01 · First use

A user starts with a radial magnetogram, chooses the source surface and asks for a specific physical product. A full three-dimensional vector grid is an explicit choice.

```python
import pfss_torch as pfss

mag = pfss.data.example()                  # offline tilted dipole
model = pfss.Model(mag, rss=2.5, nr=100)
solution = model.solve()

flux_mx = model.open_flux()
s = model.sensitivity("open_flux", wrt=("magnetogram", "rss"))
print(s.summary())
```

With plotting installed, continue in the same session.

```python
fig, ax = solution.plot_map(radius=1.5, component="br")
fig, ax = s.plot()
```

For an observation, replace the example with `mag = pfss.read("gong.fits.gz")`. The plotting examples assume the solar installation extra. The example uses a synthetic 90 × 180 grid with a 1 G polar dipole tilted 30° toward 45° longitude, leading edge 0°. Its radial field is the dot product of the unit dipole axis with the radial unit vector, in G. It requires no network, credentials or observational data.

**Four main objects**

| Object | Responsibility | Key decision |
|---|---|---|
| Magnetogram | Field, grid, provenance and adjustments | Preserve the loaded field and expose balancing |
| Model | Numerical settings, direct observables, sensitivities and fits | Reuse one tensor solver |
| Solution | Field products for a single model evaluation | Compute the source map first and larger products on demand |
| Sensitivity | One scalar and its requested derivatives | Include units and reference state with every result |

**Install targets for the first release**

```text
python -m pip install pfss-torch             # core
python -m pip install "pfss-torch[solar]"    # maps, plots and tracing
```

**Naming.** Install distribution `pfss-torch`, import `pfss_torch`, conventional alias `pfss`. The science interface uses lower-case component names. Existing tensor-level names and component capitalization remain valid. No new numerical method or version bump is part of this design.

## 02 · Input and model

**Target signatures.** The signature blocks are reference notation. Bracketed names below denote types or shapes. All arguments after a star are keyword-only. The science interface handles one map and one source radius. Numeric field and diagnostic outputs are PyTorch tensors unless explicitly marked as summaries, fits, metadata or plotting results. Use the tensor interface for ensembles.

```text
pfss.data.example() -> Magnetogram
pfss.read(path, *, hdu=None) -> Magnetogram
pfss.Magnetogram.from_sunpy(smap) -> Magnetogram
pfss.Magnetogram.from_array(br, *, unit, lon0, frame="carrington",
                            obstime=None) -> Magnetogram

pfss.Model(magnetogram, *, rss=2.5, nr=100, device="cpu",
           dtype=torch.float64, chunk_size=16) -> Model
model.solve() -> Solution
model.open_flux() -> Tensor
```

- Accept a Magnetogram or supported SunPy map in Model. Require explicit construction for bare arrays. For v1.0, support GONG radial synoptic CEA FITS, including gzip, and validated full-Sun Carrington radial CEA SunPy maps. Select an unambiguous image HDU or require an index. Preserve original headers, instrument, time, unit, grid transform and processing history. Record an unknown time as missing.
- Require finite real arrays of shape (J, I), with J ≥ 2 and even I ≥ 4. Accept NumPy arrays and floating PyTorch tensors. Normalize byte order, convert supported field units G and T to G, and canonicalize documented full-axis reversals. Preserve gradient connections for tensor input. No silent filling, reprojection, deprojection or cropping. Array users assert the prescribed CEA geometry and radial interpretation.
- Unsupported projection, incomplete globe, line-of-sight data, unknown unit, ambiguous WCS or duplicated longitude endpoint must produce an actionable error when detectable. Raw arrays alone cannot establish sky coordinates or detect all duplicate seams. Require the caller to supply the leading edge in degrees. Never guess the longitude offset from solar rotation number.
- Expose mag.br in G, mag.shape, mag.latitude, mag.longitude, mag.lon0, mag.frame, mag.obstime, mag.meta, mag.history, mag.mean_field and mag.balanced_br. mag.br retains the input after canonicalization. mag.balanced_br subtracts its global mean. Summaries report the removed mean. Keep metadata read-only and treat tensors as immutable by convention.
- Model takes a differentiable copy of the input state. Preserve gradient connections for a scalar tensor rss and tensor-valued field adjustments. An adjustment returns a new Magnetogram. Build a new Model for changed inputs. A Solution belongs to one evaluation. Do not reuse a consumed gradient graph across optimizer steps. Cache only grid-dependent constants between evaluations. Plotting and export detach a display copy.
- Require finite rss > 1, integer nr ≥ 2 and positive integer chunk_size. Explicit CPU float64 is the reference. Permit float32, including on supported MPS devices. Reject unsupported dtype/device combinations with a remedy. No silent precision downgrade. Do not promise CUDA speedups before testing.

## 03 · Field products

```text
solution.source_surface_br -> Tensor[J, I]
solution.shell(radius) -> Shell
solution.sample(*, radius, latitude, longitude) -> Samples
solution.grid() -> Volume
solution.plot_map(*, radius, component="br", ax=None) -> (Figure, Axes)
solution.plot_maps(*, radii, component="br") -> (Figure, axes)
solution.plot() -> (Figure, axes)
solution.write_source_surface(path, *, overwrite=False) -> None
```

**One physical location** uses radius in solar radii and Carrington latitude and longitude in degrees. Scalar inputs return scalar components. Broadcastable arrays keep their broadcast shape. Components are available as .br, .btheta, .bphi and .bmag. Vectors use a trailing component axis. No array is converted to NumPy as part of evaluation.

```python
point = solution.sample(radius=1.5, latitude=20, longitude=140)
shell = solution.shell(1.5)
directions, valid = shell.unit_vector(threshold=1e-6)
volume = solution.grid()                   # explicit full allocation
```

| Product | One-map shape | Interpretation |
|---|---|---|
| mag.balanced_br | J × I | Inner radial face centers |
| solution.source_surface_br | J × I | Direct outer radial face centers |
| shell.vectors | (J+1) × (I+1) × 3 | One interior radius, angular nodes |
| volume.vectors | (N+1) × (J+1) × (I+1) × 3 | Collocated grid, including the periodic seam |
| samples.vectors | broadcast shape × 3 | Local spherical components |
| Core radial faces | (N+1) × J × I | Native staggered values |
| Core colatitude faces | N × (J+1) × I | Native staggered values |
| Core longitude faces | N × J × (I+1) | Native staggered values |

- Shell and Samples use strictly interior radii, 1 < r < rss. This keeps the meaning of a fixed-height derivative unambiguous. Interpolate in log radius. For points, interpolate Cartesian vectors in log radius, sine latitude and relative longitude, then rotate into the local basis. At a pole the supplied longitude selects the tangent basis.
- Shell and Volume expose .radius, .latitude, .longitude, .vectors, the four components above and .unit_vector(threshold=1e-6). Radius is scalar for a shell and a vector of length N+1 for a volume. The node grids include the seam. Exclude its repeated column from statistics and both poles from manuscript-style angular medians.
- At radius 1 and rss, plot_map displays the corresponding balanced or direct radial map for br. Only br is accepted at those boundaries in the science plotting API. Interior components are br, btheta, bphi or bmag. The default overview pairs the balanced input with the source map and its zero contour. Label units, latitude and longitude, preserve sine-latitude spacing and return editable Matplotlib objects. Never call show() automatically.
- Use direct source_surface_br for flux and exact radial boundary diagnostics. Physical transverse components vanish there. The legacy collocated outer layer retains a small averaging residual. Keep it for reproducibility, without overwriting it with zeros. Use native faces for conservation diagnostics.
- FITS export writes the source map with CEA WCS, units, provenance, source radius and processing history. Fail if required metadata are unavailable. Preserve existing files by default.

## 04 · Scientific conventions

**Coordinates.** Let I = nlon, J = nlat and N = nr. The v1.0 science interface fixes the photosphere at 1 R☉. A radius of 1.5 means 0.5 R☉ above it. The model is spherical, potential and current-free. The magnetic field is radial on the source surface.

| Quantity | Convention |
|---|---|
| Latitude | South to north, uniform in s = sin(latitude). Center j has s = −1 + 2(j+½)/J |
| Longitude | Increasing Carrington longitude. Center i is lon0 + 360(i+½)/I degrees. lon0 denotes an edge |
| Radial index k | rₖ = rss^(k/N), k = 0, …, N |
| Components | Positive br outward, btheta toward increasing colatitude (south), bphi toward increasing longitude |
| Array axes | Radius, sine latitude, longitude, component. Optional leading batch axis in the tensor API |
| Longitude wrap | Reduce differences modulo 360°. Preserve the continuous coordinate for display across the seam |
| Conversion to core | (r, sin(latitude × π/180), ((longitude − lon0) mod 360) × π/180) |

**Flux balancing.** Use M − mean(M) on the equal-area grid. A derivative with respect to one pixel includes the uniform compensation on all pixels. A constant offset changes neither the extrapolated field nor open flux. Retain the original input and record any removed mean.

**Full unsigned open flux.** For a direct source map in gauss, use

```text
Φ [Mx] = 4π × (rss × 6.957 × 10¹⁰ cm)² × mean(|Br_source [G]|)
```

Count both polarities without dividing by two. The science interface always uses Mx for fluxes and Mx per solar radius for radius derivatives of flux. The core keeps its original field unit times R☉². For gauss input multiply the core result by (6.957 × 10¹⁰)² exactly once. Keep this multiplication in the differentiable calculation. Include the changing area when differentiating with respect to rss.

**Direction.** Normalize vectors only where magnitude exceeds the threshold in G. Return a validity mask and zeros at masked nodes, including zero local derivatives. A request for a normalized scalar at an invalid point raises an error. Between two valid vectors use atan2 of cross-product magnitude and dot product, in degrees. Never interpret the azimuthal fraction as a projected white-light orientation.

**Two distinct radius derivatives.** An interior shell holds its physical radius fixed as rss varies. A radial index moves with the outer surface. The direct source map follows the boundary. Keep N fixed in all three cases. Interpolation is piecewise smooth. For |Br| use the zero subgradient at an exact zero.

**Reference check.** For the saved GONG CR 2301 map at 180 × 360, N = 100 and rss = 2.5, the existing CPU float64 calculation gives 9.40099045 G R☉² and a derivative of −4.48533327 G R☉² per solar radius. The science interface must report 4.55006518 × 10²² Mx and −2.17089453 × 10²² Mx per solar radius. The offline tilted dipole has different values.

## 05 · Magnetogram controls

```text
mag.scale(factor) -> Magnetogram
mag.adjust_poles(*, north=1.0, south=1.0, start=55, full=70) -> Magnetogram
mag.add_harmonic(l, m, *, amplitude, phase="cos") -> Magnetogram
mag.adjust_dipole(*, factor=1.0, tilt_change=0.0,
                  longitude_change=0.0) -> Magnetogram
mag.add_bipole(*, flux_mx, latitude, longitude, separation=12,
               tilt=0, width=4) -> Magnetogram
```

- Each operation acts on the current .br and returns a new map with a history entry. Keep the pre-balance field until evaluation. Applying two operations in sequence composes their transformations in order. Core simultaneous controls remain additive on a shared baseline.
- Public factors are multipliers. A north factor of 1.20 means a 20% increase and corresponds to a core fractional gain of 0.20. Require nonnegative factors. Cap weights rise from zero at start to one at full absolute latitude with a raised cosine. Require 0 ≤ start < full ≤ 90. Apply gains before balancing.
- Real spherical harmonics use degree l ≥ 1, order 0 ≤ m ≤ l, cosine or sine longitude phase and no Condon–Shortley factor. For m = 0 accept only cosine. Subtract the sampled mean and normalize to unit RMS on this CEA grid. A signed amplitude in G multiplies that pattern. Preserve the untruncated background. Enforce l < min(J, I/2). Order by degree, order, then cosine before sine. Use C1_0, C1_1, S1_1, … as result keys. lmax = 3 gives 15 patterns.
- A fitted dipole has Cartesian components from an equal-area least-squares fit. Its strength is the continuous polar peak in G, distinct from the unit-RMS coefficient. Tilt is measured from north. Preserve the residual field. Reject an undefined rotation axis for angular changes and recommend Cartesian modes. For comparisons like Figure 11, use the sign of the imposed coefficient times the original axial coefficient. Zero has no relative polarity.
- Bipole flux is the signed flux of one lobe before overlap in Mx. Positive puts the positive pole along the heading. Tilt runs from increasing longitude toward north. Separation and Gaussian-equivalent width are angles in degrees. Convert flux to the core unit before calling the existing control. The two lobes have equal and opposite signed flux.

## 06 · Sensitivity and fitting

```text
model.sensitivity(observable, *, wrt=("magnetogram", "rss"),
                  radius=None, latitude=None, longitude=None,
                  lmax=3, threshold=1e-6) -> Sensitivity
model.fit_radius(*, target_open_flux, bounds=(1.6, 4.0),
                 rtol=1e-8, max_iter=30) -> RadiusFit
model.constrained_perturbation(observable, *, constraint="open_flux",
                 radius, latitude, longitude, amplitude,
                 basis="harmonics", lmax=3, threshold=1e-6) -> Perturbation
```

**Observables.** Start with open_flux and point measurements br, btheta, bphi, bmag and bphi_normalized. The latter is signed Bφ/|B|. Require all three coordinates for a point and reject coordinates for global flux. Accept a user function of Solution returning one finite real scalar tensor connected to the model. Custom outputs carry user-defined units. Reject arrays, detached results and unsupported combinations explicitly.

```python
s = model.sensitivity("bphi_normalized", radius=1.5,
                      latitude=20, longitude=140, wrt="magnetogram")
h = model.sensitivity("open_flux", wrt="harmonics", lmax=3)
print(h.harmonics["C1_0"])

def polar_field(sol):
    return sol.sample(radius=1.4, latitude=75, longitude=20).br

local = model.sensitivity(polar_field, wrt="rss")
```

**Return contract.** wrt accepts one string or a tuple of unique names. One scalar differentiation supplies the requested map and radius derivatives. Project the map gradient onto the sampled basis for harmonic derivatives using a sum over pixels. No explicit dense Jacobian is needed.

| Sensitivity attribute | Type and meaning |
|---|---|
| .value | Scalar tensor for the reference observable |
| .magnetogram | J × I derivative per G change in one input pixel |
| .rss | Scalar derivative per R☉ at fixed N |
| .harmonics | Ordered mapping from mode name to scalar derivative per G of signed RMS coefficient |
| .units, .reference | Units by result key and immutable grid, radius, observable and point description |
| .summary() | Human-readable string with units and requested derivative summaries |
| .plot(kind=None, ax=None) | Figure and axes for map or harmonic results. Default to map when available. Scalar-only results use summary() |

Unrequested derivatives are None. Sensitivity is a detached first-order diagnostic. Ordinary solve, sample and open_flux preserve tensor graphs. Differentiating a modified map reports gradients at the current pre-balance map in G. Use the tensor layer for derivatives through the original adjustment parameters, higher derivatives, differentiable fitting loops and explicit Jacobian products.

**Radius fitting.** Hold the magnetogram fixed and fit its radius to a positive finite target in Mx. Use safeguarded derivative steps within the bounds and a bracketed fallback. Check endpoints, finite values and the existence of a bracket. Stop when the absolute fractional residual is within rtol. Return .rss, .initial_flux, .flux, .residual, .iterations, .converged, .status, .history and .plot_history(). Residual is signed (flux − target)/target. Report an unreachable target or exhausted iterations as nonconvergence. Never label a clipped endpoint a successful fit. This fit recovers a model flux and need not identify a unique physical radius.

```python
changed = mag.add_harmonic(1, 0, amplitude=0.1)
trial = pfss.Model(changed, rss=2.5, nr=100)
fit = trial.fit_radius(target_open_flux=model.open_flux())
if fit.converged:
    matched = pfss.Model(changed, rss=fit.rss, nr=100).solve()
```

**Constrained adjustment.** For v1.0 maximize a signed point observable at fixed rss under a first-order open-flux constraint. Project both gradients into the selected space (pixels or harmonics), remove the flux-gradient component, and normalize the resulting map to the requested RMS in G. Use the physical map norm even for a nonorthogonal sampled basis. Return .delta_br, .magnetogram, .predicted_change, .actual_change, .flux_change, .status. Evaluate the actual signed change and flux difference in Mx with a fresh solve. Report degenerate gradients explicitly. Neither this diagnostic nor the radius fitter promises gradients through the optimization algorithm.

## 07 · Tracing and topology

```text
solution.trace(*, seeds="uniform", n_seeds=1000) -> FieldLines
solution.coronal_holes() -> CoronalHoles
solution.neutral_line() -> tuple[Contour, ...]
```

- Uniform seeds are deterministic, equal-area and just inside the photosphere. Explicit seeds are rows of (radius, latitude, longitude) in the public units. n_seeds applies only to generated seeds. The tracer accepts boundary seeds and starts in the physically inward direction at the source surface. Resolve both directions as required.
- FieldLines exposes .paths, .footpoints, .is_open, .valid, .polarity, .expansion_factor, .status and .plot_3d(). Paths contain ordered physical coordinates. Record photospheric endpoints with a validity mask. An open line reaches the photosphere and source surface. A closed line has two photospheric ends. Store weak-field, integration-limit and invalid-endpoint outcomes separately. Never count a failed trace as closed.
- Polarity is the sign of the radial field at the open photospheric footpoint. Expansion on a valid open line is |Br(1)| / (rss² |Br(rss)|), using interpolated radial boundary maps. Mark undefined factors as NaN with a reason. Closed lines have no single open polarity.
- CoronalHoles contains open, valid and polarity arrays on the input centers. Its .plot(background="magnetogram") overlays resolved boundaries. Neutral-line contours follow zero Br on the direct source map with seam handling. These are forward diagnostics. Tracing, connectivity, contour extraction and threshold classifications carry no gradient guarantee.
- Validate a generalized tracer against analytic fields and the manuscript seeds before stabilizing the interface. Document integration method, step policy, tolerances and termination diagnostics with the numerical implementation. Keep interactive 3D rendering optional.

## 08 · Existing tensor interface

**Available today from the current checkout.** This example needs only NumPy and PyTorch. It uses the same synthetic tilted dipole as the future offline quickstart.

```python
import torch
from pfss_torch import PFSS, MagnetogramControls

solver = PFSS(nlon=180, nlat=90, nr=100)
controls = MagnetogramControls(nlon=180, nlat=90)
m = controls.dipole(1.0, tilt_deg=30, longitude_deg=45).requires_grad_()
r = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
flux = solver.unsigned_open_flux(m, r)
dm, dr = torch.autograd.grad(flux, (m, r))
print(flux.item(), dr.item(), dm.shape)
```

Preserve PFSS, Field, MagnetogramControls, Responses and balance at the package root, as well as pfss_torch.solver and pfss_torch.controls import paths. Preserve the original positional order, tensor units, Field.Br, Field.Btheta, Field.Bphi, .vectors, .radii and .unit_vector(). Keep the original forward, faces, shells, sample, source_surface, unsigned_open_flux and block_value_and_grad methods.

| Task | Tensor interface | Science interface |
|---|---|---|
| Input | Single or batched map in consistent units | One validated, labeled map in G |
| Location | Radius, sine latitude, edge-relative radians | Radius, latitude and Carrington longitude in degrees |
| Flux | Input field unit × R☉² | Mx |
| Field | solver(m, r) computes the grid | solution.grid() requests the same grid |
| Source map | solver.source_surface(m, r) | solution.source_surface_br |
| Derivatives | PyTorch autograd and torch.func | Named scalar sensitivities |

Batched maps accept one shared radius or one per map for supported core operations. Fixed-height core shells need a shared radius. Core point sampling takes one map. Preserve the existing optional rin on supported methods. Block gradients cover additive objectives and first derivatives in map and radius only. Response snapshots are fixed in geometry and background. Only their mixture weights remain differentiable.

## 09 · Package architecture

**Proposed layout in a separate clean repository.** This tree describes responsibilities. It does not move the current workspace.

```text
pfss-torch/
  src/pfss_torch/
    __init__.py       public exports and lazy optional imports
    model.py          configuration and dispatch
    magnetogram.py    validated inputs, metadata, history
    solution.py       source, shell, point and grid views
    solver.py         compatibility import for existing code
    core/             solver, Field, grid geometry, tensor operations
    controls/         current control API, modes, dipoles and bipoles
    io/               FITS, SunPy and WCS validation
    data/             deterministic offline example
    analysis/         observables and Sensitivity
    optimize/         radius fits and constrained perturbations
    tracing/          paths, topology and contours
    visualization/    maps, field lines and sensitivities
    experimental/     explicitly unstable research extensions
  docs/   examples/   tests/   benchmarks/
  pyproject.toml   README.md   CITATION.cff   CHANGELOG.md   LICENSE
```

**Dependency rules.** The core knows only NumPy and PyTorch. Controls may use core types. Magnetogram owns user metadata. Model connects input to the solver. Solution exposes products. Analysis and optimization call the same numerical operations. Plotting, tracing and file adapters are loaded on demand. Keep imports acyclic by passing numerical objects into adapters. No solver imports from scripts, manuscript, results or local data paths.

| Installation target | Scope |
|---|---|
| pfss-torch | NumPy and PyTorch, synthetic example, tensor and science interfaces, controls, sensitivity and fits |
| [io] | Astropy and SunPy map support |
| [plot] | Matplotlib scientific plots, including static 3D |
| [trace] | Numerical tracing and contour dependencies |
| [solar] | io + plot + trace, recommended for a first plotting session |
| [all] | All stable runtime extras |
| [validation] | Reference solvers and verification tools, isolated from runtime |

Keep Python ≥3.10, NumPy ≥1.24 and PyTorch ≥2.2 as candidate floors pending clean-install tests. Keep the existing corona extra during transition. No automatic downloads. Missing optional packages should name the extra and installation command.

**Migration map**

| Existing source | Target home | Guardrail |
|---|---|---|
| pfss_torch/solver.py | core/ with solver.py re-exports | Preserve field order, shapes, signs and existing numerical behavior |
| pfss_torch/controls.py | controls/ with package-level re-exports | Keep fractional gains and core flux units |
| scripts/common.py | io/ adapters plus separate reference tools | No local GONG archive assumption |
| scripts/comparison/trace.py | tracing/ | Derive coordinates from the grid, remove fixed resolution assumptions |
| manuscript/analysis/joint and spatial | optimize/ and external reproduction notebooks | Separate reusable routines from study-specific loops and files |
| Existing plotting scripts | visualization/ plus external figure recipes | Keep figure-specific data and annotations outside the wheel |

**Compatibility.** Retain existing root imports during migration, including ShapedPFSS, ShapedTopology, ShapedSightlines and Ellipsoid. Route the latter four to experimental implementations through compatibility exports and document their status. Preserve currently used module paths in the research checkout. Before retiring any supported import, ship a warning and migration example for at least one minor release and defer stable removals to a major release. Keep observation-specific white-light, streamer, transport and inverse-fitting studies in the research workspace. Release only dependencies needed by the retained exports. Do not distribute raw data, figures, manuscripts, caches or the local 0.2.0 wheel in the new package.

## 10 · Acceptance and handoff

**Phase I deliverables** are this interface contract and the offline preview. These checks are requirements for later phases. They are not claims that the new API already runs.

| Phase | Completion test |
|---|---|
| II · Core | Build an isolated wheel and source distribution, install outside the repository, run the current analytic, frozen-reference, gradient, batching and compatibility tests. Confirm no research path is imported |
| III · Input | Round-trip an offset CEA map including a longitude wrap, reversed axes and T-to-G conversion. Reject bad WCS, NaNs and nonradial data. Confirm tensor graphs survive construction |
| IV · Products | Match source maps, interior shells and physical point samples to the core. Test both sides of the seam. Verify source-only paths never allocate a full volume. Plot with a noninteractive backend |
| V · Tracing | Match analytic connectivity and the saved CR 2301 comparison seeds. Track unresolved traces. Validate expansion factors independently |
| VI · Gradients | Match CR 2301 flux and radius derivative in both unit systems. Check harmonic projections against finite differences and test fixed-height versus moving-boundary derivatives. Reproduce the Figure 9 constraint and Figure 11 fits |
| VII · Validation | Run all documentation examples in minimal and solar environments. Reproduce the 60-map manuscript results from the separate archive. Report tested hardware and tolerances |
| VIII · Release | Verify distribution names and provenance, review licensing and data permissions, publish versioned documents and archived software after authorization |

**Scope boundary.** Phase I leaves the current numerical kernel, manuscript, Overleaf project, package version, existing wheel and repository layout unchanged. Full observational inversion, differentiable tracing, remote archive search and downstream solar wind coupling remain separate projects.
