"""Recover a known dipole offset and source radius from synthetic targets.

Run without arguments for the built-in dipole, or pass a local GONG FITS path.
No observed field directions or measured open flux are used.
"""
import sys
import torch
import pfss_torch as pf


def observables(model):
    # One limb of an equatorial view. The radial and southward axes lie
    # in the sky plane here. B_phi points along the line of sight.
    lat = list(range(-65, 66, 10))
    point = model.solve().sample(radius=1.5, latitude=lat, longitude=90.)
    sky = torch.stack((point.br, point.btheta), dim=-1)
    norm = torch.linalg.vector_norm(sky, dim=-1, keepdim=True)
    if (norm < 1e-6).any():
        raise ValueError("Choose sites with a resolved projected field (G).")
    return model.open_flux(), sky / norm


def fit(mag):
    # In this controlled test we know the target and deliberately bias the map.
    with torch.no_grad():
        target, axes = observables(pf.Model(mag, rss=2.5))
        biased = mag.add_harmonic(1, 0, amplitude=0.08)
        flux_only = pf.Model(biased).fit_radius(target_open_flux=target)
        if not flux_only.converged:
            raise ValueError("Target flux outside the fit interval or fit stalled.")

    def evaluate(delta, radius):
        trial = biased.add_harmonic(1, 0, amplitude=delta)
        flux, unit = observables(pf.Model(trial, rss=radius))
        # The sign of an axis is unknown. Squaring the 2D determinant
        # gives sin²(angle) and treats opposite directions identically.
        sine = unit[:, 0]*axes[:, 1] - unit[:, 1]*axes[:, 0]
        return flux / target - 1, sine

    # Optimize in dimensionless coordinates. The radius stays in (1.6, 4.0).
    x = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([x], max_iter=35, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-11, tolerance_change=1e-16)
    history = []

    def closure():
        optimizer.zero_grad()
        delta = 0.1*x[0]
        radius = 1.6 + 2.4*torch.sigmoid(x[1])
        residual, sine = evaluate(delta, radius)
        loss = residual.square() + sine.square().mean()
        loss.backward()
        history.append((delta.item(), radius.item(), loss.item()))
        return loss

    optimizer.step(closure)
    closure()  # Include the final accepted point after the line search.
    delta, radius, _ = history[-1]
    rows = []
    with torch.no_grad():
        for name, a, r in [("Initial", 0., 2.8), ("Flux only", 0., flux_only.rss),
                           ("Joint", delta, radius)]:
            residual, sine = evaluate(a, r)
            angles = torch.rad2deg(torch.asin(sine.abs().clamp(max=1)))
            rows.append((name, a, float(r), residual.item(), angles.tolist()))
            print(f"{name:10} {a:+.6f} G  R={float(r):.6f}  "
                  f"flux error={residual.item():+.3e}  "
                  f"RMS angle={angles.square().mean().sqrt().item():.5g} deg")
    return rows, history


if __name__ == "__main__":
    torch.set_num_threads(4)
    fit(pf.read(sys.argv[1]) if len(sys.argv) > 1 else pf.data.example())
