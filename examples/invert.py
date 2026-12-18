"""Synthetic joint recovery from a full source map. No observational inversion."""

import torch
import pfss_torch as pf


def recover(mag):
    """Recover a known +0.08 G axial error and a starting radius of 2.75."""
    with torch.no_grad():
        target = pf.Model(mag, rss=2.5).solve().source_surface_br
        corrupted = mag.add_harmonic(1, 0, amplitude=.08)
    # Use dimensionless unknowns. The exponential keeps the radius above 1.
    x = target.new_zeros(2, requires_grad=True)
    optimizer = torch.optim.LBFGS([x], line_search_fn="strong_wolfe",
                                  max_iter=35, tolerance_grad=1e-11, tolerance_change=1e-16)
    history = []

    def closure():
        optimizer.zero_grad()
        correction = .1*x[0]
        radius = 1 + 1.75*torch.exp(.15*x[1])
        trial = corrupted.add_harmonic(1, 0, amplitude=correction)
        pred = pf.Model(trial, rss=radius).solve().source_surface_br
        loss = (pred-target).square().mean()/target.square().mean()
        loss.backward()
        history.append((correction.item(), radius.item(), loss.item()))
        return loss

    optimizer.step(closure)
    closure()  # Record the accepted final state, including an early stop.
    return history


if __name__ == "__main__":
    steps = recover(pf.data.example())
    a, r, loss = steps[-1]
    print(f"Recovered correction {a:+.6f} G, radius {r:.6f}, relative RMS {loss**.5:.2e}")
