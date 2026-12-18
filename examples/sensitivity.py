"""Run with a GONG FITS path or leave it out for the bundled example."""
import argparse
from pathlib import Path

import pfss_torch as pf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, help="Save PNGs here with the plot extra")
    args = parser.parse_args()
    mag = pf.read(args.path) if args.path else pf.data.example()
    model = pf.Model(mag, rss=2.5)
    s = model.sensitivity("open_flux", wrt=("magnetogram", "rss", "harmonics"))
    print(s.summary())
    q = model.constrained_perturbation("bphi_normalized", radius=1.5,
                                       latitude=-15, longitude=150,
                                       amplitude=.1, basis="pixels")
    print(f"Projection {q.status}, predicted {q.predicted_change:+.6f}, "
          f"measured {q.actual_change:+.6f}, flux {100*q.flux_change/s.value:+.5f}%")
    changed = mag.add_harmonic(1, 0, amplitude=.1)
    fit = pf.Model(changed).fit_radius(target_open_flux=s.value, rtol=1e-11)
    print(f"Fit {fit.status}, radius {fit.rss:.7f}, fractional residual {fit.residual:+.3e}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for kind in ("magnetogram", "harmonics"):
            s.plot(kind)[0].savefig(args.out/f"{kind}.png", dpi=180)
        fit.plot_history()[0].savefig(args.out/"fit.png", dpi=180)


if __name__ == "__main__":
    main()
