"""Install the GitHub source with the [io] extra. See docs/adapt.md."""

import argparse
import pfss_torch as pt


def main():
    parser = argparse.ArgumentParser(description="Native Carrington ADAPT extrapolation")
    parser.add_argument("fits")
    parser.add_argument("--realization", type=int, required=True, help="zero-based member index")
    args = parser.parse_args()
    mag = pt.read(args.fits, realization=args.realization)
    print(mag.summary())
    model = pt.Model(mag, nr=100, rss=2.5)
    solution = model.solve()
    print("Unsigned open flux (Mx)", model.open_flux().item())
    print("Native source map shape", tuple(solution.source_surface_br.shape))
    print(model.sensitivity("open_flux", wrt=("rss", "harmonics"), lmax=6).summary())


if __name__ == "__main__":
    main()
