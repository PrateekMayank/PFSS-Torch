"""Solve an offline dipole or a GONG observation and optionally save field products."""

import argparse
from pathlib import Path

import pfss_torch as pfss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="a radial CEA FITS image")
    parser.add_argument("--plots", type=Path, help="directory for PDF maps (requires plot)")
    parser.add_argument("--fits", type=Path, help="new FITS file for the source map (requires io)")
    args = parser.parse_args()

    mag = pfss.read(args.path) if args.path else pfss.data.example()
    model = pfss.Model(mag, rss=2.5, nr=100)
    sol = model.solve()
    print(mag.summary())
    print(f"Unsigned open flux {model.open_flux().item():.7e} Mx")
    print("Direct source map", tuple(sol.source_surface_br.shape))
    shell = sol.shell(1.5)
    print("Interior vectors", tuple(shell.vectors.shape))
    point = sol.sample(radius=1.5, latitude=20, longitude=140)
    print("Br, Btheta, Bphi in G", point.vectors.tolist())

    if args.plots:
        args.plots.mkdir(parents=True, exist_ok=True)
        overview, _ = sol.plot()
        overview.savefig(args.plots / "overview.pdf", dpi=200)
        heights, _ = sol.plot_maps(radii=[1.1, 1.5, 2.0])
        heights.savefig(args.plots / "heights.pdf", dpi=200)
    if args.fits:
        sol.write_source_surface(args.fits)


if __name__ == "__main__":
    main()
