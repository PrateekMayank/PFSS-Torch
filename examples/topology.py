"""Trace a dipole or an observed radial CEA map. Save static and rotatable views."""

import argparse
from pathlib import Path

import numpy as np
import pfss_torch as pfss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="a GONG FITS file")
    parser.add_argument("--out", type=Path, default=Path("topology"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    mag = pfss.read(args.path) if args.path else pfss.data.example()
    sol = pfss.Model(mag).solve()

    # The interior sphere shows extended closed loops as well as open field.
    i = np.arange(384)
    seeds = np.column_stack([np.full(len(i), 1.3),
                             np.degrees(np.arcsin(1-2*(i+.5)/len(i))),
                             (i*180*(3-np.sqrt(5))) % 360])
    lines = sol.trace(seeds=seeds)
    print("Resolved, open, closed, unresolved", lines.valid.sum(), lines.is_open.sum(),
          (lines.valid & ~lines.is_open).sum(), (~lines.valid).sum())
    print("Median radial expansion", np.nanmedian(lines.expansion_factor))
    fig, ax = lines.plot_3d(longitude=135, latitude=16)
    fig.savefig(args.out/"paths.png", dpi=200)
    lines.write_html(args.out/"paths.html", longitude=135, latitude=16)
    holes = sol.coronal_holes()
    if holes.valid.any():
        print("Open fraction of valid photospheric area", holes.open[holes.valid].mean())
    fig, ax = holes.plot()
    fig.savefig(args.out/"holes.pdf", dpi=200)
    curves = sol.neutral_line()
    print("Source-surface neutral curves", len(curves))


if __name__ == "__main__":
    main()
