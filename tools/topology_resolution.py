"""Repeat the interior traces with half steps and inspect native endpoint effects."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch
import pfss_torch as pf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gong", "cache", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = []
    for fn in sorted(args.out.glob("[0-9][0-9][0-9][0-9].npz")):
        cr = fn.stem
        with np.load(fn) as original, np.load(args.cache/f"{cr}.npz") as ref:
            mag = pf.read(next(args.gong.glob(f"*c{cr}_000.fits.gz")))
            fine = pf.Model(mag).solve().trace(seeds=ref["points"], step_size=.0015)
            valid = original["valid"] & fine.valid
            change = valid & (original["opened"] != fine.is_open)
            native = ref["valid"] & fine.valid
            native_open = ref["polarity"] != 0
            both = ref["valid"] & original["opened"] & native_open
            disagree = ref["valid"] & original["valid"] & (native_open != original["opened"])
            # Vectorize pfsspy 1.2.0's |B| convention on its angular nodes.
            grid = np.load(args.cache/f"{cr}.npy", mmap_mode="r")
            ends = ref["ends"][both]
            radius = np.linalg.norm(ends, axis=-1)
            def strength(layer, index):
                x, y, z = ends[np.arange(len(ends)), index].T
                points = (z / np.sqrt(x*x+y*y+z*z), np.arctan2(y, x) % (2*np.pi))
                interp = RegularGridInterpolator(
                    (np.linspace(-1, 1, 181), np.linspace(0, 2*np.pi, 361)),
                    np.linalg.norm(grid[layer], axis=-1))
                return interp(points)
            native_factor = strength(0, radius.argmin(1))/(2.5**2*strength(-1, radius.argmax(1)))
            magnitude_error = np.abs(original["factors"][both]/native_factor-1)
            orientation = original["labels"][:, 1] - original["labels"][:, 0]
            original_pol = original["polarity"]
            stats = dict(cr=cr, fine_unresolved=sum(~fine.valid), fine_pairs=sum(valid),
                         fine_changes=sum(change), fine_native_pairs=sum(native),
                         fine_native_changes=sum(native & (native_open != fine.is_open)),
                         changed_to_native=sum(disagree & change),
                         native_orientation_changes=sum(both & (orientation != ref["polarity"])),
                         boundary_sign_changes=sum(both & (orientation != original_pol)),
                         magnitude_median_rel=np.median(magnitude_error))
            rows.append(stats)
            np.savez_compressed(args.out/f"fine_{cr}.npz", valid=fine.valid,
                                opened=fine.is_open, magnitude_error=magnitude_error)
            print(cr, stats['fine_changes'], flush=True)
    with (args.out/"resolution.csv").open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
