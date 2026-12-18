"""Cross-check the actual pfsspy expansion_factors API and retry its limited paths."""

import argparse
import csv
import gc
from pathlib import Path

import astropy.constants as const
import astropy.coordinates as coords
import astropy.units as u
import numpy as np
import pfsspy
from pfsspy.tracing import FortranTracer
import sunpy.map


def check(path, cr, cache, results):
    sm = sunpy.map.Map(str(path))
    sm.meta.update({"bunit": "G", "cunit1": "deg"})
    sm = sunpy.map.Map(np.asarray(sm.data, dtype=np.float64), sm.meta)
    out = pfsspy.pfss(pfsspy.Input(sm, 100, 2.5))
    with np.load(cache/f"{cr}.npz") as ref, np.load(results/f"{cr}.npz") as test:
        r, lat, lon = ref["points"].T
        sky = coords.SkyCoord(lon*u.deg, lat*u.deg, r*const.R_sun, frame=out.coordinate_frame)
        tracer = FortranTracer(step_size=.25, max_steps=6000)
        lines = tracer.trace(sky, out)
        both = test["opened"] & ref["valid"] & (ref["polarity"] != 0)
        factors = lines.expansion_factors[both]
        pfsspy.fieldline.FieldLine.expansion_factor.fget.cache_clear()
        errors = abs(test["factors"][both]/factors-1)
        with np.load(results/f"fine_{cr}.npz") as fine:
            np.testing.assert_allclose(errors, fine["magnitude_error"], rtol=1e-7, atol=1e-9)
        retry = ~ref["valid"]
        recovered = pairs = changes = 0
        if retry.any():
            slow = FortranTracer(step_size=.25, max_steps=24000)
            retraced = slow.trace(sky[retry], out)
            good = (slow.tracer.ROT == 2).all(1)
            for i, line in enumerate(retraced):
                if len(line) < 2 or np.any(np.minimum(abs(line._r[[0,-1]]-1),
                                                      abs(line._r[[0,-1]]-2.5)) >= .01):
                    good[i] = False
            recovered = good.sum()
            mask = good & test['valid'][retry]
            pairs = mask.sum()
            changes = sum(mask & (test["opened"][retry] != np.array([f.is_open for f in retraced])))
        return dict(cr=cr, pairs=len(errors), median_rel_error=np.median(errors),
                    retried=retry.sum(), recovered=recovered, retry_pairs=pairs, retry_changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gong", "cache", "results"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = []
    for f in sorted(args.cache.glob("*.npz")):
        cr = f.stem
        rows.append(check(next(args.gong.glob(f"*c{cr}_000.fits.gz")), cr, args.cache, args.results))
        print(rows[-1], flush=True)
        gc.collect()
    with (args.results/"native.csv").open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
