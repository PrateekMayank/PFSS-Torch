"""Generate temporary pfsspy grids and independent native traces for validation."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import astropy.constants as const
import astropy.coordinates as coords
import astropy.units as u
import numpy as np
import pfsspy
from pfsspy.tracing import FortranTracer
import sunpy.map


def seeds():
    # The 768 equal-area interior seeds used in the archived CR 2301 comparison.
    i = np.arange(768)
    lon = np.rad2deg(i * np.pi * (3 - np.sqrt(5))) % 360
    lat = np.rad2deg(np.arcsin(1 - 2 * (i + .5) / len(i)))
    return np.column_stack([np.full(len(i), 1.3), lat, lon])


def compute(path, dest, cr):
    sm = sunpy.map.Map(str(path))
    sm.meta['bunit'] = 'G'
    sm.meta['cunit1'] = 'deg'  # GONG omits this longitude unit required by pfsspy.
    sm = sunpy.map.Map(np.asarray(sm.data, dtype=np.float64), sm.meta)
    out = pfsspy.pfss(pfsspy.Input(sm, 100, 2.5))
    points = seeds()
    sky = coords.SkyCoord(points[:, 2]*u.deg, points[:, 1]*u.deg,
                          points[:, 0]*const.R_sun, frame=out.coordinate_frame)
    tracer = FortranTracer(step_size=0.25, max_steps=6000)
    lines = tracer.trace(sky, out)
    ends = np.full((len(points), 2, 3), np.nan)
    for i, line in enumerate(lines):
        if len(line) > 1:
            ends[i] = np.array([line._x, line._y, line._z]).T[[0, -1]]
    radii = np.linalg.norm(ends, axis=-1)
    err = np.minimum(abs(radii - 1), abs(radii - 2.5))
    valid = (err < .01).all(axis=1) & ~(tracer.tracer.ROT == 1).reshape(len(lines), -1).any(1)
    # Avoid retaining the full grid via FieldLine's process-wide property cache.
    polarity = np.array([line.polarity for line in lines], int)
    br = out.bc[0].value
    faces = np.stack((br[:, :, 0].T, br[:, :, -1].T))
    grid = np.ascontiguousarray(out.bg.value.transpose(2, 1, 0, 3)[..., ::-1])
    np.save(dest / f"{cr}.npy", grid)
    temp = dest / f"{cr}.part.npz"
    np.savez(temp, points=points, ends=ends, valid=valid, polarity=polarity, faces=faces)
    temp.replace(dest / f"{cr}.npz")
    print(cr, valid.sum(), (valid & (polarity != 0)).sum(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gong", "manifest", "cache"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    print("pfsspy", pfsspy.__version__, flush=True)
    for row in json.loads(args.manifest.read_text()):
        path = args.gong / row['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Input checksum failed for {path}")
        compute(path, args.cache, row["cr"])
        gc.collect()
        print(f"{time.monotonic()-start:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
