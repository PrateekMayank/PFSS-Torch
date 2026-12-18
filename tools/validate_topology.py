"""Compare fresh pfsspy fields and native traces with PFSS-Torch across the archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import map_coordinates
import torch
import pfss_torch as pf
from pfss_torch.tracing import _trace, _settings, _holes, _xyz, _periodic_contours
from pfss_torch.tracing._rk import cartesian


def angle(a, b):
    return np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), (a*b).sum(-1)))


def xyz(points):
    r, lat, lon = np.moveaxis(points, -1, 0)
    return _xyz(r, np.sin(np.deg2rad(lat)), np.deg2rad(lon))


def expansion(ends, faces):
    # Independent scipy interpolation on periodic, face-centered pfsspy maps.
    radii = np.linalg.norm(ends, axis=-1)
    def sample(a, field):
        s = a[:, 2] / np.linalg.norm(a, axis=1)
        x = (np.rad2deg(np.arctan2(a[:, 1], a[:, 0])) % 360) + .5
        y = (s+1)*90 - .5
        return map_coordinates(np.pad(field, ((0, 0), (1, 1)), mode='wrap'),
                               [y, x], order=1, mode='nearest')
    inner = sample(ends[np.arange(len(ends)), radii.argmin(1)], faces[0])
    outer = sample(ends[np.arange(len(ends)), radii.argmax(1)], faces[1])
    return abs(inner / (2.5**2*outer))


def compare(solution, ref, field, out, cr):
    settings = _settings(100, 2.5, None, None)
    faces = ref['faces']
    points = ref['points']
    a = _trace(field, points, *faces, 0., settings)
    b = solution.trace(seeds=points)
    common = a.valid & b.valid
    same = common & (a.is_open == b.is_open)
    pair = same & b.is_open
    ends = xyz(b.endpoints)
    delta = angle(xyz(a.endpoints[same]), ends[same])
    independent = expansion(ends[pair], faces)
    exp_error = abs(b.expansion_factor[pair]/independent-1)
    ref_exp = abs(b.expansion_factor[pair]/a.expansion_factor[pair]-1)
    native = ref['valid'] & b.valid
    native_open = ref['polarity'] != 0
    both = native & native_open & b.is_open
    native_angle = angle(ends[both], ref['ends'][both])
    inner = np.linalg.norm(ends[both], axis=-1).argmin(1)
    inner_deg = native_angle[np.arange(len(inner)), inner]
    outer_deg = native_angle[np.arange(len(inner)), 1-inner]
    native_exp = abs(b.expansion_factor[both]/expansion(ref['ends'][both], faces)-1)
    holes_a = _holes(field, faces[0], 0., settings)
    holes_b = solution.coronal_holes()
    mask = holes_a.valid & holes_b.valid
    union = mask & (holes_a.open | holes_b.open)
    matched = mask & holes_a.open & holes_b.open
    contours_a = list(_periodic_contours(faces[1], 0., 0.))
    contours_b = solution.neutral_line()
    row = dict(cr=cr, seeds=len(points), torch_unresolved=sum(~b.valid),
               common_unresolved=sum(~a.valid), valid_pairs=sum(common), open=sum(b.is_open),
               classification_changes=sum(common & ~same),
               polarity_changes=sum(pair & (a.polarity != b.polarity)),
               endpoint_max_deg=delta.max(), expansion_pairs=len(independent),
               expansion_max_rel=np.nanmax(ref_exp), scipy_max_rel=np.nanmax(exp_error),
               native_unresolved=sum(~ref['valid']), native_pairs=sum(native),
               native_changes=sum(native & (native_open != b.is_open)),
               native_both_open=sum(both),
               native_polarity_changes=sum(both & (ref['polarity'] != b.polarity)),
               native_inner_median_deg=np.median(inner_deg),
               native_outer_median_deg=np.median(outer_deg),
               native_exp_median_rel=np.nanmedian(native_exp),
               hole_valid=mask.sum(), hole_open=(mask & holes_b.open).sum(),
               hole_torch_unresolved=(~holes_b.valid).sum(),
               hole_reference_unresolved=(~holes_a.valid).sum(),
               hole_changes=(mask & (holes_a.open != holes_b.open)).sum(),
               hole_polarity_changes=(matched & (holes_a.polarity != holes_b.polarity)).sum(),
               hole_iou=matched.sum()/union.sum(), neutral_ref=len(contours_a),
               neutral_torch=len(contours_b))
    np.savez_compressed(out/f"{cr}.npz", common_deg=delta, inner_deg=inner_deg, outer_deg=outer_deg,
                        independent=exp_error, native_exp=native_exp, exp_error=ref_exp,
                        valid=b.valid, opened=b.is_open, polarity=b.polarity, status=b.status,
                        labels=np.where(b.endpoints[..., 0] == 1, 1, 2),
                        endpoints=ends, native_open=native_open, native_valid=ref['valid'],
                        holes=holes_b.open, hole_valid=holes_b.valid, hole_status=holes_b.status,
                        hole_polarity=holes_b.polarity, factors=b.expansion_factor)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('gong', 'manifest', 'cache', 'out'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    print(pf.__version__, pf.__file__, flush=True)
    start = time.monotonic()
    rows = []
    for item in json.loads(args.manifest.read_text()):
        cr = item['cr']
        path = args.gong / item['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError(f"Wrong GONG file for CR {cr}")
        with np.load(args.cache/f"{cr}.npz") as ref:
            field = cartesian(np.load(args.cache/f"{cr}.npy", mmap_mode='r'))
            sol = pf.Model(pf.read(path)).solve()
            row = compare(sol, ref, field, args.out, cr)
            del field
        rows.append(row)
        print(len(rows), cr, row['classification_changes'], row['native_changes'],
              row['hole_changes'], f"{time.monotonic()-start:.1f}s", flush=True)
        with (args.out/'rotations.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
