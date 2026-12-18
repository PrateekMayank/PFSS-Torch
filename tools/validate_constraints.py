"""Fresh constrained extrapolations on a fixed subset of the Figure 10 archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import pfss_torch as pf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('gong', 'manifest', 'sample', 'out'):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    print(pf.__version__, pf.__file__, flush=True)
    with np.load(args.sample) as data:
        archive = dict(data)
    with (args.out/'constraints.csv').open('w', newline='') as f:
        writer = None
        for row in json.loads(args.manifest.read_text()):
            path = args.gong/row["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f"Input mismatch for {path}")
            mag = pf.read(path)
            model = pf.Model(mag)
            flux = model.sensitivity('open_flux')
            cr, = np.flatnonzero(archive['cr'] == mag.rotation)
            for i in (46, 320, 597):
                j, k = divmod(i, len(archive['lon']))
                point = dict(radius=1.5, latitude=archive['lat'][j], longitude=archive['lon'][k])
                for b, basis in enumerate(('pixels', 'harmonics')):
                    for a, step in enumerate(archive['steps'][:2]):
                        result = model.constrained_perturbation('bphi_normalized', **point,
                                                                amplitude=step, basis=basis)
                        if result.status != 'ok':
                            raise ValueError((mag.rotation, i, result.status))
                        predicted = step*archive['stats'][cr, b, i, 1]
                        actual, angle, percent = archive['finite'][cr, b, i, a, :3]
                        v0 = torch.as_tensor(archive['B'][cr, i])
                        v1 = pf.Model(result.magnetogram).solve().sample(**point).vectors
                        theta = torch.atan2(torch.linalg.cross(v0, v1).norm(), v0@v1).rad2deg().item()
                        measured = result.actual_change.item()
                        change = 100*result.flux_change.item()/flux.value.item()
                        d = result.delta_br
                        orth = abs((flux.magnetogram*d).sum()/flux.value).item()
                        err = abs(d.square().mean().sqrt().item()-step)
                        checks = [abs(result.predicted_change.item()-predicted), abs(measured-actual),
                                  abs(theta-angle), abs(change-percent), err, orth]
                        if not np.all(np.array(checks) < [1e-7, 1e-7, 1e-5, 1e-7, 1e-12, 1e-12]):
                            raise ValueError((mag.rotation, i, basis, step, checks))
                        data = dict(cr=mag.rotation, point=i, basis=basis, amplitude_G=step, **point,
                                    prediction=result.predicted_change.item(), actual=measured,
                                    rotation_deg=theta, flux_change_pct=change,
                                    prediction_err=checks[0], actual_err=checks[1], angle_err=checks[2],
                                    flux_err_pct=checks[3], rms_err_G=err, first_order_flux_fraction=orth)
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=data.keys())
                            writer.writeheader()
                        writer.writerow(data)
            f.flush()
            print(mag.rotation, "passed", flush=True)


if __name__ == "__main__":
    main()
