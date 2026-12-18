"""Check the public bounded optimizer against all archived Figure 11 fits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import pfss_torch as pf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gong", "manifest", "curves", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(pf.__version__, pf.__file__, flush=True)
    with args.curves.open() as f:
        archive = {(int(x['cr']), float(x['amplitude_G'])): x for x in csv.DictReader(f)}
    records = json.loads(args.manifest.read_text())
    if len(archive) != 1260 or len({r["cr"] for r in records}) != 60:
        raise ValueError("Expected 60 maps and 21 reference cases per map.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"radius.csv").open("w", newline="") as f:
        writer = None
        for row in records:
            path = args.gong / row['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError(f"Input mismatch for {path.name}")
            mag = pf.read(path)
            base = pf.Model(mag)
            target = base.open_flux()
            for j in range(-10, 11):
                amp = j / 100
                ref = archive[mag.rotation, amp]
                trial = pf.Model(mag.add_harmonic(1, 0, amplitude=amp))
                fit = trial.fit_radius(target_open_flux=target, rtol=1e-11)
                check = pf.Model(trial.magnetogram, rss=fit.rss).open_flux().item()
                residual = (check-target.item())/target.item()
                error = abs(fit.rss-float(ref['R_fit']))
                fixed = 100*(fit.initial_flux/target.item()-1)
                if (not fit.converged or not error < 2e-9 or abs(residual) > 1.01e-11
                        or abs(fixed-float(ref['fixed_pct'])) > 1e-9):
                    raise ValueError((mag.rotation, amp, fit.status, error, residual))
                data = dict(cr=mag.rotation, amplitude_G=amp, fixed_pct=fixed,
                            fitted_rss=fit.rss, reference_rss=ref["R_fit"],
                            abs_radius_error=error, iterations=fit.iterations,
                            bisections=sum(h.method == "bisection" for h in fit.history),
                            residual=residual, status=fit.status)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(data))
                    writer.writeheader()
                writer.writerow(data)
            f.flush()
            print(mag.rotation, "passed", flush=True)


if __name__ == "__main__":
    main()
