"""Check Phase IV outputs against the external Phase II reference archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from astropy.io import fits
import numpy as np
import torch

import pfss_torch as pfss


def digest(x):
    return hashlib.sha256(x.detach().contiguous().numpy().view(np.uint8)).hexdigest()


def check(path, target, core, folder):
    mag = pfss.read(path)
    cr = mag.rotation
    if cr != target["cr"]:
        raise ValueError(f"Unexpected CR {cr}")
    r = mag.br.new_tensor(2.5, requires_grad=True)
    model = pfss.Model(mag, rss=r)
    flux = model.open_flux()
    dr, = torch.autograd.grad(flux, r)
    flux_error = abs(flux.item() / (target["flux"] * 6.957e10**2) - 1)
    dr_error = abs(dr.item() / (target["dR"] * 6.957e10**2) - 1)
    if max(flux_error, dr_error) > 1e-12:
        raise ValueError(f"Flux or radius derivative mismatch for CR {cr}")
    with torch.no_grad():
        sol = model.solve()
        shells = torch.stack([sol.shell(h).vectors for h in (1.1, 1.5, 2.)])
        hashes = dict(source=digest(sol.source_surface_br), shells=digest(shells),
                      grid=digest(sol.grid().vectors))
        for key, value in hashes.items():
            if value != target[key]:
                raise ValueError(f"{key} hash mismatch for CR {cr}")
        lat = np.array([-90., -60., -30., 0., 20., 60., 90.])
        lon = np.array([-0.01, 0., 0.01, 140., 359.99, 360., 360.01])
        rad, lat, lon = np.meshgrid([1.1, 1.5, 2.], lat, lon, indexing="ij")
        samples = sol.sample(radius=rad, latitude=lat, longitude=lon)
        points = np.stack([rad, np.sin(np.deg2rad(lat)),
                           np.deg2rad((lon - mag.lon0) % 360)], -1)
        ref = core.sample(mag.br, points.reshape(-1, 3)).reshape_as(samples.vectors)
        torch.testing.assert_close(samples.vectors, ref, atol=1e-11, rtol=1e-11)
        err = (samples.vectors - ref).abs().max().item()
        export = folder / path.name
        sol.write_source_surface(export)
        data, header = fits.getdata(export, header=True)
        np.testing.assert_array_equal(data, sol.source_surface_br.numpy())
        if (header["CAR_ROT"], header["RSS"], header["BUNIT"]) != (cr, 2.5, "G"):
            raise ValueError(f"Invalid source metadata for CR {cr}")
    return dict(cr=cr, **hashes, flux_Mx=flux.item(), dflux_Mx_per_Rsun=dr.item(),
                flux_relative_error=flux_error, derivative_relative_error=dr_error,
                samples=rad.size, max_sample_error_G=err, exact_export=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gong", "phase2", "csv"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(pfss.__version__, pfss.__file__, flush=True)
    manifest = json.loads((args.phase2 / "manifest.json").read_text())
    baseline = json.loads((args.phase2 / "baseline.json").read_text())
    if not (len(manifest) == len(baseline) == len({r["cr"] for r in manifest}) == 60):
        raise ValueError("Expected 60 unique reference maps")
    core = pfss.PFSS()
    rows = []
    with TemporaryDirectory() as folder:
        for entry, target in zip(manifest, baseline):
            path = args.gong / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Input checksum mismatch for {path.name}")
            rows.append(check(path, target, core, Path(folder)))
            print(len(rows), entry["cr"], "passed", flush=True)
    with args.csv.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
