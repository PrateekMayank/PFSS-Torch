"""Compare installed-package I/O and PFSS outputs to the external Phase II archive."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import sunpy.map
import torch

import pfss_torch as pfss


def digest(x):
    return hashlib.sha256(x.detach().contiguous().numpy().view(np.uint8)).hexdigest()


def require(ok, cr, label):
    if not ok:
        raise ValueError(f"CR {cr} failed {label}")


def wcs_error(wcs, mag):
    # For the checked separable WCS each axis is independent of the other.
    ny, nx = mag.shape
    x, y = np.arange(nx), np.arange(ny)
    lon = wcs.wcs_pix2world(x, np.zeros_like(x), 0)[0]
    lat = wcs.wcs_pix2world(np.zeros_like(y), y, 0)[1]
    return (np.max(abs((lon - mag.longitude + 180) % 360 - 180)),
            np.max(abs(lat - mag.latitude)),
            np.max(abs(np.sin(np.radians(lat)) - np.sin(np.radians(mag.latitude)))))


def evaluate(solver, controls, mag):
    m = mag.br.detach().requires_grad_()
    r = m.new_tensor(2.5, requires_grad=True)
    f = solver.unsigned_open_flux(m, r)
    g, dr = torch.autograd.grad(f, (m, r))
    with torch.no_grad():
        return dict(cr=mag.rotation, grid=digest(solver(m).vectors),
                    source=digest(solver.source_surface(m)), flux=f.item(),
                    grad=digest(g), dR=dr.item(),
                    harmonics=digest((controls.basis * g).sum((-1, -2))),
                    shells=digest(solver.shells(m, [1.1, 1.5, 2.0]).vectors))


def check(path, ref, tmp):
    cr = ref["cr"]
    require(hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"], cr, "file SHA256")
    raw, h = fits.getdata(path, header=True)
    raw = np.array(raw, dtype=np.float64)
    mag = pfss.read(path)
    smap = sunpy.map.Map(str(path))
    require(mag.original_header.tostring() == h.tostring(), cr, "original FITS header")
    require(mag.obstime == h["DATE-OBS"] + "T" + h["TIME-OBS"] + ":00", cr, "time")
    require(mag.shape == (180, 360) and mag.lon0 == 0 and mag.rotation == cr
            and mag.instrument == "NSO-GONG" and mag.unit == "G", cr, "metadata")
    lon, lat, ds = wcs_error(smap.wcs, mag)
    require(lon < 1e-10 and ds < 2e-6, cr, "original WCS")
    out = tmp / path.name
    mag.write(out)
    with fits.open(out) as images:
        require(images[0].verify_checksum() == images[0].verify_datasum() == 1, cr, "checksum")
        x, y, _ = wcs_error(WCS(images[0].header, fix=False), mag)
        require(max(x, y) < 1e-10, cr, "export WCS")
    back = pfss.read(out)
    require(back.history == mag.history, cr, "processing history")
    for variant in (mag, pfss.Magnetogram.from_sunpy(smap), back,
                    pfss.Magnetogram.from_sunpy(mag.to_sunpy())):
        np.testing.assert_array_equal(raw, variant.br.numpy())
        require((variant.instrument, variant.rotation, variant.obstime, variant.lon0) ==
                (mag.instrument, cr, mag.obstime, 0), cr, "round-trip metadata")
    mean = mag.mean_field.item()
    residual = abs(mag.balanced_br.mean().item())
    require(abs(mean - ref["mean"]) < 1e-13 and residual < 1e-13, cr, "balance")
    return mag, dict(cr=cr, file=path.name, obstime=mag.obstime, mean_G=mean,
                     abs_balanced_mean_G=residual, raw_max_error_G=abs(raw - mag.br.numpy()).max(),
                     roundtrip_max_error_G=abs(back.br.numpy() - raw).max(),
                     native_max_lon_deg=lon, native_max_lat_deg=lat, native_max_sin_lat=ds,
                     export_max_deg=max(x, y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gong", "phase2", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    solver, controls = pfss.PFSS(), pfss.MagnetogramControls()
    manifest = json.loads((args.phase2 / "manifest.json").read_text())
    baseline = json.loads((args.phase2 / "baseline.json").read_text())
    if not (len(baseline) == len(manifest) == len({r["cr"] for r in manifest}) == 60):
        raise ValueError("Expected 60 unique reference maps.")
    args.out.mkdir(exist_ok=True, parents=True)
    print("Testing", pfss.__version__, pfss.__file__, flush=True)
    rows, records = [], []
    with TemporaryDirectory() as folder:
        for ref, target in zip(manifest, baseline):
            mag, row = check(args.gong / ref["file"], ref, Path(folder))
            record = evaluate(solver, controls, mag)
            for key, expected in target.items():
                require(record[key] == expected, mag.rotation, key)
            records.append(record)
            row.update(flux_G_Rsun2=record["flux"], flux_Mx=record["flux"] * 6.957e10**2,
                       dflux_drss=record["dR"], exact_phase2=True)
            rows.append(row)
            print(len(rows), mag.rotation, "passed", flush=True)
    (args.out / "installed.json").write_text(json.dumps(records, indent=2) + "\n")
    with (args.out / "rotations.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
