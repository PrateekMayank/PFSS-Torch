"""Exercise the documented Python sessions and example programs offline."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import torch
import pfss_torch as pf

ROOT = Path(__file__).resolve().parents[1]
ADAPT = "adapt40311_044012_202607310200_i00005600n1.fts.gz"
OBS = "mrnqs250826t1321c2301_000.fits.gz"
# An optional block must either run with solar or fail at the intended import
# in a minimal install. Never discard arbitrary exceptions from an example.
OPTIONAL = {
    ("PYPI.md", 2): "plot",
    ("README.md", 2): "trace", ("README.md", 4): "io",
    ("magnetograms.md", 2): "io", ("magnetograms.md", 3): "sunpy",
    ("products.md", 3): "plot", ("design.md", 2): "plot",
    ("sensitivity.md", 2): "plot", ("sensitivity.md", 5): "plot",
    **{("topology.md", i): "trace" for i in (1, 2, 3)},
    ("topology.py", 1): "trace",
    ("shape_tracing.py", 1): "trace",
    ("adapt.md", 1): "io", ("adapt.md", 2): "io", ("adapt.py", 1): "io",
}


def check(label, index, action, profile, records):
    extra = OPTIONAL.get((label, index))
    expected = extra if profile == "minimal" else None
    try:
        action()
    except ImportError as exc:
        if expected == "sunpy":
            if exc.name != "sunpy":
                raise
        elif not expected or f"pfss-torch[{expected}]" not in str(exc):
            raise
        result = "expected optional import"
    else:
        if expected:
            raise AssertionError(f"Unexpected {expected} support in the minimal environment")
        result = "executed"
    if profile == "solar":
        import matplotlib.pyplot as plt
        for number in plt.get_fignums():
            plt.figure(number).canvas.draw()
        plt.close("all")
    records.append(dict(file=label, block=index, result=result, extra=extra))
    print(label, index, result, flush=True)


def page(path, profile, records):
    scope = {"__name__": "__main__"}
    blocks = re.findall(r"^```python\n(.*?)^```", path.read_text(), re.M | re.S)
    for i, text in enumerate(blocks, 1):
        code = compile(text, f"{path.name} block {i}", "exec")
        check(path.name, i, lambda: exec(code, scope), profile, records)
    scope.clear()
    gc.collect()


def adapt_fixture(path):
    """Use two synthetic members, without downloading an observation."""
    import numpy as np
    from astropy.io import fits

    lat = np.deg2rad(np.arange(-89.5, 90))[:, None]
    lon = np.deg2rad(np.arange(0.5, 360))[None, :]
    br = np.sin(lat) + 0.2 * np.cos(lat) * np.cos(lon)
    meta = dict(MODEL="ADAPT", MAPPARAM="mag", LATTYPE=0, LNGTYPE=0, NREAL=2,
                CTYPE1="Long", CTYPE2="Lat", CUNIT1="deg", CUNIT2="deg", BUNIT="GAUSS",
                CDELT1=1., CDELT2=1., CRVAL1=180., CRVAL2=0., CRPIX1=180.5, CRPIX2=90.5)
    fits.writeto(path, np.stack([br, -br]), fits.Header(meta))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("profile", choices=["minimal", "solar"])
    ap.add_argument("--gong", type=Path, help="Optional path to the CR 2301 GONG map")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    report = args.report.resolve()
    gong = args.gong.resolve() if args.gong else None
    solar = args.profile == "solar"
    if not __debug__:
        raise RuntimeError("Examples with assertions need Python without -O")
    torch.set_num_threads(4)
    os.environ["MPLBACKEND"] = "Agg"
    records = []
    original = Path.cwd()
    print(pf.__version__, pf.__file__, flush=True)
    with TemporaryDirectory() as folder:
        try:
            os.chdir(folder)
            if solar:
                if gong:
                    shutil.copyfile(gong, OBS)
                    if pf.read(OBS).rotation != 2301:
                        raise ValueError("Use the GONG CR 2301 observation")
                else:
                    pf.data.example().write(OBS)
                shutil.copyfile(OBS, "gong.fits.gz")
                adapt_fixture(ADAPT)
            for path in [ROOT/"README.md", ROOT/"PYPI.md", *sorted((ROOT/"docs").rglob("*.md"))]:
                # Several pages intentionally use the same output filenames.
                work = Path(folder)/path.relative_to(ROOT).with_suffix("")
                work.mkdir(parents=True)
                if solar:
                    for name in (OBS, "gong.fits.gz", ADAPT):
                        shutil.copyfile(Path(folder)/name, work/name)
                os.chdir(work)
                page(path, args.profile, records)
            os.chdir(folder)
            for path in sorted((ROOT/"examples").glob("*.py")):
                argv = sys.argv
                try:
                    sys.argv = [str(path)]
                    if path.name == "adapt.py":
                        sys.argv.extend([ADAPT, "--realization", "0"])
                    check(path.name, 1, lambda: runpy.run_path(str(path), run_name="__main__"),
                          args.profile, records)
                finally:
                    sys.argv = argv
            if solar:
                for name in ("topology/paths.html", "topology/paths.png", "topology/holes.pdf",
                             "README/corona.html", "docs/products/overview.pdf",
                             "docs/products/source.fits.gz", "docs/magnetograms/canonical.fits.gz"):
                    if Path(name).stat().st_size < 100:
                        raise ValueError(f"Empty export {name}")
        finally:
            os.chdir(original)
    checked = {(row["file"], row["block"]) for row in records}
    if not OPTIONAL.keys() <= checked:
        raise ValueError(f"Missing optional examples {OPTIONAL.keys()-checked}")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(profile=args.profile, version=pf.__version__,
                                      observation=bool(solar and gong), checks=records), indent=2)+"\n")
    print(len(records), "checks,", sum(r["result"]=="executed" for r in records), "executed")


if __name__ == "__main__":
    main()
