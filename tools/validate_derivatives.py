"""Resolve finite-difference polarity crossings and check fixed vs moving samples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
import pfss_torch as pf


def check(model):
    mag = model.magnetogram
    ctl = pf.MagnetogramControls()
    solver = pf.PFSS()
    s = model.sensitivity("open_flux", wrt=("harmonics", "rss"))
    g = torch.stack(list(s.harmonics.values()))
    rows = []
    for h in (1e-6, 2e-7, 4e-8, 8e-9, 1.6e-9):
        diff = h*ctl.basis
        faces = [solver.source_surface(b) for b in
                 torch.cat([mag.br+diff, mag.br-diff]).split(5)]
        plus, minus = torch.cat(faces).chunk(2)
        high = solver.source_surface(mag.br, 2.5+h)
        low = solver.source_surface(mag.br, 2.5-h)
        flips = int((plus.sign()!=minus.sign()).sum()+(high.sign()!=low.sign()).sum())
        fd = (plus.abs()-minus.abs()).sum((-1,-2))*solver.omega*(2.5*6.957e10)**2/(2*h)
        dr = ((high.abs()*(2.5+h)**2-low.abs()*(2.5-h)**2).sum()
              *solver.omega*6.957e10**2/(2*h))
        rows.append((h, flips, float((fd-g).norm()/g.norm()), abs(float(dr/s.rss)-1)))
        if not flips:
            break
    if flips or max(rows[-1][2:]) > 1.e-6:
        raise AssertionError((mag.rotation, rows))

    point = dict(radius=1.5, latitude=-15, longitude=150)
    fixed = model.sensitivity("bphi", wrt="rss", **point)
    def outer(sol):
        return sol.source_surface_br[85, 149]
    moving = model.sensitivity(outer, wrt="rss")
    eps = 1.e-5
    lo, hi = [pf.Model(mag, rss=2.5+sign*eps).solve() for sign in (-1, 1)]
    f1 = (hi.sample(**point).bphi-lo.sample(**point).bphi)/(2*eps)
    f2 = (outer(hi)-outer(lo))/(2*eps)
    torch.testing.assert_close(fixed.rss, f1, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(moving.rss, f2, rtol=1e-5, atol=1e-8)
    return dict(cr=mag.rotation, initial_crossings=rows[0][1], step=h, final_crossings=flips,
                harmonic_relative_norm=rows[-1][2], rss_relative_error=rows[-1][3],
                fixed_derivative=fixed.rss.item(), fixed_error=abs(float(fixed.rss-f1)),
                moving_derivative=moving.rss.item(), moving_error=abs(float(moving.rss-f2)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("gong", "manifest", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with (args.out/"derivatives.csv").open('w', newline='') as f:
        writer = None
        for item in json.loads(args.manifest.read_text()):
            path = args.gong/item['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f"Input mismatch for {path}")
            result = check(pf.Model(pf.read(path)))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=result.keys())
                writer.writeheader()
            writer.writerow(result)
            print(result['cr'], result['step'], flush=True)


if __name__ == "__main__":
    main()
