"""External GONG checks of gradients, composed controls and synthetic inversion."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy

import torch
import pfss_torch as pf

RSUN2 = (6.957e10)**2


def adjust(mag, x):
    # Scale flux in 10^22 Mx so every parameter has an order-unity numerical scale.
    return (mag.scale(x[0]).adjust_poles(north=x[1], south=x[2])
            .add_harmonic(2, 1, phase='sin', amplitude=x[3])
            .adjust_dipole(factor=x[4], tilt_change=x[5], longitude_change=x[6])
            .add_bipole(flux_mx=x[7]*1e22, latitude=x[8], longitude=x[9],
                        separation=x[10], tilt=x[11], width=x[12]))


def control_check(mag):
    x = mag.br.new_tensor([1., 1.1, .9, .08, 1.02, 3., 4., 1., 15., 141., 12., 8., 4.],
                          requires_grad=True)
    # Smooth signed field, avoiding the |Br| cusp in this independent test.
    def obs(v):
        return pf.Model(adjust(mag, v)).solve().sample(
            radius=1.5, latitude=20, longitude=140).br
    grad, = torch.autograd.grad(obs(x), x)
    with torch.no_grad():
        h = 1e-5*x.abs().clamp_min(1)
        fields = []
        for step in torch.diag(h):
            fields.extend([adjust(mag, x+step).br, adjust(mag, x-step).br])
        solver = pf.PFSS()
        # Independent tensor-level point readout at the same physical site.
        points = [[1.5, torch.deg2rad(x.new_tensor(20.)).sin().item(),
                   torch.deg2rad(x.new_tensor(140.)).item()]]
        y = torch.stack([solver.sample(v, points)[0, 0] for v in fields])
        fd = (y[::2]-y[1::2])/(2*h)
        torch.testing.assert_close(grad, fd, rtol=1e-5, atol=1e-8)
    return (grad-fd).abs().max().item(), ((grad-fd).norm()/grad.norm()).item()


def validate(mag, baseline, controls, solver):
    obs = pf.Model(mag).sensitivity("open_flux", wrt=("magnetogram", "rss", "harmonics"))
    torch.testing.assert_close(obs.value, mag.br.new_tensor(baseline["flux"]*RSUN2))
    torch.testing.assert_close(obs.rss, mag.br.new_tensor(baseline["dR"]*RSUN2))
    b = solver.source_surface(mag.br)
    # The direct source operator is symmetric in the equal-area pixel metric.
    adj = solver.source_surface(b.sign()) * (solver.omega*2.5**2*RSUN2)
    adj_err = (obs.magnetogram-adj).norm()/adj.norm()
    # Full finite reruns. At a near-neutral cell a fixed step can cross the
    # absolute-value cusp. Record any sign reversals and the error of the stencil.
    eps = 1.e-6
    amps = [mag.add_harmonic(int(k[1]), int(k[3]), phase='cos' if k[0]=='C' else 'sin',
                              amplitude=eps).br-mag.br for k in controls.names]
    perturb = torch.stack(amps)
    torch.testing.assert_close(perturb, eps*controls.basis, atol=2e-13, rtol=1e-7)
    values = torch.cat([solver.source_surface(batch) for batch in
                        torch.cat([mag.br+perturb, mag.br-perturb]).split(5)])
    plus, minus = values.chunk(2)
    fd = (plus.abs()-minus.abs()).sum((-2,-1))*(solver.omega*2.5**2*RSUN2/(2*eps))
    harmonics = torch.stack(list(obs.harmonics.values()))
    relative = ((fd-harmonics).norm()/harmonics.norm()).item()
    fd_r = (solver.unsigned_open_flux(mag.br, 2.5+eps) -
            solver.unsigned_open_flux(mag.br, 2.5-eps))*RSUN2/(2*eps)
    relative_r = (fd_r/obs.rss-1).abs().item()
    if not (relative < 1e-3 and relative_r < 1e-3 and adj_err < 1e-11):
        raise ValueError((mag.rotation, relative, relative_r, adj_err))
    control_abs, control_rel = control_check(mag)
    row = dict(cr=mag.rotation, flux_Mx=obs.value.item(), dflux_drss=obs.rss.item(),
               baseline_flux_rel=abs(obs.value.item()/(baseline['flux']*RSUN2)-1),
               baseline_drss_rel=abs(obs.rss.item()/(baseline['dR']*RSUN2)-1),
               pixel_adjoint_rel=adj_err.item(), harmonic_fd_rel=relative,
               sign_changes=int((plus.sign()!=minus.sign()).sum()), rss_fd_rel=relative_r,
               controls_max_abs=control_abs, controls_rel=control_rel)
    for key, v in obs.harmonics.items():
        row[key] = v.item()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("gong", "phase2", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(pf.__version__, pf.__file__, flush=True)
    recover = runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples/invert.py'))['recover']
    archive = json.loads((args.phase2/'manifest.json').read_text())
    baseline = {x['cr']: x for x in json.loads((args.phase2/'baseline.json').read_text())}
    solver, controls = pf.PFSS(), pf.MagnetogramControls()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'gradients.csv').open('w', newline='') as f, (args.out/'recovery.csv').open('w', newline='') as g:
        writer = None
        steps = csv.writer(g)
        steps.writerow(['cr','evaluation','correction_G','rss','relative_squared_error'])
        for item in archive:
            path = args.gong/item['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
                raise ValueError(f"Input mismatch for {path}")
            mag = pf.read(path)
            row = validate(mag, baseline[mag.rotation], controls, solver)
            history = recover(mag)
            last_a, last_r, loss = history[-1]
            if not (abs(last_a+.08)<1e-5 and abs(last_r-2.5)<1e-5 and loss<1e-12):
                raise ValueError((mag.rotation, last_a, last_r, loss))
            for i, step in enumerate(history):
                steps.writerow([mag.rotation,i,*step])
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            g.flush()
            print(mag.rotation, row["harmonic_fd_rel"], row["rss_fd_rel"], flush=True)


if __name__ == "__main__":
    main()
