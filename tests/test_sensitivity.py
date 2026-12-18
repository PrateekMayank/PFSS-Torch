"""Scientific contracts for Phase VI. Offline and independent of GONG data."""

import unittest
from importlib.util import find_spec

import torch

import pfss_torch as pf


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.c = pf.MagnetogramControls(32, 16, lon0=335)
        b = self.c.dipole(1., tilt_deg=28, longitude_deg=42) + .17 + .03*self.c.mode('S3_2')
        self.mag = pf.Magnetogram.from_array(b, unit='G', lon0=335)
        self.model = pf.Model(self.mag, nr=14, rss=2.4)
        self.point = dict(radius=1.52, latitude=23., longitude=8.)

    def test_composition(self):
        m = self.mag
        a = m.scale(1.4).adjust_poles(north=1.2, south=.8)
        expected = 1.4*m.br*(1 + .2*(self.c.north_mask-self.c.south_mask))
        torch.testing.assert_close(a.br, expected)
        self.assertEqual(a.history[:-2], m.history)
        self.assertEqual(a.lon0, 335)
        self.assertNotEqual(a.br.data_ptr(), m.br.data_ptr())
        self.assertAlmostEqual(m.mean_field.item(), .17)
        for k in self.c.names:
            adjusted = a.add_harmonic(int(k[1]), int(k[3]), phase='cos' if k[0]=='C' else 'sin',
                                      amplitude=-.12)
            torch.testing.assert_close(adjusted.br-a.br, -.12*self.c.mode(k))
        self.assertEqual(len(self.c.names), 15)

    def test_dipole_and_bipole(self):
        ctrl = self.c
        trial = self.mag.adjust_dipole(factor=.9, tilt_change=3, longitude_change=-12)
        expected = self.mag.br+ctrl.dipole_adjustment(self.mag.br, gain=-.1,
                                                      tilt_change_deg=3, lon_change_deg=-12)
        torch.testing.assert_close(trial.br, expected)
        axial = pf.Magnetogram.from_array(ctrl.dipole(1.), unit='G', lon0=335)
        torch.testing.assert_close(axial.adjust_dipole(factor=1.2).br, axial.br*1.2)
        with self.assertRaisesRegex(ValueError, 'Cartesian'):
            axial.adjust_dipole(tilt_change=1)
        added = self.mag.add_bipole(flux_mx=2e21, latitude=10, longitude=2,
                                     separation=90, width=3)
        change = added.br-self.mag.br
        self.assertLess(abs(change.sum().item()), 1e-12)
        flux = change.clamp_min(0).sum()*ctrl.omega*6.957e10**2
        self.assertAlmostEqual(flux.item()/2e21, 1, places=9)

    def test_invalid_controls(self):
        m = self.mag
        for f in (lambda: m.scale(-1), lambda: m.scale([2]), lambda: m.adjust_poles(north=-1),
                  lambda: m.adjust_poles(start=75), lambda: m.add_harmonic(0, 0, amplitude=.1),
                  lambda: m.add_harmonic(2, 0, amplitude=1, phase="sin"),
                  lambda: m.add_harmonic(16, 2, amplitude=.1),
                  lambda: m.add_bipole(flux_mx=1, latitude=91, longitude=0),
                  lambda: m.adjust_dipole(factor=-.1)):
            with self.assertRaises(ValueError):
                f()

    def test_chain_and_diagnostic_isolation(self):
        a = self.mag.br.new_tensor(.06, requires_grad=True)
        rss = self.mag.br.new_tensor(2.3, requires_grad=True)
        model = pf.Model(self.mag.add_harmonic(1, 0, amplitude=a), rss=rss, nr=14)
        with torch.no_grad():
            s = model.sensitivity("open_flux", wrt=("magnetogram", "rss", "harmonics"))
        self.assertFalse(s.value.requires_grad)
        self.assertIsNone(a.grad)
        da, dr = torch.autograd.grad(model.open_flux(), (a, rss))
        torch.testing.assert_close(da, s.harmonics["C1_0"])
        torch.testing.assert_close(dr, s.rss)
        self.assertEqual(list(s.harmonics), list(self.c.names))
        self.assertLess(abs(float(s.magnetogram.sum()/s.value)), 1e-12)
        self.assertEqual(s.units['value'], 'Mx')
        self.assertIn('Mx/R_sun', s.summary())
        with self.assertRaises(TypeError):
            s.reference['rss'] = 4.

    def test_point_and_custom(self):
        for k in ("br", "btheta", "bphi", "bmag", "bphi_normalized"):
            s = self.model.sensitivity(k, **self.point)
            def value(r):
                b = pf.Model(self.mag, rss=r, nr=14).solve().sample(**self.point)
                return b.bphi/b.bmag if k == "bphi_normalized" else getattr(b, k)
            h = 1.e-5
            torch.testing.assert_close(s.rss, (value(2.4+h)-value(2.4-h))/(2*h),
                                       atol=2.e-8, rtol=1.e-6)
        custom = self.model.sensitivity(lambda sol: sol.sample(**self.point).br, wrt='rss')
        torch.testing.assert_close(custom.rss, self.model.sensitivity('br', **self.point).rss)
        self.assertIsNone(custom.magnetogram)
        self.assertIsNone(custom.harmonics)
        self.assertEqual(custom.units['value'], 'user-defined')
        with self.assertRaises(ValueError):
            custom.plot()

    def test_weak_and_invalid_observables(self):
        for func in (lambda sol: sol.source_surface_br, lambda sol: 1,
                     lambda sol: sol.source_surface_br.mean().detach(),
                     lambda sol: torch.tensor(2., requires_grad=True),
                     lambda sol: sol.source_surface_br.sum()*float('nan')):
            with self.assertRaises(ValueError):
                self.model.sensitivity(func)
        for name, kw in [('bad', {}), ('br', {}), ('open_flux', self.point),
                         ('open_flux', dict(wrt=("rss", "rss"))),
                         ('open_flux', dict(wrt='other')),
                         ('bphi_normalized', dict(threshold=100, **self.point))]:
            with self.assertRaises(ValueError):
                self.model.sensitivity(name, **kw)

    def test_fit(self):
        target = self.model.open_flux()
        fit = pf.Model(self.mag, nr=14, rss=2.85).fit_radius(target_open_flux=target, rtol=1.e-11)
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.rss, 2.4, places=9)
        self.assertLessEqual(abs(fit.residual), 1.e-11)
        self.assertEqual(fit.flux, fit.history[-1].flux)
        self.assertEqual(fit.iterations, len(fit.history)-1)
        for outside in (.001, 100.):
            failed = self.model.fit_radius(target_open_flux=outside*target)
            self.assertFalse(failed.converged)
            self.assertEqual(failed.status, 'unreachable')
        endpoint = self.model.fit_radius(target_open_flux=target, bounds=(2.4, 4.))
        self.assertTrue(endpoint.converged)
        self.assertEqual(endpoint.iterations, 0)
        self.assertEqual(self.model.fit_radius(target_open_flux=.95*target, max_iter=0).status,
                         "max_iter")
        for kw in [dict(bounds=(2,1)), dict(max_iter=-1), dict(rtol=0)]:
            with self.assertRaises(ValueError):
                self.model.fit_radius(target_open_flux=target, **kw)
        with self.assertRaises(ValueError):
            self.model.fit_radius(target_open_flux=0.)

    def test_constrained_pixel_metric(self):
        g = self.model.sensitivity("open_flux")
        k = self.model.sensitivity("bphi_normalized", **self.point)
        for basis in ('pixels','harmonics'):
            q = self.model.constrained_perturbation("bphi_normalized", amplitude=.01,
                                                    basis=basis, **self.point)
            self.assertEqual(q.status, 'ok')
            self.assertFalse(q.delta_br.requires_grad)
            self.assertAlmostEqual(q.delta_br.square().mean().sqrt().item(), .01)
            self.assertAlmostEqual(float((g.magnetogram*q.delta_br).sum()/g.value), 0, places=13)
            self.assertAlmostEqual(q.delta_br.mean().item(), 0, places=13)
            self.assertGreater(q.predicted_change.item(), 0.)
            if basis == 'harmonics':
                D = self.c.basis.flatten(1)
                proj = D.T @ torch.linalg.solve(D@D.T, D@q.delta_br.flatten())
                torch.testing.assert_close(proj, q.delta_br.flatten())
            trial = pf.Model(q.magnetogram, nr=14, rss=2.4)
            point = trial.solve().sample(**self.point)
            torch.testing.assert_close(q.actual_change, point.bphi/point.bmag-k.value)
            torch.testing.assert_close(q.flux_change, trial.open_flux()-g.value)

    def test_degenerate_constraint(self):
        mag = pf.Magnetogram.from_array(torch.zeros_like(self.mag.br), unit="G", lon0=0)
        q = pf.Model(mag, nr=14).constrained_perturbation("br", amplitude=.1, **self.point)
        self.assertEqual(q.status, "degenerate_constraint")
        self.assertFalse(q.delta_br.any())

    @unittest.skipUnless(find_spec("matplotlib"), "install [plot]")
    def test_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, 'all')
        s = self.model.sensitivity('open_flux', wrt=('magnetogram','harmonics'))
        fig, axes = plt.subplots(1, 2)
        self.assertIs(s.plot(ax=axes[0])[1], axes[0])
        self.assertIs(s.plot('harmonics', axes[1])[1], axes[1])
        fig.canvas.draw()
        fit = self.model.fit_radius(target_open_flux=s.value*.94)
        fit.plot_history()[0].canvas.draw()
