"""Offline topology checks against the analytic axial dipole and periodic geometry."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import pfss_torch as pf


@unittest.skipUnless(find_spec("numba") and find_spec("contourpy"), "install [trace]")
class TopologyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = pf.MagnetogramControls(72, 36)
        cls.mag = pf.Magnetogram.from_array(c.dipole(1., tilt_deg=0, longitude_deg=0),
                                            unit="G", lon0=37)
        cls.sol = pf.Model(cls.mag, nr=40).solve()

    def test_dipole(self):
        lines = self.sol.trace(seeds=[[1, 70, 0], [1, -70, 200], [1, 10, 55],
                                      [1.5, 0, 17], [2.5, 90, 123]])
        self.assertIsInstance(lines, pf.FieldLines)
        np.testing.assert_array_equal(lines.valid, True)
        np.testing.assert_array_equal(lines.is_open, [True, True, False, False, True])
        np.testing.assert_array_equal(lines.polarity, [1, -1, 0, 0, 1])
        np.testing.assert_array_equal(lines.footpoint_valid.sum(1), [1, 1, 2, 2, 1])
        self.assertTrue(np.isnan(lines.footpoints[~lines.footpoint_valid]).all())
        self.assertTrue(np.isnan(lines.expansion_factor[~lines.is_open]).all())
        self.assertEqual(lines.endpoints[-1, 1, 0], 2.5)
        self.assertEqual(lines.endpoints[-1, 0, 0], 1.)
        # At the dipole axis, Br(rss) / Br(1) = 3 / (1+2*rss**3).
        expected = (1+2*2.5**3)/(3*2.5**2)
        self.assertLess(abs(lines.expansion_factor[-1]/expected-1), .025)
        for path in lines.paths:
            self.assertTrue(np.all((path[:, 0] >= 1-1e-12) & (path[:, 0] <= 2.5+1e-12)))

    def test_equal_area_caps(self):
        h = self.sol.coronal_holes()
        self.assertTrue(h.valid.all())
        # Last closed line reaches the equator at the source surface.
        fraction = 1 - np.sqrt(1 - 3*2.5**2/(1 + 2*2.5**3))
        self.assertLess(abs(h.open.mean()-fraction), 2/36)
        np.testing.assert_array_equal(h.open, h.open[::-1])
        np.testing.assert_array_equal(h.polarity, -h.polarity[::-1])
        np.testing.assert_array_equal(h.polarity[0], -1)
        np.testing.assert_array_equal(h.polarity[-1], 1)

    def test_analytic_equator_and_seam(self):
        from pfss_torch.tracing import _periodic_contours
        curve, = self.sol.neutral_line()
        np.testing.assert_allclose(curve.latitude, 0, atol=1e-8)
        self.assertAlmostEqual(abs(curve.longitude[0]-curve.longitude[-1]), 360.)
        # A small loop straddling the wrap should be joined into one curve.
        y = (np.arange(30)+.5)/15-1
        z = np.cos(np.deg2rad(np.arange(60)*6+3))[None] - y[:, None]**2 - .8
        loop, = _periodic_contours(z, 0., 0.)
        np.testing.assert_allclose(loop[0], loop[-1], atol=1e-10)
        self.assertLess(np.max(abs(np.diff(loop[:, 0]))), 6.01)

    def test_wrap_and_uniform(self):
        a = self.sol.trace(n_seeds=16)
        b = self.sol.trace(n_seeds=16)
        np.testing.assert_array_equal(a.seeds, b.seeds)
        self.assertTrue(np.all(a.seeds[:, 0] > 1))
        np.testing.assert_allclose(np.diff(np.sin(np.deg2rad(a.seeds[:, 1]))), -2/16)
        seeds = torch.tensor([[1.4, 45, -7], [1.4, 45, 353]], requires_grad=True)
        lines = self.sol.trace(seeds=seeds, n_seeds=99)
        self.assertEqual(len(lines), 2)
        np.testing.assert_allclose(lines.paths[0], lines.paths[1])

    def test_failures(self):
        line = self.sol.trace(seeds=[[1.3, 20., 190.]], max_steps=1)
        self.assertEqual(line.status[0], "integration_limit")
        self.assertFalse(line.valid[0])
        self.assertFalse(line.footpoint_valid.any())
        self.assertTrue(np.isnan(line.expansion_factor[0]))
        zero = pf.Model(pf.Magnetogram.from_array(np.zeros((8, 16)), unit="G", lon0=0),
                        nr=8).solve()
        a = zero.trace(n_seeds=4)
        np.testing.assert_array_equal(a.status, "weak_field")
        self.assertFalse(zero.coronal_holes().valid.any())
        self.assertEqual(zero.neutral_line(), ())
        for kw in [dict(n_seeds=0), dict(seeds="random"), dict(seeds=[[1, 100, 0]]),
                   dict(seeds=[[3, 0, 0]]), dict(seeds=[]), dict(step_size=0),
                   dict(seeds=[[1., 2., np.nan]]), dict(max_steps=-1)]:
            with self.assertRaises(ValueError):
                self.sol.trace(**kw)

    def test_other_radius_and_resolution(self):
        sol = pf.Model(self.mag, rss=1.8, nr=21, dtype=torch.float32).solve()
        lines = sol.trace(seeds=[[1.75, -70, 41], [1.6, 70, 250]])
        self.assertTrue(lines.is_open.all())
        np.testing.assert_allclose(lines.endpoints[:, :, 0].max(axis=1), 1.8, atol=1e-6)

    def test_viewer(self):
        lines = self.sol.trace(n_seeds=10)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "lines.html"
            lines.write_html(path)
            text = path.read_text()
            self.assertIn("canvas", text)
            self.assertNotIn("DATA_HERE", text)
            self.assertNotIn("https://", text)
            with self.assertRaises(FileExistsError):
                lines.write_html(path)

    @unittest.skipUnless(find_spec("matplotlib"), "install [plot]")
    def test_plots(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")
        lines = self.sol.trace(n_seeds=36)
        fig, ax = lines.plot_3d(longitude=40, latitude=13)
        fig.canvas.draw()
        self.assertTrue(ax.collections)
        fig, ax = self.sol.coronal_holes().plot()
        fig.canvas.draw()
        self.assertEqual(ax.get_xlim(), (37., 397.))
