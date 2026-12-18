"""High-level products against the tensor API and analytic coordinate identities."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pfss_torch as pfss


class ProductTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.mag = pfss.Magnetogram.from_array(rng.normal(size=(12, 24)), unit="G", lon0=347.)
        self.model = pfss.Model(self.mag, nr=9, rss=2.35, chunk_size=3)
        self.core = pfss.PFSS(24, 12, 9, chunk_size=3)
        self.sol = self.model.solve()

    def test_source_only(self):
        with patch.object(pfss.PFSS, "_grid_block", side_effect=AssertionError("volume")):
            s = self.model.solve()
            flux = self.model.open_flux()
        expected = self.core.source_surface(self.mag.br, 2.35)
        self.assertTrue(torch.equal(s.source_surface_br, expected))
        area = 4 * np.pi * (2.35 * 6.957e10)**2
        torch.testing.assert_close(flux, expected.abs().mean() * area)
        self.assertEqual(flux.ndim, 0)

    def test_nodes_and_components(self):
        shell = self.sol.shell(1.48)
        self.assertIsInstance(shell, pfss.Shell)
        self.assertEqual(shell.radius.ndim, 0)
        self.assertTrue(torch.equal(shell.vectors,
                                    self.core.shells(self.mag.br, [1.48], 2.35).vectors[0]))
        vol = self.sol.grid()
        field = self.core(self.mag.br, 2.35)
        self.assertEqual(vol.vectors.shape, (10, 13, 25, 3))
        self.assertTrue(torch.equal(vol.vectors, field.vectors))
        self.assertTrue(torch.equal(vol.radius, field.radii))
        for data in (shell, vol):
            self.assertTrue(torch.equal(data.vectors[..., 0, :], data.vectors[..., -1, :]))
            self.assertEqual(data.longitude[[0, -1]].tolist(), [347., 707.])
            self.assertEqual(data.latitude[[0, -1]].tolist(), [-90., 90.])
            torch.testing.assert_close(data.bmag, (data.br**2 + data.btheta**2 + data.bphi**2).sqrt())
            direction, mask = data.unit_vector()
            torch.testing.assert_close(direction[mask].norm(dim=-1), torch.ones_like(data.br[mask]))

    def test_sample_wrap_poles_and_broadcast(self):
        s = self.sol
        q = s.sample(radius=1.5, latitude=20, longitude=140)
        self.assertEqual(q.br.shape, ())
        self.assertEqual(q.vectors.shape, (3,))
        target = self.core.sample(self.mag.br, [[1.5, np.sin(np.deg2rad(20)),
                                                np.deg2rad(153)]], 2.35)
        torch.testing.assert_close(q.vectors, target[0])
        lat = [[-90], [-30], [0], [30], [90]]
        lon = [347, -13, 707, 346.99, 347.01]
        points = s.sample(radius=1.5, latitude=lat, longitude=lon)
        self.assertEqual(points.vectors.shape, (5, 5, 3))
        for i in (1, 2):
            torch.testing.assert_close(points.vectors[:, 0], points.vectors[:, i])
        torch.testing.assert_close(points.vectors[:, 0], s.shell(1.5).vectors[::3, 0])
        left = s.sample(radius=1.5, latitude=0, longitude=347 - 1e-8)
        right = s.sample(radius=1.5, latitude=0, longitude=347 + 1e-8)
        torch.testing.assert_close(left.vectors, right.vectors, atol=1e-9, rtol=1e-8)
        many = s.sample(radius=[[1.2], [1.5]], latitude=[0, 20], longitude=140)
        torch.testing.assert_close(many.vectors[1, 1], q.vectors)

    def test_gradient_and_snapshot(self):
        m = self.mag.br.clone().requires_grad_()
        r = m.new_tensor(2.35, requires_grad=True)
        mag = pfss.Magnetogram.from_array(m, unit="G", lon0=347)
        model = pfss.Model(mag, rss=r, nr=9, chunk_size=3)
        self.assertNotEqual(model.magnetogram.br.data_ptr(), mag.br.data_ptr())
        self.assertNotEqual(model.rss.data_ptr(), r.data_ptr())
        sol = model.solve()
        point = sol.sample(radius=1.42, latitude=0, longitude=347)
        obs = model.open_flux()/6.957e10**2 + point.btheta + sol.shell(1.51).br[3, 5]
        core = self.core.unsigned_open_flux(m, r) + self.core.sample(m, [[1.42, 0, 0]], r)[0, 1]
        core = core + self.core.shells(m, [1.51], r).Br[0, 3, 5]
        for x, y in zip(torch.autograd.grad(obs, (m, r)), torch.autograd.grad(core, (m, r))):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-11)

    def test_mask_and_dtype(self):
        m = torch.zeros(12, 24, requires_grad=True)
        mag = pfss.Magnetogram.from_array(m, unit="G", lon0=0)
        sol = pfss.Model(mag, nr=7, dtype=torch.float32).solve()
        self.assertEqual(sol.source_surface_br.dtype, torch.float32)
        field = sol.shell(1.5)
        directions, mask = field.unit_vector()
        self.assertFalse(mask.any())
        self.assertFalse(directions.any())
        self.assertFalse(torch.autograd.grad(directions.sum(), m)[0].any())
        with self.assertRaises(ValueError):
            field.unit_vector(float("nan"))

    def test_invalid_settings_and_points(self):
        with self.assertRaisesRegex(TypeError, "from_array"):
            pfss.Model(self.mag.br)
        for options in [dict(rss=1), dict(rss=float("nan")), dict(rss=[2.5]),
                        dict(chunk_size=True), dict(nr=3.5), dict(nr=1), dict(chunk_size=0),
                        dict(dtype=torch.float16), dict(device="mps"), dict(device="meta")]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                pfss.Model(self.mag, **options)
        for r in [1., 2.35, 3., float("inf")]:
            with self.assertRaises(ValueError):
                self.sol.shell(r)
            with self.assertRaises(ValueError):
                self.sol.sample(radius=r, latitude=0, longitude=0)
        for lat, lon in [(91, 0), (0, np.nan), ([], 0), ([1, 2], [1, 2, 3])]:
            with self.assertRaises(ValueError):
                self.sol.sample(radius=1.1, latitude=lat, longitude=lon)

    @unittest.skipUnless(find_spec("astropy"), "install [io] for FITS")
    def test_export(self):
        from astropy.io import fits
        from astropy.wcs import WCS

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.fits.gz"
            with patch.object(pfss.PFSS, "_grid_block", side_effect=AssertionError("volume")):
                self.sol.write_source_surface(path)
            with self.assertRaises(OSError):
                self.sol.write_source_surface(path)
            self.sol.write_source_surface(path, overwrite=True)
            a, h = fits.getdata(path, header=True)
            self.assertEqual(h["RSS"], 2.35)
            self.assertEqual(h["NR"], 9)
            self.assertEqual(h["PFSSVER"], pfss.__version__)
            self.assertEqual(h["BUNIT"], "G")
            self.assertAlmostEqual(h["MEANBR"], self.mag.mean_field.item())
            self.assertNotIn("DATE-OBS", h)
            np.testing.assert_array_equal(a, self.sol.source_surface_br.numpy())
            lon, lat = WCS(h).wcs_pix2world([0, 23], [0, 11], 0)
            np.testing.assert_allclose(lon, self.mag.longitude[[0, -1]] % 360)
            np.testing.assert_allclose(lat, self.mag.latitude[[0, -1]])

    @unittest.skipUnless(find_spec("sunpy"), "install [io] for SunPy")
    def test_sunpy_model(self):
        model = pfss.Model(self.mag.to_sunpy(), nr=9, rss=2.35)
        torch.testing.assert_close(model.solve().source_surface_br, self.sol.source_surface_br)
        self.assertEqual(model.magnetogram.lon0, 347)

    @unittest.skipUnless(find_spec("matplotlib"), "install [plot] for maps")
    def test_maps(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.addCleanup(plt.close, "all")
        with patch.object(plt, "show", side_effect=AssertionError("show")):
            with patch.object(pfss.PFSS, "_grid_block", side_effect=AssertionError("volume")):
                fig, axes = self.sol.plot()
            fig.canvas.draw()
            self.assertEqual(len(axes), 2)
            np.testing.assert_array_equal(axes[0].images[0].get_array(), self.mag.balanced_br)
            np.testing.assert_array_equal(axes[1].images[0].get_array(), self.sol.source_surface_br)
            self.assertTrue(axes[1].collections)
            fig, axes = self.sol.plot_maps(radii=[1.5, 1.1, 1.4], component="bphi")
            fig.canvas.draw()
            np.testing.assert_array_equal(axes[0].images[0].get_array(), self.sol.shell(1.5).bphi)
            self.assertEqual(axes[0].get_xlim(), (347, 707))
            f, a = plt.subplots()
            fig, ax = self.sol.plot_map(radius=1.3, component="bmag", ax=a)
            self.assertIs(fig, f)
            self.assertIs(ax, a)
            self.assertEqual(ax.images[0].get_clim()[0], 0)
            for r, c in [(1., "btheta"), (2.35, "bphi"), (.9, "br"), (1.2, "bad")]:
                with self.assertRaises(ValueError):
                    self.sol.plot_map(radius=r, component=c)
