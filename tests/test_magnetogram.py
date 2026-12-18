"""No archive or network required."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import pfss_torch as pfss


class MagnetogramTests(unittest.TestCase):
    def test_example(self):
        m = pfss.data.example()
        self.assertEqual(m.shape, (90, 180))
        self.assertIsNone(m.obstime)
        self.assertIsNone(m.original_header)
        self.assertEqual(m.unit, "G")
        lat, lon = np.radians(m.latitude)[:, None], np.radians(m.longitude)
        expected = np.sin(lat)*np.cos(np.pi/6) + .5*np.cos(lat)*np.cos(lon - np.pi/4)
        np.testing.assert_allclose(m.br.numpy(), expected, atol=1e-14)

    def test_array_and_metadata(self):
        a = np.arange(24, dtype=">f4").reshape(3, 8)[:, ::-1]
        m = pfss.Magnetogram.from_array(a, unit="gauss", lon0=-10)
        a[:] = 0
        self.assertEqual(m.mean_field.item(), 11.5)
        self.assertEqual(m.balanced_br.sum().item(), 0)
        self.assertEqual(m.br[0, 0].item(), 7)
        self.assertEqual(m.lon0, 350)
        self.assertEqual(m.longitude[0], 372.5)
        self.assertIn("11.5 G", m.summary())
        with self.assertRaises(TypeError):
            m.meta["BUNIT"] = "T"

    def test_gradient_through_tesla(self):
        field = torch.arange(32, dtype=torch.float64).reshape(4, 8).requires_grad_()
        mag = pfss.Magnetogram.from_array(field, unit="T", lon0=0)
        self.assertNotEqual(field.data_ptr(), mag.br.data_ptr())
        flux = pfss.PFSS(8, 4, 5).unsigned_open_flux(mag.br)
        gt, gg = torch.autograd.grad(flux, (field, mag.br))
        torch.testing.assert_close(gt, 1e4 * gg)
        self.assertGreater(gt.norm(), 0)

    def test_invalid_inputs(self):
        a = np.ones((2, 4))
        for x in [a[:, :3], a[None], np.ones((2, 5)), a*1j, torch.ones(2, 4).long(),
                  a*np.nan, a*np.inf, np.ma.masked_equal(a, 1)]:
            with self.assertRaises((TypeError, ValueError)):
                pfss.Magnetogram.from_array(x, unit="G", lon0=0)
        for kw in (dict(unit="nT"), dict(lon0=np.inf), dict(frame="stonyhurst")):
            with self.assertRaises(ValueError):
                pfss.Magnetogram.from_array(a, **(dict(unit="G", lon0=0) | kw))


@unittest.skipUnless(find_spec("astropy"), "install [io] for FITS")
class FitsTests(unittest.TestCase):
    def setUp(self):
        from astropy.io import fits
        self.fits = fits
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "in.fits.gz"
        self.out = self.path.with_name("out.fits")
        self.data = np.arange(32, dtype=float).reshape(4, 8)
        self.header = fits.Header(dict(
            CTYPE1="CRLN-CEA", CTYPE2="CRLT-CEA", CUNIT1="deg", CUNIT2="deg",
            CRPIX1=4.5, CRPIX2=2.5, CRVAL1=150., CRVAL2=0., PV2_1=1.,
            CDELT1=45., CDELT2=np.degrees(.5), BUNIT="T", BTYPE="Br"))

    def load(self, data=None, **kw):
        h = self.header.copy()
        h.update(kw)
        self.fits.writeto(self.path, self.data if data is None else data, h, overwrite=True)
        return pfss.read(self.path)

    def test_axes_offset_and_export(self):
        from astropy.wcs import WCS
        for x, y in [(1, 1), (-1, 1), (-1, -1), (1, -1)]:
            m = self.load(self.data[::y, ::x], CDELT1=x*45, CDELT2=y*np.degrees(.5))
            self.assertEqual(m.lon0, 330)
            np.testing.assert_array_equal(m.br.numpy(), 1e4*self.data)
            self.assertEqual(m.original_header["BUNIT"], "T")
            m.original_header["BUNIT"] = "G"
            self.assertEqual(m.original_header["BUNIT"], "T")
            self.assertIsNone(m.obstime)
            m.write(self.out, overwrite=True)
            back = pfss.read(self.out)
            self.assertEqual(back.history, m.history)
            self.assertEqual(back.lon0, m.lon0)
            self.assertTrue(torch.equal(m.br, back.br))
            wcs = WCS(back.original_header)
            lon, lat = wcs.wcs_pix2world([0, 1, 7], [0, 1, 3], 0)
            np.testing.assert_allclose(lon, [352.5, 37.5, 307.5])
            np.testing.assert_allclose(lat, m.latitude[[0, 1, 3]])
        with self.assertRaises(OSError):
            m.write(self.out)

    def test_gong(self):
        h = self.header
        for k in ("CUNIT1", "CUNIT2", "BTYPE"):
            del h[k]
        h.add_history("Original history")
        m = self.load(TELESCOP="NSO-GONG", BUNIT="GAUSS", CDELT2=.5, IMTYPE="MAGNETIC",
                      CAR_ROT=2301, **{"DATE-OBS": "2025-09-17", "TIME-OBS": "08:24"})
        self.assertEqual(m.obstime, "2025-09-17T08:24:00")
        self.assertEqual(m.history[0], "Original history")
        m.write(self.out)
        back = pfss.read(self.out)
        self.assertEqual(back.instrument, "NSO-GONG")
        self.assertEqual(back.rotation, 2301)
        self.assertEqual(back.obstime, m.obstime)
        self.assertEqual(back.history, m.history)
        self.assertEqual(back.meta["CUNIT2"], "deg")

    def test_ambiguous_and_nonradial(self):
        for label in ("non-radial field", "B_phi", "B_LOS"):
            with self.assertRaises(ValueError):
                self.load(BTYPE=label)
        self.header.append(("CDELT1", 1.))
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.load()

    def test_hdu_selection(self):
        fits = self.fits
        image = fits.ImageHDU(self.data, self.header)
        fits.HDUList([fits.PrimaryHDU(), image, fits.BinTableHDU()]).writeto(self.path)
        self.assertEqual(pfss.read(self.path).shape, (4, 8))
        fits.HDUList([fits.PrimaryHDU(self.data, self.header), image]).writeto(
            self.path, overwrite=True)
        for i in (None, -1, 2, True, "0"):
            with self.assertRaises(ValueError):
                pfss.read(self.path, hdu=i)
        self.assertEqual(pfss.read(self.path, hdu=1).shape, (4, 8))

    def test_invalid_maps(self):
        for key, bad in dict(CTYPE1="CRLN-CAR", CTYPE2="HGLT-CEA", BUNIT="counts",
                             BTYPE="LOS magnetic field", CONTENT="Line-of-sight", LONG0=0,
                             CDELT1=360/7, CDELT2=.1, CRVAL2=1, CRPIX2=1, PV2_1=0,
                             CROTA2=1, PC1_2=.1, CUNIT1="arcsec", CD1_1=45).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.load(**{key: bad})
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.load(self.data + np.nan)
        del self.header["BTYPE"]
        with self.assertRaisesRegex(ValueError, "radial"):
            self.load()

    @unittest.skipUnless(find_spec("sunpy"), "install [io] for SunPy")
    def test_sunpy(self):
        m = self.load()
        smap = m.to_sunpy()
        back = pfss.Magnetogram.from_sunpy(smap)
        self.assertIsNone(back.obstime)
        self.assertEqual(back.lon0, m.lon0)
        smap.data[:] = -1
        self.assertTrue(torch.equal(m.br, back.br))
        self.assertEqual(m.br[0, 0], 0)
        smap.mask = np.ones(m.shape, dtype=bool)
        with self.assertRaisesRegex(ValueError, "masked"):
            pfss.Magnetogram.from_sunpy(smap)
