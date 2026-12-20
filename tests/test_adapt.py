"""Native ADAPT integration, with a small offline FITS fixture."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import unittest

import numpy as np
import torch

import pfss_torch as pt


class LinearMapTests(unittest.TestCase):
    def setUp(self):
        self.c = pt.MagnetogramControls(72,36,latitude_grid="linear")
        self.mag = pt.Magnetogram.from_array(self.c.dipole(1.), unit='G', lon0=0.,
                                              latitude_grid="linear")

    def test_highlevel(self):
        m = self.mag.add_harmonic(2,0,amplitude=.1).adjust_poles(north=1.1)
        self.assertEqual(m.latitude_grid,"linear")
        model = pt.Model(m, nr=20)
        sol = model.solve()
        torch.testing.assert_close(sol.shell(1.5).latitude,torch.linspace(-90.,90.,37,dtype=m.br.dtype))
        for basis in ["pixels","harmonics"]:
            result = model.constrained_perturbation("bphi_normalized",radius=1.5,
                     latitude=40.,longitude=45.,amplitude=.1,basis=basis)
            self.assertEqual(result.status,"ok")
            dm = result.delta_br
            self.assertAlmostEqual(float((dm.square()*m.cell_area).sum()/(4*math.pi)),.01)
            self.assertAlmostEqual(float((dm*m.cell_area).sum()),0.)
            g = model.sensitivity("open_flux",wrt="magnetogram").magnetogram
            self.assertLess(abs(float((dm*g).sum()/g.norm())),1.e-10)
        grad = model.sensitivity("open_flux",wrt="harmonics",lmax=6)
        self.assertEqual(len(grad.harmonics),48)
        value = lambda amp: pt.Model(m.add_harmonic(2,0,amplitude=amp),nr=20).open_flux()
        torch.testing.assert_close((value(1.e-6)-value(-1.e-6))/2.e-6,
                                   grad.harmonics["C2_0"],rtol=1.e-5,atol=1.e-8)

    @unittest.skipUnless(find_spec('numba') and find_spec('contourpy'),"install [trace]")
    def test_linear_tracing(self):
        sol = pt.Model(self.mag,nr=40).solve()
        h = sol.coronal_holes()
        self.assertTrue(h.valid.all())
        frac = float((self.mag.cell_area.numpy()*h.open).sum()/(4*math.pi))
        expected = 1-math.sqrt(1-3*2.5**2/(1+2*2.5**3))
        self.assertLess(abs(frac-expected),.055)
        self.assertEqual(h.latitude_grid,"linear")
        lines=sol.trace(seeds=[[1,75,30],[1,5,85],[1,-75,33]])
        np.testing.assert_array_equal(lines.is_open,[True,False,True])
        np.testing.assert_allclose(sol.neutral_line()[0].latitude,0,atol=1.e-9)

    @unittest.skipUnless(find_spec('astropy'),"install [io]")
    def test_fits(self):
        from astropy.io import fits
        a = np.arange(2*8*16,dtype='f4').reshape(2,8,16)
        meta=dict(MODEL="ADAPT",MAPPARAM="mag",LATTYPE=0,LNGTYPE=0,NREAL=2,
                  CTYPE1="Long",CTYPE2="Lat",CUNIT1="deg",CUNIT2="deg",BUNIT="GAUSS",
                  CDELT1=22.5,CDELT2=22.5,CRVAL1=180.,CRVAL2=0.,CRPIX1=8.5,CRPIX2=4.5,
                  FLUXSCAL=1.8,MISSING=-9999.,MAPTIME='2026-07-31T02:00:00')
        with TemporaryDirectory() as d:
            p=Path(d)/'adapt.fts.gz'
            out=Path(d)/'round.fits'
            def save(**changes):
                fits.HDUList([fits.PrimaryHDU(a,fits.Header(dict(meta,**changes))),
                              fits.ImageHDU(a.std(0),name='STDDEV')]).writeto(p,overwrite=True)
            save()
            for bad in (None,-1,2,True,.3):
                with self.assertRaises(ValueError):
                    pt.read(p,realization=bad)
            mag=pt.read(p,realization=1)
            np.testing.assert_array_equal(mag.br.numpy(),a[1])
            self.assertEqual(mag.lon0,0.)
            self.assertEqual(mag.meta["REALIZATION"],1)
            pfss,br=pt.PFSS.from_fits(p,nr=8,realization=1)
            torch.testing.assert_close(pt.Model(mag,nr=8).solve().source_surface_br,
                                       pfss.source_surface(br))
            mag.write(out)
            restored=pt.read(out)
            self.assertEqual(restored.latitude_grid,'linear')
            torch.testing.assert_close(restored.br,mag.br)
            self.assertEqual(fits.getheader(out)['CTYPE2'],'CRLT-CAR')
            save(CDELT2=-22.5)
            np.testing.assert_array_equal(pt.read(p,realization=0).br.numpy(),a[0,::-1])
            for bad in [dict(NREAL=3),dict(LATTYPE=1),dict(LNGTYPE=1),dict(CDELT2=10),
                        dict(MISSING=15.),dict(CROTA2=10),dict(MAPPARAM="other")]:
                save(**bad)
                with self.assertRaises(ValueError):
                    pt.read(p,realization=0)
