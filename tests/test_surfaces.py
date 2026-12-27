import math
import unittest
from importlib.util import find_spec
import torch
import pfss_torch as pf


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(32, dtype=torch.float64) * (2*math.pi/32)
        self.options = dict(nr=18, degree=6)

    def mag(self, grid="equal_area"):
        z = (torch.arange(16, dtype=torch.float64) + .5)[:, None]/8 - 1
        if grid == "linear":
            z = (z*math.pi/2).sin()
        br = z + .35*(1-z.square()).sqrt()*self.x.cos()
        return pf.Magnetogram.from_array(br, unit="G", lon0=17, latitude_grid=grid)

    def test_spherical_limit(self):
        for grid in ("equal_area", "linear"):
            mag = self.mag(grid)
            ref = pf.Model(mag, rss=2.5, nr=18)
            for s in (pf.solve_spheroid(mag, equatorial=2.5, polar=2.5, **self.options),
                      pf.solve_harmonic(mag, mean_radius=2.5, coefficients=[0]*24, **self.options)):
                torch.testing.assert_close(s.br, ref.solve().source_surface_br)
                torch.testing.assert_close(s.bn, s.br)
                torch.testing.assert_close(s.open_flux(), ref.open_flux())
                self.assertAlmostEqual(s.solid_angle.sum().item(), 4*math.pi)

    def test_means_normals_and_inner_boundary(self):
        for grid in ("equal_area", "linear"):
            mag = self.mag(grid)
            ref = pf.solve_spheroid(mag, equatorial=2.5, polar=2.5, **self.options)
            for e, p in ((3., 2.), (2., 3.)):
                s = pf.solve_spheroid(mag, equatorial=e, polar=p, **self.options)
                self.assertAlmostEqual(s.field.radii[-1, 0, 0].item(), p)
                self.assertAlmostEqual(s.field.radii[-1, 8, 0].item(), e)
                torch.testing.assert_close(ref.field.Br[0], s.field.Br[0])
                self.assertAlmostEqual((s.radius*s.solid_angle).sum().item()/(4*math.pi),
                                       s.matched_model().rss.item())
                z = torch.tensor(mag.latitude).deg2rad().sin()[:, None]
                inv_mu = s.radius.square()*((1-z*z)/e**4 + z*z/p**4).sqrt()
                torch.testing.assert_close(s.bn, s.br*inv_mu)
                torch.testing.assert_close(s.flux_density, s.bn.abs()*inv_mu*(s.radius*6.957e10)**2)

    def test_gradients(self):
        for grid in ("equal_area", "linear"):
            mag = self.mag(grid)
            for count in (2, 3, 8, 15, 24):
                x = torch.linspace(.01, .04, count, dtype=torch.float64)
                if count == 2:
                    x += 2.4
                x.requires_grad_()
                def loss(t):
                    if count == 2:
                        s = pf.solve_spheroid(mag, equatorial=t[0], polar=t[1], **self.options)
                    else:
                        s = pf.solve_harmonic(mag, mean_radius=2.5, coefficients=t, **self.options)
                        self.assertAlmostEqual(float((s.radius*s.solid_angle).sum()/(4*math.pi)), 2.5)
                    return s.open_flux()/1.e22
                grad, = torch.autograd.grad(loss(x), x)
                v = torch.arange(count, dtype=x.dtype).cos()
                step = 1.e-6*v
                torch.testing.assert_close(grad@v, (loss(x+step)-loss(x-step))/2.e-6,
                                           atol=2.e-8, rtol=1.e-5)

    def test_invalid(self):
        mag = self.mag()
        for p in (1, -1, [2], float("nan")):
            with self.assertRaises(ValueError):
                pf.solve_spheroid(mag, equatorial=3, polar=p, **self.options)
        for c in ([0]*4, [0]*25, [0, 8, 0], [0, float("inf"), 0]):
            with self.assertRaises(ValueError):
                pf.solve_harmonic(mag, mean_radius=2.5, coefficients=c, **self.options)

    @unittest.skipUnless(find_spec("numba"), "trace extra")
    def test_paths(self):
        for grid in ("equal_area", "linear"):
            mag = self.mag(grid)
            for s in (pf.solve_spheroid(mag, equatorial=3, polar=2, **self.options),
                      pf.solve_harmonic(mag, mean_radius=2.5, coefficients=[0,.12,0], **self.options)):
                with self.assertRaises(ValueError):
                    s.trace([[3.1, 90, 0]])
                lines = s.trace([[1.1, 85, 20], [1.1, -85, 20]])
                self.assertEqual(list(lines.status), ["open", "open"])
                for path in lines.paths:
                    r, lat, lon = map(float, max(path[[0,-1]], key=lambda v: v[0]))
                    z = math.sin(math.radians(lat))
                    expected = ((1-z*z)/9+z*z/4)**(-.5) if s.mean_radius.item()!=2.5 else 2.5+.12*math.sqrt(3/(4*math.pi))*z
                    self.assertAlmostEqual(r, expected, places=8)
                holes = s.coronal_holes()
                self.assertTrue(holes.open.any())
                self.assertTrue((holes.valid & ~holes.open).any())
                self.assertFalse(s.coronal_holes(max_steps=1).open.any())
