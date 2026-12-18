import math
import unittest

import torch

from pfss_torch import MagnetogramControls
from pfss_torch.streamers import (
    StreamerTopology, StreamerSightlines, reversal_geometry, reversal_weight,
    streamer_factor,
)


class StreamerTests(unittest.TestCase):
    def setUp(self):
        self.dtype = torch.float64
        self.ctrl = MagnetogramControls(24, 12, lmax=3)
        self.m = self.ctrl.mode('C1_0') + .33*self.ctrl.mode('S2_1')
        self.sim = StreamerTopology(24, 12, 8)

    def test_equatorial_reversal(self):
        # Axial dipole with an analytic Br sign reversal at the equator.
        s = torch.linspace(-1, 1, 181, dtype=self.dtype)
        geom = reversal_geometry(s[None,:,None].expand(2,181,5))
        lat = torch.deg2rad(s.new_tensor([[0.,2.5,10.]]))
        r = torch.full_like(lat, 1.7)
        w = reversal_weight(geom, r, lat.sin(), r*0, 1., 2.5)
        self.assertGreater(w[0,0], .9)
        self.assertAlmostEqual((w[0,1]/w[0,0]).item(), .63, delta=.02)
        self.assertLess(w[0,2], .002)
        zero = reversal_geometry(torch.zeros_like(s[None,:,None].expand(2,181,5)))
        torch.testing.assert_close(reversal_weight(zero,r,lat.sin(),r*0,1.,2.5),r*0)

    def test_symmetry_bounds_and_exterior(self):
        self.assertFalse(list(self.sim.parameters()))
        a,b = self.sim(self.m,1.,2.5),self.sim(-self.m,1.,2.5)
        r = torch.tensor([[2.5,4.,20.]], dtype=self.dtype)
        phi = r.new_tensor([[0.,2*math.pi,-2*math.pi]])
        w = reversal_weight(a[2],r,r*0,phi,1.,2.5)
        torch.testing.assert_close(w,reversal_weight(b[2],r,r*0,phi,1.,2.5))
        torch.testing.assert_close(w,w[:,:1].expand_as(w))
        z = torch.zeros_like(r)
        torch.testing.assert_close(streamer_factor(z,z,z,r,2.5),z+.22)
        torch.testing.assert_close(streamer_factor(z+1,z+1,z+1,r,2.5),z+4.67)

    def test_brightness_gradients(self):
        foot = torch.tensor([[1.43,.38,0.],[-.36,1.54,0.],[1.55,-.95,0.]],dtype=self.dtype)
        look = torch.zeros_like(foot)
        look[:,2] = 1.
        for pol in (False, True):
            los = StreamerSightlines(foot,look,pol,16,8)
            self.assertFalse(list(los.parameters()))
            def fn(x):
                field = self.m+x[0]*self.ctrl.mode('C1_1')+x[1]*self.ctrl.mode('S3_2')
                maps = self.sim(field,x[2],x[3])
                return los(maps,x[2],x[3]).log()
            x = torch.tensor([.19,-.073,1.11,2.56],dtype=self.dtype,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(fn,(x,),eps=1e-6,atol=2.e-5,rtol=1.e-3))
