import unittest
import torch
from pfss_torch.scattering import column, density
from pfss_torch.structured import nodes, features, electron_density, synthesize


class StructuredTests(unittest.TestCase):
    def setUp(self):
        self.b = torch.tensor([1.25, 1.6, 2.2], dtype=torch.float64)
        z, ds = nodes(self.b)
        self.r = torch.hypot(self.b[:, None], z)
        self.base = ds * density(self.r)
        self.f = features(self.r, z/self.r, (z > 0).double(),
                          torch.exp(-z**2), 1/self.r)

    def test_radial_limit(self):
        _, inner, outer = column(self.b, 2.5)
        zero = self.b.new_zeros(6)
        intensity, w = synthesize(self.base, self.f, zero)
        torch.testing.assert_close(intensity, inner.sum(-1) + outer, rtol=1e-12, atol=0.)
        torch.testing.assert_close(w[:, :64]*intensity[:, None], inner, rtol=1e-12, atol=0.)
        torch.testing.assert_close(electron_density(self.r, self.f, zero), density(self.r))
        self.assertRaises(ValueError, nodes, self.b * 2)

    def test_near_far_and_gain(self):
        p = self.b.new_tensor([0., 0., 1., 0., 0., 0.])
        flux, w = synthesize(self.base, self.f, p)
        self.assertTrue((w[:, 32:64].sum(1) > w[:, :32].sum(1)).all())
        self.assertTrue((w > 0).all())
        torch.testing.assert_close(w.sum(1), torch.ones_like(self.b))
        p[0] = torch.log(self.b.new_tensor(2.))
        scaled, other = synthesize(self.base, self.f, p)
        torch.testing.assert_close(scaled, 2*flux)
        torch.testing.assert_close(w, other)

    def test_derivative(self):
        def forward(p):
            flux, w = synthesize(self.base, self.f, p)
            return flux.log(), w[..., :32].sum(-1)
        p = self.b.new_tensor([-.4, .1, .6, .8, .2, -.1], requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(forward, (p,)))
