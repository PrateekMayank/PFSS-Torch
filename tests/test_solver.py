from pathlib import Path
import math
import unittest

import numpy as np
import torch
from pfss_torch import PFSS
from analytic_fields import harmonic, physics

close = torch.testing.assert_close


class TestSolver(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.s = PFSS(24, 12, 9, chunk_size=3)
        with np.load(Path(__file__).with_name("pfsspy_1_2_0.npz")) as data:
            self.ref = {k: torch.tensor(v) for k, v in data.items()}
        self.x, self.r = self.ref["m"], torch.tensor(2.35,dtype=torch.float64)

    def test_upstream(self):
        x, r = self.x, self.r
        close(self.s(x,r).vectors, self.ref["bg"], atol=1e-11, rtol=1e-10)
        for output, name in zip(self.s.faces(x,r), ("br","bt","bp")):
            close(output, self.ref[name], atol=1e-11, rtol=1e-10)
        close(self.s.source_surface(x,r),self.ref["br"][-1])
        close(self.s(x,r,indices=[9,2,2,0]).vectors,self.ref["bg"][[9,2,2,0]])

    def test_chunks(self):
        for chunk in [1,2,4,8,9,10,12]:
            s = PFSS(24,12,9,chunk_size=chunk)
            close(s(self.x,self.r).vectors,self.ref["bg"])
            close(s.faces(self.x,self.r)[0], self.ref["br"])

    def test_physics(self):
        self.assertLess(max(physics(self.s.faces(self.x),2.5).values()),1e-11)
        close(self.s(self.x).vectors[:,:,0], self.s(self.x).vectors[:,:,-1])
        close(self.s(self.x+8).vectors,self.s(self.x).vectors)

    def test_convergence(self):
        for l in (1,2,3):
            errors = []
            for n in (12,24):
                m, y, flux = harmonic(l,n,n,2.5,0.4)
                s = PFSS(2*n,n,n)
                errors.append(((s(m).vectors-y).norm()/y.norm(),abs(s.unsigned_open_flux(m)/flux-1)))
            self.assertTrue(all(b < a for a,b in zip(*errors)))

    def test_adjoint_and_radius(self):
        x,r = self.x,self.r
        d,dr = torch.randn_like(x), torch.tensor(.2,dtype=x.dtype)
        f = lambda a,b: self.s(a,b).vectors
        y,jd = torch.func.jvp(f,(x,r),(d,dr))
        w = torch.randn_like(y)
        _,vjp = torch.func.vjp(f,x,r)
        gx,gr = vjp(w)
        close((jd*w).sum(),(gx*d).sum()+gr*dr,atol=1e-10,rtol=1e-10)
        eps = 1.e-5
        fd = (f(x+eps*d,r+eps*dr)-f(x-eps*d,r-eps*dr))/(2*eps)
        close(jd,fd,rtol=1.e-6,atol=1.e-8)
        close(torch.func.jvp(lambda a:f(a,r),(x,),(d,))[1],f(d,r))

    def test_balanced_patch(self):
        patch = torch.zeros_like(self.x)
        patch[2,1],patch[2,-2] = 1.,-1.
        f = self.s.source_surface
        close(f(self.x+patch)-f(self.x),f(patch))
        flux_grad = torch.func.grad(self.s.unsigned_open_flux)(self.x)
        close(flux_grad.sum(),self.x.new_tensor(0.))
        close((flux_grad*self.x).sum(), self.s.unsigned_open_flux(self.x))

    def test_direction(self):
        f = lambda a: self.s(a).unit_vector()[0]
        v = torch.randn_like(self.x)
        u,du = torch.func.jvp(f,(self.x,),(v,))
        b,db = self.s(self.x).vectors,self.s(v).vectors
        close(du,(db-u*(u*db).sum(-1,keepdim=True))/b.norm(dim=-1,keepdim=True))
        close(f(self.x),f(self.x*3.0))
        z = torch.zeros_like(self.x,requires_grad=True)
        u,valid = self.s(z).unit_vector(1.e-7)
        self.assertFalse(valid.any())
        close(torch.autograd.grad(u.sum(),z)[0],torch.zeros_like(z))

    def test_shells_and_points(self):
        x,r = self.x,self.r
        g = self.s(x,r)
        close(self.s.shells(x,g.radii[[1,5,7]],r).vectors,g.vectors[[1,5,7]])
        pts = [[float(g.radii[1]), 0., math.pi/2], [1.0,0.,-math.pi/2]]
        close(self.s.sample(x,pts,r),g.vectors[[1,0],[6,6],[6,18]])
        for f in [lambda a:self.s.shells(x,[1.24,1.7],a).vectors,
                  lambda a:self.s.sample(x,[[1.24,.2,.37],[1.7,-.32,6.27]],a)]:
            eps = 1.e-5
            fd = (f(r+eps)-f(r-eps))/(2*eps)
            close(torch.func.jvp(f,(r,),(torch.ones_like(r),))[1],fd,atol=1e-8,rtol=1e-6)

    def test_batch(self):
        x = torch.stack((self.x,self.x.roll(3,1)))
        r = x.new_tensor([1.8,2.7]).requires_grad_()
        for f in (self.s.source_surface,self.s.unsigned_open_flux,lambda a,b:self.s(a,b).vectors):
            y = f(x,r)
            ref = torch.stack([f(a,b) for a,b in zip(x,r)])
            close(y,ref)
            close(torch.autograd.grad(y.square().sum(),r)[0],
                  torch.autograd.grad(ref.square().sum(),r)[0])

    def test_float32(self):
        s = PFSS(24,12,9,dtype=torch.float32)
        close(s.source_surface(self.x).double(),self.s.source_surface(self.x),atol=1.e-6,rtol=1.e-4)

    def test_block_gradients(self):
        for m, rss in [(self.x,self.r), (torch.stack([self.x,self.x*2]), self.x.new_tensor([1.9,2.3]))]:
            x, r = m.clone().requires_grad_(), rss.clone().requires_grad_()
            def objective(field, index):
                factor = torch.arange(index, index+field.radii.shape[-1], dtype=x.dtype)+1
                return (field.vectors.square().sum((-3,-2,-1))*field.radii*factor).sum()
            value = objective(self.s(x,r),0)
            expected = torch.autograd.grad(value,(x,r))
            actual = self.s.block_value_and_grad(x,r,objective)
            close(actual,(value,*expected),rtol=1.e-10,atol=1.e-10)
            self.assertIsNone(x.grad)
            self.assertIsNone(r.grad)

    def test_invalid(self):
        for data,r in [(self.x,1.),(self.x,float("inf")),(self.x*float("nan"),2.),(self.x.T,2.)]:
            with self.assertRaises(ValueError):
                self.s(data,r)
        with self.assertRaises(ValueError):
            self.s.shells(self.x,[2.6])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        s = PFSS(24,12,9,device="cuda")
        close(s(self.x).vectors.cpu(),self.s(self.x).vectors)
        close(torch.func.grad(s.unsigned_open_flux)(self.x),
              torch.func.grad(self.s.unsigned_open_flux)(self.x))


if __name__ == "__main__":
    unittest.main()
