import unittest
import math
import torch
from pfss_torch.shaped import (ShapedTopology, ShapedSightlines, Ellipsoid,
                               directions, ShapedPFSS)
from pfss_torch.transport import TransportTopology,TransportSightlines

class SourceSurfaceTest(unittest.TestCase):
    def setUp(self):
        self.spec=(48,24,16)
        self.ri=torch.tensor(1.08,dtype=torch.float64)
        self.ro=self.ri.new_tensor(2.56)
        self.zero=self.ri.new_zeros(8)
        self.q=self.ri.new_tensor([.55,-.23,.25,-.44,.26,.21,.13,.24])
        self.cells=directions(24,48,self.ri)
        x,y,z=self.cells.unbind(-1)
        self.m=1.4*x+.8*z+.9*x*y-.4*z*y
        self.foot=self.ri.new_tensor([[1.4,0,0],[0,1.8,0],[0,2.7,0],[0,3.2,0]])
        self.look=self.ri.new_tensor([[0,0,1.]]).expand_as(self.foot)

    def test_spherical(self):
        a=ShapedTopology(*self.spec,degree=8)
        b=TransportTopology(*self.spec)
        f,br,s=a.shaped(self.m,self.ri,self.ro,self.zero)
        g=b.solver(self.m,self.ro,rin=self.ri)
        # The original node output extrapolates the final transverse components
        # from a ghost layer. Here they are prescribed by the surface normal.
        torch.testing.assert_close(f.vectors[:-1],g.vectors[:-1],atol=1.e-11,rtol=1.e-9)
        torch.testing.assert_close(f.Br,g.Br,atol=1.e-11,rtol=1.e-9)
        torch.testing.assert_close(f.vectors[-1,...,1:],torch.zeros_like(f.vectors[-1,...,1:]))
        torch.testing.assert_close(br,b.solver.source_surface(self.m,self.ro,rin=self.ri))
        for pol in [False,True]:
            ref=TransportSightlines(self.foot,self.look,polarized=pol)
            test=ShapedSightlines(self.foot,self.look,polarized=pol)
            p=test(a(self.m,self.ri,self.ro,self.zero),self.ri,self.ro)
            r=ref(b(self.m,self.ri,self.ro),self.ri,self.ro)
            torch.testing.assert_close(p,r,rtol=1.e-8,atol=1.e-20)

    def test_boundary_and_chord(self):
        a=ShapedPFSS(*self.spec,degree=8)
        f,br,s=a(self.m,self.ri,self.ro,self.q)
        g,_,_=a(self.m,self.ri,self.ro,self.zero)
        torch.testing.assert_close(f.Br[0],g.Br[0])
        self.assertGreater(float((f.Br[9]-g.Br[9]).norm()),.001)
        torch.testing.assert_close(f.vectors[-1],f.Br[-1,...,None]*a.normal(s))
        torch.testing.assert_close(f.radii[-1],s.radius(a.edges))
        torch.testing.assert_close(f.vectors[:,:,0],f.vectors[:,:,-1],rtol=1e-7,atol=1e-9)
        lo,hi=s.roots(self.foot,self.look)
        self.assertTrue(bool((lo[:2]<0).all() and (hi[:2]>0).all()))
        self.assertTrue(bool((lo[3:]==hi[3:]).all()))
        for root in [lo,hi]:
            x=(self.foot+root[:,None]*self.look)[:2]
            torch.testing.assert_close((x@s.A*x).sum(-1)+2*s.c*(x@s.d),s.c.square().expand(2))
        # Check interior response at a fixed physical radius, independent of remapping.
        self.assertGreater(float((f.Btheta[0]-g.Btheta[0]).norm()),1.e-6)

    def test_bounds(self):
        for v in torch.linspace(1.5,3.5,17,dtype=self.ri.dtype):
            for q in [self.q,self.q*100,-self.q*100,self.zero]:
                s=Ellipsoid(v,q,self.cells)
                r=s.radius(self.cells)
                torch.testing.assert_close(r.mean(),v)
                self.assertTrue(bool((r>=1.5-1.e-12).all() and (r<=3.5+1.e-12).all()))

    def test_derivatives(self):
        model=ShapedTopology(*self.spec,degree=8)
        stage=ShapedSightlines(self.foot,self.look,n=32,no=16)
        def fun(x):
            state=model(self.m+x[0]*self.cells[...,0],x[1],x[2],x[3:])
            return stage(state,x[1],x[2]).log()
        x=torch.cat((self.ri.new_tensor([.07,1.08,2.56]),self.q)).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(fun,(x,),eps=1.e-6,atol=2.e-5,rtol=1.e-3))
