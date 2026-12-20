"""Independent metrics, analytic convergence, and native-grid derivative checks."""
import math
import unittest

import torch
from pfss_torch import PFSS, MagnetogramControls, ShapedPFSS, ShapedTopology, ShapedSightlines
from analytic_fields import harmonic, physics

close = torch.testing.assert_close
opts = dict(latitude_grid="linear")


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.s = PFSS(32,16,12,chunk_size=4,**opts)
        self.x = torch.randn(16,32,dtype=torch.float64,generator=torch.Generator().manual_seed(25))

    def test_geometry(self):
        s = self.s
        self.assertAlmostEqual(float(s.cell_area.sum()*32),4*math.pi)
        close(s.s_centers.asin().rad2deg(),torch.linspace(-84.375,84.375,16,dtype=self.x.dtype))
        close(s.q[1].T @ (s.cell_area*s.q[1]),torch.eye(16,dtype=self.x.dtype))
        with self.assertRaises(ValueError):
            PFSS(32,16,12,latitude_grid="car")
        self.assertFalse(torch.equal(s.s_edges,PFSS(32,16,12).s_edges))

    def test_flux_and_curl(self):
        s,x = self.s,self.x
        br,bt,bp = s.faces(x)
        close(br[0], x-(x*s.cell_area).sum()/(4*math.pi))
        close(br[-1],s.source_surface(x))
        self.assertLess(max(physics((br,bt,bp),2.5,**opts).values()),1.e-10)
        close(s.source_surface(x+1),s.source_surface(x))
        close(s.unsigned_open_flux(torch.stack([x,-x])),s.unsigned_open_flux(x).expand(2))
        close(s(x,indices=[4,12,1]).vectors,s(x).vectors[[4,12,1]])

    def test_convergence(self):
        for l in (1,2,3):
            previous = math.inf
            for n in (12,24,48):
                m,y,_ = harmonic(l,n,n,2.5,.4,**opts)
                s = PFSS(2*n,n,n,**opts)
                error = (s(m).vectors-y).norm()/y.norm()
                self.assertLess(error,previous*.75)
                previous = error

    def test_controls(self):
        c = MagnetogramControls(32,16,lmax=6,**opts)
        a = self.s.cell_area
        self.assertEqual(len(c.names),48)
        close((c.basis*a).sum((-2,-1)),self.x.new_zeros(48))
        close((c.basis.square()*a).sum((-2,-1)),self.x.new_full((48,),4*math.pi))
        close(c.dipole_components(c.dipole(2.)),self.x.new_tensor([0,0,2.]))
        addition = c.bipole(2.,lon_deg=35.,lat_deg=65.,width_deg=8.)
        self.assertLess(abs(float((addition*a).sum())),1.e-12)
        resp = c.responses(self.s,self.x,radii=[1.5],modes=['C1_0'])
        close(resp.unsigned_open_flux({'C1_0':.02}),
              self.s.unsigned_open_flux(c(self.x,coefficients={'C1_0':.02})))

    def test_float32_polar_rows(self):
        s = PFSS(180,90,8,dtype=torch.float32,**opts)
        x = s.s_centers[:,None].expand(-1,180)
        br,_,_ = s.faces(x)
        close(br[0], x, rtol=0., atol=.001)
        close(br[-1], s.source_surface(x), rtol=0., atol=.0001)

    def test_sampling_and_gradients(self):
        s,x = self.s,self.x
        j,i,k=13,8,6
        point = x.new_tensor([[2.5**(k/s.nr),s.s_edges[j],i*2*math.pi/s.nlon]])
        close(s.sample(x,point)[0],s(x).vectors[k,j,i])
        p=x.new_tensor([.12,1.07,2.5],requires_grad=True)
        def objective(p):
            m=x+p[0]*s.s_centers[:,None]
            return torch.cat([s.sample(m,point,p[2],rin=p[1])[0],
                              s.unsigned_open_flux(m,p[2],rin=p[1]).view(1)])
        self.assertTrue(torch.autograd.gradcheck(objective,(p,)))

    def test_shaped_and_brightness(self):
        s,x=self.s,self.x
        ri,ro=x.new_tensor([1.05,2.45])
        zero=x.new_zeros(8)
        model=ShapedPFSS(32,16,12,degree=4,**opts)
        field,br,_=model(x,ri,ro,zero)
        close(br,s.source_surface(x,ro,rin=ri))
        close(field.vectors[:-1],s(x,ro,rin=ri).vectors[:-1])
        t=ShapedTopology(32,16,12,degree=4,**opts)
        los=ShapedSightlines(x.new_tensor([[1.5,.23,0],[2.8,.32,0]]),
                             x.new_tensor([[0.,0.,1.],[0.,0.,1.]]),n=8,no=5,**opts)
        p=x.new_tensor([.1,.04,.21],requires_grad=True)
        def objective(p):
            maps=t(x+p[0]*s.s_centers[:,None],ri+p[1],ro,p[2]*torch.ones_like(zero))
            return los(maps,ri+p[1],ro).log()
        self.assertTrue(torch.autograd.gradcheck(objective,(p,),eps=1.e-6,atol=1.e-5,rtol=1.e-4))
