import unittest
import math
import torch
from pfss_torch import MagnetogramControls
from pfss_torch.structured import nodes
from pfss_torch.transport import (
    TransportTopology,TransportSightlines,flux_expansion,sheet_ridges,transport_samples
)


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.sim=TransportTopology(24,12,8)
        self.ctrl=MagnetogramControls(24,12,lmax=3)
        self.m=self.ctrl.mode('C1_0')+.35*self.ctrl.mode('S2_1')
        self.foot=torch.tensor([[1.43,.38,0.],[-.36,1.54,0.],[2.65,-.32,0.]],dtype=torch.float64)
        self.look=torch.zeros_like(self.foot)
        self.look[:,2]=1

    def test_radial_transport(self):
        lr=torch.tensor(2.5,dtype=torch.float64).log()
        g=lr.new_zeros((9,13,25,3))
        g[...,0]=(-2*torch.linspace(0,1,9,dtype=lr.dtype)*lr).exp()[:,None,None]
        vol=self.sim.transport(g,lr)
        # A constant footpoint loading propagates unchanged, with f=1.
        torch.testing.assert_close(vol[4],torch.ones_like(vol[4]))
        torch.testing.assert_close(vol[5],torch.full_like(vol[5],.2))
        torch.testing.assert_close(vol[:2].sum(0),torch.ones_like(vol[4]))
        f=flux_expansion(lr*0,torch.exp(-2*lr),lr)
        torch.testing.assert_close(f,torch.ones_like(f))
        # Varying flux stays on the same radial rays.
        g[...,0]*=1+.3*torch.cos(torch.linspace(0,2*math.pi,25,dtype=g.dtype))
        vol=self.sim.transport(g,lr)
        self.assertGreater(vol[4].std(),.01)
        torch.testing.assert_close(vol[4,0],vol[4,-1],atol=1e-6,rtol=1e-6)

    def test_distinct_sheets(self):
        x=torch.linspace(-1.,1.,101,dtype=torch.float64)
        reach=torch.sigmoid(torch.stack([x+.5,.5-x])*12)
        ridges=sheet_ridges(reach,(12*reach*(1-reach))**2)
        self.assertEqual(ridges.argmax(1).tolist(),[25,75])
        self.assertLess(ridges[:,50].sum(),1.e-8)
        self.assertTrue((sheet_ridges(reach,reach*0)==0).all())

    def test_polarity_and_periodicity(self):
        m=self.sim(self.m,1.,2.5)
        n=self.sim(-self.m,1.,2.5)
        torch.testing.assert_close(m[0][:2],n[0][:2].flip(0))
        torch.testing.assert_close(m[0][4:],n[0][4:])
        r=self.foot.new_tensor([[1.6,1.6]])
        values=transport_samples(m[0],r,r*0,r.new_tensor([[0.,2*math.pi]]),1.,2.5)
        torch.testing.assert_close(values[:,:,0],values[:,:,1])
        cam=TransportSightlines(self.foot,self.look)
        torch.testing.assert_close(cam(m,1.,2.5).log(),cam(n,1.,2.5).log())
        self.assertFalse(list(self.sim.parameters())+list(cam.parameters()))

    def test_exterior(self):
        radius=torch.tensor(2.5,dtype=torch.float64,requires_grad=True)
        b=radius.new_tensor([2.,2.5,2.6])
        d,w=nodes(b,16,12,radius,allow_exterior=True)
        self.assertTrue((w[1:,:16]==0).all())
        self.assertTrue((w[:,16:]>0).all())
        self.assertTrue(torch.isfinite(torch.autograd.grad(w.sum(),radius)[0]))

    def test_both_cameras(self):
        for polarized in (False,True):
            camera=TransportSightlines(self.foot,self.look,polarized,16,8)
            def fn(x):
                m=self.m+x[0]*self.ctrl.mode('C1_1')+x[1]*self.ctrl.mode('S3_2')
                return camera(self.sim(m,x[2],x[3]),x[2],x[3]).log()
            x=self.foot.new_tensor([.19,-.073,1.11,2.56],requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(fn,(x,),eps=1e-6,atol=2.e-5,rtol=1.e-3))
