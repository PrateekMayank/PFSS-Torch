import math
import torch
import unittest
from pfss_torch import MagnetogramControls, PFSS
from pfss_torch.white_light import physical_field, SoftTopology, Sightlines, multiplier, sample

class WhiteLightTests(unittest.TestCase):
    def setUp(self):
        self.t=torch.float64
        self.ctrl=MagnetogramControls(24,12,lmax=3)
        self.m=self.ctrl.mode('C1_0')+.35*self.ctrl.mode('C2_1')+.12*self.ctrl.mode('S3_3')
        self.sim=SoftTopology(24,12,8)

    def test_scaling(self):
        ri=torch.tensor(1.12,dtype=self.t,requires_grad=True)
        ro=torch.tensor(2.68,dtype=self.t,requires_grad=True)
        f=physical_field(self.sim.solver,self.m,ri,ro)
        torch.testing.assert_close(f.radii[0],ri)
        torch.testing.assert_close(f.radii[-1],ro)
        torch.testing.assert_close(f.vectors,self.sim.solver(self.m,ro/ri).vectors)
        self.assertTrue(torch.isfinite(torch.stack(torch.autograd.grad(f.Br.square().sum(),(ri,ro)))).all())

    def test_both_cameras(self):
        xy=torch.tensor([[1.43,.38],[-.36,1.54],[1.55,-.95]],dtype=self.t)
        foot=torch.cat([xy,torch.zeros_like(xy[:,:1])],1)
        look=foot*0;look[:,2]=1
        for polarized in [False,True]:
            los=Sightlines(foot,look,polarized,12,4)
            def fn(x):
                m=self.m+x[0]*self.ctrl.mode('C1_1')+x[1]*self.ctrl.mode('S3_2')
                maps=self.sim(m,x[2],x[3])
                return los(maps,x[2],x[3]).log()
            x=torch.tensor([.19,-.073,1.11,2.56],dtype=self.t,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(fn,(x,),eps=1e-6,atol=2.e-5,rtol=1.e-3))
            with self.assertRaises(ValueError):
                los(self.sim(self.m,1.,2.5),1.6,2.5)

    def test_symmetry(self):
        m=self.sim(self.m,1.,2.5)
        rev=self.sim(-self.m,1.,2.5)
        for a,b in zip(m,rev):
            self.assertTrue((a>=0).all() and (a<=1).all())
            torch.testing.assert_close(a,b)
        self.assertFalse(list(self.sim.parameters()))
        r=torch.tensor([[1.6,1.6]],dtype=self.t)
        phi=torch.tensor([[0.,2*math.pi]],dtype=self.t)
        c,s=sample(m,r,r*0,phi,1.,2.5)
        torch.testing.assert_close(c[:,0],c[:,1])
        torch.testing.assert_close(s[:,0],s[:,1])
        torch.testing.assert_close(multiplier(c,s,r,2.5),.5+1.5*(.6*c+.4*s))

    def test_physical_radii_api(self):
        ri=torch.tensor(1.13,dtype=self.t,requires_grad=True)
        ro=torch.tensor(2.57,dtype=self.t,requires_grad=True)
        f=self.sim.solver
        pts=torch.tensor([[1.31,.21,.9],[1.68,-.43,1.1]],dtype=self.t)
        relative=pts.clone()
        relative[:,0]=pts[:,0]/ri
        torch.testing.assert_close(f.sample(self.m,pts,ro,rin=ri),f.sample(self.m,relative,ro/ri))
        a=f.shells(self.m,pts[:,0],ro,rin=ri)
        torch.testing.assert_close(a.vectors,f.shells(self.m,relative[:,0],ro/ri).vectors)
        torch.testing.assert_close(a.radii,pts[:,0])
        torch.testing.assert_close(f.faces(self.m,ro,rin=ri),f.faces(self.m,ro/ri))
        torch.testing.assert_close(f.source_surface(self.m,ro,rin=ri),f.source_surface(self.m,ro/ri))
        torch.testing.assert_close(f.unsigned_open_flux(self.m,ro,rin=ri),f.unsigned_open_flux(self.m,ro/ri)*ri**2)
        with self.assertRaises(ValueError):f(self.m,1.11,rin=1.12)
