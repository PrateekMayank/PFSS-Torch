import unittest
import torch
from pfss_torch.scattering import (column,thomson,density,axial,integrate,
                                   orientation_error,axis_loss,SIGMA_T)


class ScatteringTests(unittest.TestCase):
    def test_point_limit(self):
        c=torch.linspace(-1,1,21,dtype=torch.float64)
        r=torch.ones_like(c)*1.e4
        expected=(3/16)*(1+c*c)
        torch.testing.assert_close(thomson(r,c)*r*r/SIGMA_T,expected,rtol=1.e-7,atol=0.)

    def test_uniform_disk(self):
        # Closed form of the integral in incident ray direction cosine for u=0.
        r=torch.tensor([1.15,1.6,2.5,3.5],dtype=torch.float64)
        c=torch.tensor([.3,.4,.98,-.4],dtype=torch.float64)
        h=(1-1/r**2).sqrt()
        ref=(3/8)*((1.5-.5*c*c)*(1-h)+(1.5*c*c-.5)*(1-h**3)/3)
        torch.testing.assert_close(thomson(r,c,u=0.,order=28)/SIGMA_T,ref,rtol=1.e-11,atol=0.)

    def test_separation(self):
        b=torch.tensor([1.25,1.6,2.2],dtype=torch.float64)
        x,y,z=column(b,2.5)
        torch.testing.assert_close(x,-x.flip(-1))
        torch.testing.assert_close(y,y.flip(-1),rtol=1.e-11,atol=0.)
        self.assertTrue((z>0).all())
        def value(s):
            _,w,o=column(b,s,512)
            return w.sum(-1)+o
        torch.testing.assert_close(value(2.5),value(3.5),rtol=1.e-6,atol=0.)
        self.assertRaises(ValueError,column,b,1.8)

    def test_directions(self):
        v=torch.tensor([[[1.,0.],[-1.,0.],[0.,1.]]],dtype=torch.float64)
        w=v.new_tensor([[.4,.3,.3]])
        q=integrate(v,w,v.new_zeros((1,2)))
        torch.testing.assert_close(q,v.new_tensor([[.4,0.]]))
        t=axial(v[:,2],0.)
        self.assertEqual(orientation_error(q,t).item(),90.)
        self.assertEqual(orientation_error(q*0,t).item(),45.)
        self.assertEqual(axis_loss(q*0,t).item(),.5)
        torch.testing.assert_close(axial(v),axial(-v))

    def test_jacobian(self):
        b=torch.tensor([1.3,1.9],dtype=torch.float64)
        s=torch.tensor(2.5,dtype=torch.float64,requires_grad=True)
        v=torch.randn((2,12,2),dtype=torch.float64,requires_grad=True)
        def score(x,r):
            _,w,ext=column(b,r,n=12)
            weight=w/(w.sum(-1)+ext)[:,None]
            return integrate(x,weight,ext[:,None])
        self.assertTrue(torch.autograd.gradcheck(score,(v,s)))


if __name__=='__main__':
    unittest.main()
