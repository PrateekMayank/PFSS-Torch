import unittest
import torch
from pfss_torch.scattering import SIGMA_T, thomson
from pfss_torch.structured import nodes


class Polarized(unittest.TestCase):
    def test_uniform_disk(self):
        r=torch.tensor([1.1,1.4,2.1,8.,100.],dtype=torch.float64)
        c=torch.linspace(0,.99,len(r),dtype=r.dtype)
        exact=3*SIGMA_T/16*(1-c*c)*(1-r**-2).sqrt()/r**2
        torch.testing.assert_close(thomson(r,c,u=0.,order=32,polarized=True),exact,rtol=1e-10,atol=0)
        self.assertTrue((thomson(r,c,polarized=True)<=thomson(r,c)).all())
        self.assertTrue((thomson(r,torch.ones_like(c),polarized=True)==0).all())

    def test_los(self):
        b=torch.tensor([1.25,1.45,2.2],dtype=torch.float64)
        s,p=nodes(b,polarized=True)
        t,v=nodes(b)
        torch.testing.assert_close(s,t)
        self.assertTrue(((p>0)&(p<v)).all())
        torch.testing.assert_close(p[:,:64],p[:,:64].flip(-1))
        torch.testing.assert_close(p[:,64:88],p[:,88:])

    def test_derivative(self):
        r=torch.tensor([1.2,1.9],dtype=torch.float64,requires_grad=True)
        c=torch.tensor([.5,.9],dtype=torch.float64,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda a,b: thomson(a,b,polarized=True)/SIGMA_T,(r,c)))
