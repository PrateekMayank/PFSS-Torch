import unittest
import torch
from pfss_torch.structured import nodes, features

class VariableRadiusTests(unittest.TestCase):
    def test_matching(self):
        for rss in (2.35,2.5,2.85,3.2):
            b=torch.tensor([1.25,1.9,2.20],dtype=torch.float64)
            z,w=nodes(b,rss=rss,polarized=True,u=.55)
            r=torch.hypot(b[:,None],z)
            self.assertTrue((r[:,:64]<rss).all() and (r[:,64:]>rss).all())
            self.assertTrue((w>=0).all() and w.isfinite().all())
            v=torch.ones_like(r)
            f=features(r,z/r,v,v,v,rss)
            self.assertTrue((f[:,64:,2]==0).all() and (f[:,64:,4]==0).all())
            self.assertTrue((f[:,64:,3]==1).all())
            torch.testing.assert_close(f[...,4],((rss-r)/(rss-1)).clamp(0,1))
            if rss==2.5:
                torch.testing.assert_close(f,features(r,z/r,v,v,v))
