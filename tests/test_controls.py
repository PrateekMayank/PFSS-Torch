import math
import unittest

import torch
from pfss_torch import PFSS, MagnetogramControls, balance

close = torch.testing.assert_close


class ControlTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(164)
        self.m=torch.randn(32,64,dtype=torch.float64)+.5
        self.c=MagnetogramControls(64,32)
        self.s=PFSS(64,32,12)
        self.patch=dict(lon_deg=358.,lat_deg=-15.,width_deg=7.,tilt_deg=15.,separation_deg=20.)

    def test_zero_and_pixels(self):
        c,m,s=self.c,self.m,self.s
        close(c(m),balance(m))
        close(s(c(m)).vectors,s(m).vectors,atol=1.e-11,rtol=1.e-10)
        p=torch.zeros_like(m)
        p[4,5]=.8
        close(c(m,pixels=p),balance(m+p))
        close(c(m,pixels=torch.ones_like(m)),c(m))
        close(c(m,amplitude=.25),1.25*balance(m))
        close(s(c(m,amplitude=.25)).unit_vector()[0],s(m).unit_vector()[0])

    def test_masks_and_compensation(self):
        c,m=self.c,self.m
        w=c.north_mask
        lat=c.xyz[...,2].asin().rad2deg()
        close(c.south_mask,w.flip(0))
        self.assertEqual(float(w.expand_as(m)[lat<=55].abs().max()),0.)
        self.assertTrue((w.expand_as(m)[lat>=70]==1).all())
        self.assertTrue((w*c.south_mask==0).all())
        close(c(m,north=1)-c(m),balance(w*m))
        close(c(m,south=1)-c(m),balance(c.south_mask*m))

    def test_basis(self):
        c=self.c
        self.assertEqual(len(c.names),15)
        self.assertEqual(len(MagnetogramControls(64,32,lmax=6).names),48)
        z=c.basis.mean((-1,-2))
        close(z,torch.zeros_like(z))
        close(c.basis.square().mean((-1,-2)),torch.ones_like(z))
        x,y,z=c.xyz.unbind(-1)
        for name,w in [('C1_0',z),('C1_1',x),('S1_1',y),('C2_0',3*z*z-1),
                       ('C2_1',x*z),('S2_1',y*z),('C2_2',x*x-y*y),('S2_2',2*x*y),
                       ('C3_0',5*z**3-3*z),('C3_1',x*(5*z*z-1)),('S3_1',y*(5*z*z-1)),
                       ('C3_2',z*(x*x-y*y)),('S3_2',2*x*y*z),
                       ('C3_3',x**3-3*x*y*y),('S3_3',3*x*x*y-y**3)]:
            close(c.mode(name),balance(w)/balance(w).square().mean().sqrt())
        close(c.dipole(2.,tilt_deg=90.,longitude_deg=90.),2*y)
        close(c.dipole(2.),2*z)
        shifted=MagnetogramControls(64,32,lon0=90)
        close(shifted.basis,c.basis.roll(-16,-1))

    def test_dipole_rotation(self):
        c=self.c
        m=c.dipole(3.,tilt_deg=55.,longitude_deg=35.)+1.8*c.mode("S2_1")
        new=m+c.dipole_adjustment(m,gain=.1,tilt_change_deg=10.,lon_change_deg=-5.)
        close(new, c.dipole(3.3,tilt_deg=65.,longitude_deg=30.)+1.8*c.mode("S2_1"))
        close(c.dipole_components(new).norm(),m.new_tensor(3.3))
        close(c.dipole_adjustment(m),torch.zeros_like(m))
        batch=c.dipole_adjustment(m,tilt_change_deg=[1.,2.])
        close(batch[1],c.dipole_adjustment(m,tilt_change_deg=2.))
        with self.assertRaises(ValueError):
            c.dipole_adjustment(c.dipole(1.))

    def test_batch(self):
        c,m=self.c,self.m
        coeff=torch.randn(4,15,dtype=m.dtype)
        out=c(m,north=coeff[:,1],coefficients=coeff)
        close(out,torch.stack([c(m,north=u[1],coefficients=dict(zip(c.names,u))) for u in coeff]))
        close(out,c(m.expand(4,-1,-1),north=coeff[:,1],coefficients=coeff))
        close(c(m,coefficients=torch.eye(15,dtype=m.dtype)),balance(m)+c.basis)

    def test_bipole(self):
        patch=self.c.bipole(.3,**self.patch)
        close(patch.sum(),self.m.new_tensor(0.))
        close(patch,self.c.bipole(.3,**dict(self.patch,lon_deg=-2.)))
        close(-patch,self.c.bipole(.3,**dict(self.patch,tilt_deg=195.)))
        close(patch.roll(1,-1),self.c.bipole(.3,**dict(self.patch,lon_deg=358.+360/64)))
        close(self.c.bipole([.3,.6],**self.patch),torch.stack([patch,patch*2]))
        t=torch.tensor([.3,358.,-15.,20.,15.,7.],dtype=self.m.dtype,requires_grad=True)
        def f(v):
            return self.c.bipole(v[0],lon_deg=v[1],lat_deg=v[2],separation_deg=v[3],
                                 tilt_deg=v[4],width_deg=v[5]).flatten()[::64]
        self.assertTrue(torch.autograd.gradcheck(f,(t,)))

    def test_autograd(self):
        s,m,c=self.s,self.m,self.c
        p=torch.randn(19,dtype=m.dtype,requires_grad=True)*.03
        def loss(t):
            y=c(m,amplitude=t[0],north=t[1],south=t[2],coefficients=t[3:18])
            return s.unsigned_open_flux(y,2.5+t[-1])
        self.assertTrue(torch.autograd.gradcheck(loss,(p,),atol=1e-7))
        pixels=torch.zeros_like(m,requires_grad=True)
        out=s.unsigned_open_flux(c(m,pixels=pixels))
        dx=torch.autograd.grad(out,pixels)[0]
        close(dx.sum(),dx.new_tensor(0.))

    def test_response_snapshot(self):
        c,s,m=self.c,self.s,self.m
        radii=[1.12,1.5]
        extra=c.bipole(1.,**self.patch)
        pre=c.responses(s,m,radii=radii,extra={'patch':extra},batch_size=3)
        w=(torch.randn(2,19,dtype=m.dtype)*.2).requires_grad_()
        y=c(m,amplitude=w[:,0],north=w[:,1],south=w[:,2],
            coefficients=w[:,3:18],pixels=w[:,18,None,None]*extra)
        close(pre.shells(w).vectors,s.shells(y,radii).vectors)
        close(pre.shells(w).radii,s.shells(y,radii).radii)
        close(pre.source_surface(w),s.source_surface(y))
        close(pre.source_surface(dict(zip(pre.names,w[0]))),s.source_surface(y[0]))
        a=pre.unsigned_open_flux(w).sum()
        b=s.unsigned_open_flux(y).sum()
        close(torch.autograd.grad(a,w)[0],torch.autograd.grad(b,w)[0])
        close(pre.shells({}).vectors,s.shells(m,radii).vectors)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            MagnetogramControls(10,12,lmax=5)
        with self.assertRaises(ValueError):
            MagnetogramControls(cap_full=55)
        with self.assertRaises(KeyError):
            self.c(self.m,coefficients={'C0_0':1.})
        with self.assertRaises(ValueError):
            self.c(self.m,coefficients=[1.])
        with self.assertRaises(ValueError):
            self.c.bipole(.1,lon_deg=0,lat_deg=-25,width_deg=0)


if __name__=='__main__':
    unittest.main()
