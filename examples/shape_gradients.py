"""Differentiate a flux observable with respect to the boundary shape."""
import torch
import pfss_torch as pf

mag = pf.data.example()
# The sixth entry is the axisymmetric quadrupole, degree 2 and order 0.
coeff = torch.zeros(8, dtype=torch.float64)
coeff[5] = -0.12
coeff.requires_grad_()


def flux(c):
    surface = pf.solve_harmonic(mag, mean_radius=2.5, coefficients=c, nr=32, degree=12)
    return surface.open_flux()


value = flux(coeff)
gradient, = torch.autograd.grad(value, coeff)
step = torch.zeros_like(coeff)
step[5] = 1.e-5
with torch.no_grad():
    slope = (flux(coeff+step)-flux(coeff-step))/(2*step[5])
print("Open flux (Mx):", value.item())
print("Derivatives (Mx per solar radius):", gradient.tolist())
print("Quadrupole derivative, AD and finite differences:", gradient[5].item(), slope.item())
torch.testing.assert_close(gradient[5], slope, rtol=1.e-4, atol=0.)
