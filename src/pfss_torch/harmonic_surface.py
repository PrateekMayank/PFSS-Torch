"""Real orthonormal spherical harmonic radial graphs on the unit sphere."""
import math
import torch

from .grid import area_mean


class HarmonicSurface:
    """Coefficients in solar radii, degree-major, m=-l,...,l for l=1,...,L.

    Negative m denotes sine, positive m cosine, with Condon-Shortley phase.
    Subtract the discrete solid-angle mean to keep the same mean as Ellipsoid.
    """

    def __init__(self, mean, controls, unit, area=None):
        self.degree = math.isqrt(controls.numel() + 1) - 1
        if not 1 <= self.degree <= 4 or controls.shape != ((self.degree + 1)**2 - 1,):
            raise ValueError("Expected 3, 8, 15 or 24 real harmonic coefficients")
        if not torch.isfinite(controls).all():
            raise ValueError("Nonfinite harmonic coefficients")
        self.mean = mean
        self.controls = controls
        self.offset = area_mean(self._series(unit), area)

    def _series(self, u, gradient=False):
        # P_l^m(z) exp(i m phi) = (-1)^m P_l^(m)(z) (x+i y)^m.
        # Cartesian polynomials avoid the longitude singularity at the poles.
        x, y, z = u.unbind(-1)
        one, zero = torch.ones_like(z), torch.zeros_like(z)
        real, imag = one, zero
        value = gx = gy = gz = zero
        for m in range(self.degree + 1):
            if m:
                dx, dy = m * real, m * imag
                real, imag = x * real - y * imag, y * real + x * imag
            # Recurrence for the m-th derivative of P_l and its z derivative.
            p0, p = zero, one * (math.factorial(2*m) / (2**m * math.factorial(m)))
            d0, d = zero, zero
            for l in range(m, self.degree + 1):
                if l > m:
                    d0, d = d, ((2*l-1)*(p + z*d) - (l+m-1)*d0)/(l-m)
                    p0, p = p, ((2*l-1)*z*p - (l+m-1)*p0)/(l-m)
                if l == 0:
                    continue
                scale = (-1)**m * math.sqrt((1 + int(m > 0))*(2*l+1) /
                    (4*math.pi) * math.factorial(l-m)/math.factorial(l+m))
                center = l*l + l - 1
                a = self.controls[center+m] * scale
                b = self.controls[center-m] * scale if m else 0.
                phase = a*real + b*imag
                value = value + phase*p
                if gradient:
                    gz = gz + phase*d
                    if m:
                        gx = gx + (a*dx + b*dy)*p
                        gy = gy + (b*dx - a*dy)*p
        if gradient:
            return value, torch.stack((gx, gy, gz), -1)
        return value

    def radius(self, u):
        return self.mean + self._series(u) - self.offset

    def outward(self, u):
        value, grad = self._series(u, gradient=True)
        tangent = grad - (u*grad).sum(-1, keepdim=True)*u
        return u - tangent / (self.mean + value - self.offset)[..., None]
