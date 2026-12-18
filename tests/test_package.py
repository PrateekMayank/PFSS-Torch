"""Import compatibility, independence from research modules and reference outputs."""

import subprocess
import sys
import unittest
from importlib import import_module, metadata

import torch
import pfss_torch as pt


class PackageTests(unittest.TestCase):
    def test_tensor_imports(self):
        from pfss_torch import core, solver, controls
        for name in ("Field", "PFSS"):
            self.assertIs(getattr(pt, name), getattr(core, name))
            self.assertIs(getattr(pt, name), getattr(solver, name))
        for name in ("MagnetogramControls", "Responses", "balance"):
            self.assertIs(getattr(pt, name), getattr(controls, name))
        self.assertEqual(pt.__version__, metadata.version("pfss-torch"))

    def test_experimental_imports(self):
        for name in ("ShapedPFSS", "ShapedTopology", "ShapedSightlines", "Ellipsoid"):
            self.assertIs(getattr(pt, name), getattr(import_module("pfss_torch.shaped"), name))
            self.assertIs(getattr(pt, name), getattr(pt.experimental, name))
        for name in ("shaped", "transport", "structured", "streamers", "white_light", "scattering"):
            old = import_module("pfss_torch." + name)
            new = import_module("pfss_torch.experimental." + name)
            for symbol in old.__all__:
                self.assertIs(getattr(old, symbol), getattr(new, symbol))

    def test_minimal_import(self):
        code = """
import sys
import pfss_torch
for name in ('scripts', 'manuscript', 'pfsspy', 'astropy', 'sunpy', 'numba', 'contourpy', 'matplotlib', 'pfss_torch.experimental'):
    assert name not in sys.modules, name
"""
        subprocess.run([sys.executable, "-c", code], check=True)

    def test_offline_example(self):
        c = pt.MagnetogramControls(180, 90)
        m = c.dipole(1.0, tilt_deg=30, longitude_deg=45).requires_grad_()
        radius = m.new_tensor(2.5, requires_grad=True)
        flux = pt.PFSS(180, 90, 100).unsigned_open_flux(m, radius)
        dm, dr = torch.autograd.grad(flux, (m, radius))
        self.assertAlmostEqual(flux.item(), 3.6683328761631295, places=9)
        self.assertAlmostEqual(dr.item(), -1.3221512548419474, places=9)
        self.assertEqual(dm.shape, (90, 180))
        self.assertLess(abs(dm.sum().item()), 1e-10)
