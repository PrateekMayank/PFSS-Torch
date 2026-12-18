"""Open flux and both of its derivatives for a synthetic 1 G polar dipole."""

import torch
from pfss_torch import MagnetogramControls, PFSS


def main():
    solver = PFSS(nlon=180, nlat=90, nr=100)
    controls = MagnetogramControls(nlon=180, nlat=90)
    m = controls.dipole(1.0, tilt_deg=30, longitude_deg=45).requires_grad_()
    r = torch.tensor(2.5, dtype=torch.float64, requires_grad=True)
    flux = solver.unsigned_open_flux(m, r)
    dm, dr = torch.autograd.grad(flux, (m, r))
    print(f"Unsigned flux        {flux.item():.8f} G R_sun^2")
    print(f"Radius derivative    {dr.item():.8f} G R_sun^2 per R_sun")
    print(f"Map gradient shape   {tuple(dm.shape)}")


if __name__ == "__main__":
    main()
