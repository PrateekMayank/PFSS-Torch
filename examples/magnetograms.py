"""Run without arguments for an offline example or supply one full-Sun GONG FITS file."""

import argparse
import torch

import pfss_torch as pfss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", help="FITS or compressed FITS file")
    parser.add_argument("--write", help="save the canonical unbalanced field in G")
    args = parser.parse_args()
    mag = pfss.read(args.path) if args.path else pfss.data.example()
    print(mag.summary())
    print("Observation time", mag.obstime)
    ny, nx = mag.shape
    solver = pfss.PFSS(nlon=nx, nlat=ny, nr=100)
    source = solver.source_surface(mag.br, 2.5)
    flux = solver.unsigned_open_flux(mag.br, 2.5)
    print("Source field shape", tuple(source.shape))
    print(f"Unsigned open flux {flux.item() * 6.957e10**2:.6e} Mx")

    # Re-express this same field in tesla to demonstrate the gradient path.
    tesla = (mag.br / 1e4).requires_grad_()
    other = pfss.Magnetogram.from_array(tesla, unit="T", lon0=mag.lon0)
    value = solver.unsigned_open_flux(other.br, 2.5)
    torch.testing.assert_close(value, flux)
    gradient, = torch.autograd.grad(value, tesla)
    print("Open flux gradient shape", tuple(gradient.shape))

    if args.write:
        mag.write(args.write)
        back = pfss.read(args.write)
        torch.testing.assert_close(back.br, mag.br, rtol=0, atol=0)
        print("Verified", args.write)


if __name__ == "__main__":
    main()
