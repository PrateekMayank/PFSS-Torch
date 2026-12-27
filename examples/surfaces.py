"""Compare a sphere with two spheroids. Optionally pass a full-Sun FITS map."""
import argparse

import pfss_torch as pf


def compare(mag):
    print("Sphere (2.5 solar radii), Mx:", pf.Model(mag).open_flux().item())
    for name, e, p in [("Oblate", 3., 2.), ("Prolate", 2., 3.)]:
        shape = pf.solve_spheroid(mag, equatorial=e, polar=p)
        control = shape.matched_model()
        ref = control.open_flux()
        # Each equal solid angle on a sphere contributes flux proportional to |Br|.
        weights = control.solve().source_surface_br.abs() * shape.solid_angle
        spherical = ref * weights / weights.sum()
        local = shape.flux_density * shape.solid_angle
        print(name, "mean radius:", shape.mean_radius.item())
        print("Unsigned flux (Mx), spheroid and matched sphere:", local.sum().item(), ref.item())
        print("Total change (%):", (100 * (local.sum()/ref - 1)).item())
        print("Sum of absolute local changes (%):", (100 * (local-spherical).abs().sum()/ref).item())
        print("Flux within 30 degrees of the equator (%):",
              (100 * local[abs(mag.latitude) <= 30].sum()/local.sum()).item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", nargs="?", help="Optional GONG map, requires the io extra")
    args = parser.parse_args()
    compare(pf.read(args.fits) if args.fits else pf.data.example())
