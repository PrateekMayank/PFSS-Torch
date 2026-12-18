"""Rebuild the synthetic documentation artwork using the solar extra."""
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
import pfss_torch as pf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    mag = (pf.data.example().add_harmonic(2, 1, amplitude=.23, phase="sin")
           .add_harmonic(3, 2, amplitude=.21).add_harmonic(3, 3, amplitude=-.13))
    model = pf.Model(mag)
    sol = model.solve()
    i = np.arange(288)
    seeds = np.stack([np.full(len(i), 1.26), np.degrees(np.arcsin(1-2*(i+.5)/len(i))),
                      (i*180*(3-np.sqrt(5))) % 360], axis=1)
    lines = sol.trace(seeds=seeds)
    print("Paths and resolved fraction", len(lines), lines.valid.mean())
    lines.write_html(args.out/"field.html", longitude=124, latitude=10, overwrite=True)
    s = model.sensitivity("open_flux")
    fig = plt.figure(figsize=(12, 5.5), facecolor="#081729")
    ax = fig.add_axes([.015,.10,.43,.89])
    lines.plot_3d(longitude=124, latitude=10, ax=ax)
    for bottom, title, unit, array in [
            (.545, "Source-surface radial field", "mG", 1000*sol.source_surface_br),
            (.106, "Open-flux sensitivity per pixel", "10¹⁸ Mx/G", s.magnetogram/1e18)]:
        a = fig.add_axes([.476,bottom,.4,.285])
        v = array.detach().cpu().numpy()
        lim = float(np.max(np.abs(v)))
        img = a.imshow(v, origin="lower", extent=(0,360,-1,1), aspect="auto",
                       cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="bilinear")
        a.set_xticks([0,90,180,270,360])
        a.set_yticks([-1,0,1], ["−90°","0°","90°"])
        a.tick_params(colors="#acc8dc", labelsize=8, length=2)
        a.set_title(title, loc="left", fontsize=12, pad=8, color="#edf7ff")
        if bottom < .5:
            a.set_xlabel("Longitude (°)", fontsize=9, color="#acc8dc")
        bar = fig.colorbar(img, cax=fig.add_axes([.89,bottom,.009,.285]),
                           ticks=[-lim,0,lim], format="%.1f")
        bar.ax.tick_params(labelsize=8, colors="#acc8dc", length=2)
        bar.set_label(unit, color="#acc8dc", size=9)
    fig.text(.476,.93,"SYNTHETIC FIELD    /    2.5 SOLAR RADII",color="#66d7cb",size=10)
    fig.savefig(args.out/"overview.png", dpi=154, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    main()
