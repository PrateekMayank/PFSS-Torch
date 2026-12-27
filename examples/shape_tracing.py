"""Trace both directions through the shaped volume. Install pfss-torch[trace]."""
import pfss_torch as pf

surface = pf.solve_spheroid(pf.data.example(), equatorial=3., polar=2., nr=48, degree=16)
lines = surface.trace(n_seeds=128)
print("Open lines:", sum(lines.status == "open"))
print("First path endpoints (radius, latitude, Carrington longitude):", lines.paths[0][[0, -1]])
holes = surface.coronal_holes()
print("Unresolved cells:", (~holes.valid).sum())
omega = surface.solid_angle.cpu().numpy()
print("Open fraction of resolved photosphere:", omega[holes.open].sum()/omega[holes.valid].sum())
