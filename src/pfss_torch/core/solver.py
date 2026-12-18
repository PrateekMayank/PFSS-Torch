"""Tensor formulation of the Yeates / pfsspy staggered PFSS scheme.

See LICENSE.pfsspy and docs/formulation.md for attribution and conventions.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import operator

import numpy as np
import torch
from torch import Tensor, nn


@lru_cache(maxsize=3)
def _geometry(ns, np_, dtype, device):
    """Real orthonormal bases. Keep the monopole slot finite but inactive."""
    ds, dp = 2 / ns, 2 * np.pi / np_
    edge = np.linspace(-1, 1, ns + 1)
    mid = np.linspace(-1 + ds / 2, 1 - ds / 2, ns)
    width = np.diff(np.arcsin(edge))
    dual = np.diff(np.arcsin(mid))
    az = np.sqrt(1 - mid**2) * dp
    cap = np.sqrt(1 - edge[1:-1]**2) * dp
    fp = np.pad(cap / dual, 1)
    fs = width / az
    v, u = fp / ds / dp, fs / ds / dp
    off = np.diag(-v[1:-1], 1)
    a = off + off.T
    modes = 4 * np.sin(np.pi * np.fft.rfftfreq(np_))**2
    eig = np.empty((len(modes), ns))
    q = np.empty((len(modes), ns, ns))
    for m, mu in enumerate(modes):
        np.fill_diagonal(a, v[:-1] + v[1:] + u * mu)
        eig[m], q[m] = np.linalg.eigh(a)
    eig[0, 0] = 1
    q[0, :, 0] = 0
    arrays = dict(q=q, lam=eig, fs=fs[:, None], fp=fp[1:-1, None],
                  width=width[:, None], dual=dual[:, None],
                  cap=cap[:, None], az=az[:, None])
    return {name: torch.as_tensor(x, dtype=dtype, device=device) for name, x in arrays.items()}


@dataclass
class Field:
    """Grid-point field (..., radius, sin latitude, longitude, component)."""
    vectors: Tensor
    radii: Tensor

    @property
    def Br(self):
        return self.vectors[..., 0]

    @property
    def Btheta(self):
        return self.vectors[..., 1]

    @property
    def Bphi(self):
        return self.vectors[..., 2]

    def unit_vector(self, threshold=0.0):
        """Return (directions, valid). Masked vectors and their derivatives are zero."""
        if threshold < 0:
            raise ValueError("threshold must be nonnegative")
        norm = self.vectors.norm(dim=-1)
        valid = norm > threshold
        safe = torch.where(valid, norm, 1.)
        return torch.where(valid[..., None], self.vectors / safe[..., None], 0.), valid


def _periodic(x):
    return torch.cat((x, x[..., :1]), -1)


def _adjacent(x):
    return x[..., :-1, :] + x[..., 1:, :]


def _polar_s(x):
    def end(row):
        return (row - row.roll(row.shape[-1] // 2, -1)) * 0.5
    return torch.cat((end(x[..., :1, :]), x, end(x[..., -1:, :])), -2)


def _polar_pad(x, sign):
    def end(row):
        return sign * row.roll(row.shape[-1] // 2, -1)
    return torch.cat((end(x[..., :1, :]), x, end(x[..., -1:, :])), -2)


class PFSS(nn.Module):
    """M has shape (nlat,nlon) or (batch,nlat,nlon). rss is in solar radii."""

    def __init__(self, nlon=360, nlat=180, nr=100, *, device="cpu",
                 dtype=torch.float64, chunk_size=16):
        super().__init__()
        if nlon < 4 or nlon % 2 or min(nlat, nr) < 2 or chunk_size < 1:
            raise ValueError("Need even nlon >= 4, nlat and nr >= 2, chunk_size >= 1")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Use float64 or float32")
        self.nlon, self.nlat, self.nr = nlon, nlat, nr
        self.chunk_size = chunk_size
        self.omega = 4 * math.pi / (nlat * nlon)
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        for name, value in _geometry(nlat, nlon, dtype, device).items():
            self.register_buffer(name, value, persistent=False)

    def _tensor(self, x):
        return torch.as_tensor(x, device=self.q.device, dtype=self.q.dtype)

    def _prepare(self, magnetogram, rss):
        x, r = self._tensor(magnetogram), self._tensor(rss)
        single = x.ndim == 2
        if single:
            x = x[None]
        if x.ndim != 3 or x.shape[1:] != (self.nlat, self.nlon) or not len(x):
            raise ValueError("Expected [batch,] nlat, nlon")
        if r.ndim == 0:
            r = r.expand(len(x))
        if r.shape != (len(x),) or not torch.all(torch.isfinite(r) & (r > 1)):
            raise ValueError("rss must be finite, > 1 and scalar or one per map")
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite magnetogram")
        # [mode, batch * real/imag, latitude] for real batched matrix products.
        spectrum = torch.fft.rfft(x - x.mean((-2, -1), keepdim=True))
        packed = torch.view_as_real(spectrum).permute(2, 0, 3, 1).flatten(1, 2)
        coeff = torch.bmm(packed, self.q).unflatten(1, (len(x), 2))
        h = r.log() / self.nr
        # Solve for f+ - 1 with a cancellation-free discriminant.
        step = h.expm1()[:, None, None]
        delta = self.lam * h.sinh()[:, None, None] * step
        t = step + delta
        plus = (t + (t.square() + 4 * delta).sqrt()) * 0.5
        b = plus.log1p()
        a = b - h[:, None, None]
        ratio = -(-a).expm1() / plus
        end = self.nr - 1
        denom = 1 + ratio * (-(a + b) * end).exp()
        return single, r, h, (coeff, a, b, ratio, denom)

    def _synthesize(self, state, indices, radial=False):
        coeff, a, b, ratio, denom = state
        end = self.nr - 1
        k = indices.clamp_max(end)[:, None, None, None]
        transfer = ((-k * a).exp() + ratio * (-end * a - (end - k) * b).exp()) / denom
        if not radial:
            transfer = transfer / self.lam
        # [mode,batch,shell,complex part,eigenmode] -> latitude -> longitude.
        packed = coeff[:, :, None] * transfer.permute(2, 1, 0, 3).unsqueeze(-2)
        modes = torch.bmm(packed.flatten(1, 3), self.q.transpose(1, 2))
        modes = modes.unflatten(1, packed.shape[1:4]).permute(1, 2, 4, 0, 3)
        return torch.fft.irfft(torch.view_as_complex(modes.contiguous()), n=self.nlon)

    def _inner(self, rin):
        inner = self._tensor(rin)
        if inner.ndim or not (torch.isfinite(inner) & (inner >= 1)):
            raise ValueError("rin must be a finite scalar >= 1 in solar radii")
        return inner

    def source_surface(self, magnetogram, rss=2.5, *, rin=None):
        """Face-centred Br at the moving outer boundary, in input field units."""
        if rin is not None:
            rss = self._tensor(rss) / self._inner(rin)
        single, r, _, state = self._prepare(magnetogram, rss)
        br = self._synthesize(state, self._tensor([self.nr]), radial=True)[:, 0]
        br = br / r[:, None, None].square()
        return br[0] if single else br

    def unsigned_open_flux(self, magnetogram, rss=2.5, *, rin=None):
        """Integral of |Br| dA in field units times solar radius squared."""
        br = self.source_surface(magnetogram, rss, rin=rin)
        r = self._tensor(rss)
        # A scalar radius is shared by all maps in a batch.
        if br.ndim == 2:
            r = r.reshape(())
        return br.abs().sum((-2, -1)) * self.omega * r.square()

    def _flux(self, state, start, stop):
        k = torch.arange(start, stop, device=self.q.device, dtype=self.q.dtype)
        psi = self._synthesize(state, k)
        ls = (psi.roll(1, -1) - psi) * self.fs
        lp = psi.diff(dim=-2) * self.fp
        fr = _periodic(ls).diff(dim=-1) - torch.nn.functional.pad(lp, (0, 0, 1, 1)).diff(dim=-2)
        return fr, lp.diff(dim=1), -ls.diff(dim=1)

    def faces(self, magnetogram, rss=2.5, *, rin=None):
        """Native staggered (Br, Btheta, Bphi), axes [batch,] radius, s, phi."""
        if rin is not None:
            rss = self._tensor(rss) / self._inner(rin)
        single, _, h, state = self._prepare(magnetogram, rss)
        parts = [[], [], []]
        for i in range(0, self.nr, self.chunk_size):
            j = min(i + self.chunk_size, self.nr)
            fr, fs, fp = self._flux(state, i, j + 1)
            k = torch.arange(i, j + 1, device=h.device)
            r2 = (2 * h[:, None] * k).exp()[..., None, None]
            area = r2[:, :-1] * (2 * h).expm1()[:, None, None, None] * 0.5
            parts[0].append((fr / (self.omega * r2))[:, int(i > 0):])
            parts[1].append(_polar_s(-fs / (area * self.cap)))
            parts[2].append(_periodic(fp / (area * self.width)))
        return tuple(torch.cat(p, 1)[0] if single else torch.cat(p, 1) for p in parts)

    def _grid_block(self, state, h, i, j):
        # One halo per side, plus the penultimate cell for outer extrapolation.
        start = min(max(0, i - 1), self.nr - 2)
        fr, fs, fp = self._flux(state, start, min(self.nr + 1, j + 1))
        dh = h[:, None, None, None]
        if i == 0:
            lower = fr[:, :1] / self.omega
            step = dh.expm1()
            ghost = 0.5 * (-2 * dh).expm1().neg()
            gs = fs[:, :1] * (-dh).exp() - lower.diff(dim=-2) * (ghost * step * self.fp)
            gp = fp[:, :1] * (-dh).exp() + (lower.roll(1, -1) - lower) * (ghost * step * self.fs)
            fs, fp = torch.cat((gs, fs), 1), torch.cat((gp, fp), 1)
        if j == self.nr + 1:
            fs = torch.cat((fs, 2 * fs[:, -1:] - fs[:, -2:-1]), 1)
            fp = torch.cat((fp, 2 * fp[:, -1:] - fp[:, -2:-1]), 1)
        fr = fr[:, i-start:j-start]
        fs = fs[:, -(j-i+1):]
        fp = fp[:, -(j-i+1):]
        k = torch.arange(i, j, device=h.device)[None, :, None, None]
        r2 = (2 * dh * k).exp()
        area = r2 * (2 * dh).sinh()
        ar = _adjacent(_polar_pad(fr, 1))
        br = (ar + ar.roll(1, -1)) / (4 * self.omega * r2)
        st = fs[:, :-1] + fs[:, 1:]
        bt = _polar_s(-(st + st.roll(1, -1)) / (2 * area * self.cap))
        pt = _adjacent(_polar_pad(fp[:, :-1] + fp[:, 1:], -1))
        widths = _adjacent(_polar_pad(self.width, 1))
        bp = pt / (area * widths)
        return torch.stack((_periodic(br), _periodic(bt), _periodic(bp)), -1)

    def forward(self, magnetogram, rss=2.5, *, indices=None, rin=None):
        """Return the full grid, or selected radial grid indices in requested order.

        rin defaults to one solar radius. The imposed Br is in field units
        on that effective boundary. Solve in units of rin, then restore
        physical radii. Both radii may be differentiable scalar tensors.
        """
        if rin is not None:
            inner = self._inner(rin)
            field = self.forward(magnetogram, self._tensor(rss) / inner, indices=indices)
            return Field(field.vectors, field.radii * inner)
        single, r, h, state = self._prepare(magnetogram, rss)
        ids = list(range(self.nr + 1)) if indices is None else list(map(operator.index, indices))
        if not ids or min(ids) < 0 or max(ids) > self.nr:
            raise ValueError("Specify at least one radial index in [0, nr]")
        unique = sorted(set(ids))
        blocks = []
        for k in unique:
            if not blocks or k != blocks[-1][1] or k - blocks[-1][0] >= self.chunk_size:
                blocks.append([k, k + 1])
            else:
                blocks[-1][1] += 1
        if len(blocks) == 1:
            grid = self._grid_block(state, h, *blocks[0])
        elif torch.is_grad_enabled() and (h.requires_grad or state[0].requires_grad):
            # A chain of slice assignments would copy the entire gradient per block.
            grid = torch.cat([self._grid_block(state, h, i, j) for i, j in blocks], 1)
        else:
            grid = h.new_empty((len(h), len(unique), self.nlat+1, self.nlon+1, 3))
            offset = 0
            for i, j in blocks:
                grid[:, offset:offset+j-i] = self._grid_block(state, h, i, j)
                offset += j-i
        if unique != ids:
            lookup = {k: i for i, k in enumerate(unique)}
            grid = grid[:, [lookup[k] for k in ids]]
        k = self._tensor(ids)
        radii = torch.where(k == self.nr, r[:, None], (h[:, None] * k).exp())
        return Field(grid[0], radii[0]) if single else Field(grid, radii)

    @torch.enable_grad()
    def block_value_and_grad(self, magnetogram, rss, objective):
        """Sum objective(field, first_index) and its gradients block by block.

        Returns detached (value, dM, dR). Use only for additive scalar losses.
        No gradient is accumulated on the caller's tensors. For higher
        derivatives or nonlocal losses, differentiate the regular forward path.
        """
        x = self._tensor(magnetogram).detach().requires_grad_()
        r = self._tensor(rss).detach().requires_grad_()
        single, outer, h, state = self._prepare(x, r)
        # Split the graph after the shared modal projection. Accumulate its
        # cotangents, then propagate them through the shared part only once.
        roots = (outer, h, *state)
        leaves = tuple(t.detach().requires_grad_() for t in roots)
        rr, hh, *modes = leaves
        total = x.new_zeros(())
        for i in range(0, self.nr+1, self.chunk_size):
            j = min(i+self.chunk_size, self.nr+1)
            grid = self._grid_block(modes, hh, i, j)
            k = torch.arange(i, j, device=x.device)
            radii = torch.where(k == self.nr, rr[:, None], (hh[:, None] * k).exp())
            field = Field(grid[0], radii[0]) if single else Field(grid, radii)
            loss = objective(field, i)
            if loss.ndim:
                raise ValueError("objective must return a scalar tensor")
            total += loss.detach()
            torch.autograd.backward(loss, inputs=leaves)
            del grid, field, loss
        weights = tuple(t.grad if t.grad is not None else torch.zeros_like(t) for t in leaves)
        dx, dr = torch.autograd.grad(roots, (x, r), grad_outputs=weights)
        return total, dx, dr

    def shells(self, magnetogram, radii, rss=2.5, *, rin=None):
        """Linear interpolation in log radius at fixed physical radii (one rss)."""
        r = self._tensor(rss)
        target = self._tensor(radii).reshape(-1)
        if rin is not None:
            inner = self._inner(rin)
            field = self.shells(magnetogram, target / inner, r / inner)
            return Field(field.vectors, target.expand_as(field.radii))
        if r.ndim or not target.numel() or not torch.all((target >= 1) & (target <= r)):
            raise ValueError("Use scalar rss and radii in [1, rss]")
        u = target.log() / r.log() * self.nr
        left = u.floor().long().clamp(0, self.nr-1)
        ids = [int(index) for index in left]
        pair = self(magnetogram, r, indices=ids + [i + 1 for i in ids])
        lo, hi = pair.vectors.chunk(2, dim=-4)
        w = (u - left)[:, None, None, None]
        return Field(lo + w * (hi - lo), target.expand(pair.radii.shape[:-1] + target.shape))

    def sample(self, magnetogram, points, rss=2.5, *, rin=None):
        """One map, N rows of (radius, sin latitude, longitude in radians).

        Interpolate Cartesian vectors in log r, s, phi. Return [N,3] in the
        local spherical basis. The grid's leading longitude edge is zero.
        """
        xyz = self._tensor(points)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.shape[0]:
            raise ValueError("Expected N rows of (r, s, phi)")
        if rin is not None:
            inner = self._inner(rin)
            relative = torch.cat((xyz[:, :1] / inner, xyz[:, 1:]), dim=-1)
            return self.sample(magnetogram, relative, self._tensor(rss) / inner)
        r, s, p = xyz.unbind(-1)
        if not torch.isfinite(xyz).all() or (s.abs() > 1).any():
            raise ValueError("Use finite coordinates and -1 <= s <= 1")
        outer = self._tensor(rss)
        if outer.ndim or not torch.all((r >= 1) & (r <= outer)):
            raise ValueError("Use scalar rss and radii in [1, rss]")
        k = r.log() / outer.log() * self.nr
        j = (s + 1) * (self.nlat/2)
        i = p.remainder(2*math.pi) * (self.nlon / (2*math.pi))
        k0 = k.floor().long().clamp_max(self.nr-1)
        j0 = j.floor().long().clamp_max(self.nlat-1)
        i0 = i.floor().long().clamp_max(self.nlon-1)
        ids = sorted({int(t)+d for t in torch.unique(k0) for d in (0, 1)})
        field = self(magnetogram, outer, indices=ids).vectors
        if field.ndim != 4:
            raise ValueError("sample expects a single magnetogram")
        row = torch.searchsorted(torch.tensor(ids, device=k.device), k0)

        def basis(z, lon):
            t = (1-z.square()).clamp_min(0).sqrt()
            c, a = lon.cos(), lon.sin()
            return torch.stack((t*c, t*a, z, z*c, z*a, -t, -a, c, z*0), -1).view(-1, 3, 3)

        cart = 0
        for dj, wj in enumerate((1-(j-j0), j-j0)):
            for di, wi in enumerate((1-(i-i0), i-i0)):
                lat, lon = j0+dj, i0+di
                low = field[row, lat, lon]
                high = field[row+1, lat, lon]
                v = low + (k-k0)[:, None] * (high-low)
                frame = basis(lat.to(s.dtype)*(2/self.nlat)-1, lon.to(p.dtype)*(2*math.pi/self.nlon))
                cart = cart + (v.unsqueeze(1) @ frame).squeeze(1) * (wj*wi)[:, None]
        return (basis(s, p) @ cart.unsqueeze(-1)).squeeze(-1)
