"""Benchmark bilinear atmosphere samplers: in place vs allocating (design 4.6).

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner.

Times five ways to sample every source's line of sight through the layers
at one time t, all on the same layers and lines of sight from
configs/default.toml:

- model:     atmosphere.sample_atmosphere: two separable passes, each one
             np.take of whole rows (along y, then along x on the transpose;
             adopted 2026-12-04)
- flat take: one flat np.take over the four corners, allocating (the model's
             sampler 2026-12-03 to 2026-12-04)
- in place:  the flat take writing into preallocated buffers with out=
             (the model's sampler until 2026-12-03, kept here as reference)
- corners:   four gathers indexed by (layer, row, column) arrays
- separable: interpolate along x on every screen row, then along y with
             take_along_axis

Variants alternate in rounds so drift hits all of them.  Each is checked
against the in-place reference first.  A contention check (from
bench_extrusion_block) runs first: another job on the GPU inflates every time.

Usage (from the repo root):

    .venv/bin/python benchmarks/bench_atmosphere_sampler.py
    KECK_PRYSM_BACKEND=numpy .venv/bin/python benchmarks/bench_atmosphere_sampler.py --calls 5

Result of 2026-12-03 (idle RTX 5090): in place 2.53 ms, flat take 2.61 ms
(+0.08), corners 5.62 ms, separable 5.80 ms; CPU in place 201 ms, flat take
188 ms.  Two-pass model of 2026-12-04: see design_notes.md section 4.6.

This is a benchmark, not model code, so it uses CuPy directly for timing and
synchronization.
"""
import argparse
import statistics
import time
import types
import warnings

warnings.filterwarnings('ignore')

import keck_prysm  # noqa: E402  (float32, backend from KECK_PRYSM_BACKEND)
from prysm.mathops import np  # noqa: E402

from keck_prysm.atmosphere import layer_offsets, sample_atmosphere  # noqa: E402
from keck_prysm.config import build_system, load_config  # noqa: E402


def sync():
    if keck_prysm.BACKEND == 'cupy':
        import cupy
        cupy.cuda.Device().synchronize()


# ---------------------------------------------------- in-place reference

def make_sample_buffers(layers, los):
    """Preallocated work buffers for sample_in_place."""
    n_layer, n, _ = layers.screens.shape
    n_src, _, nx = los.x.shape
    ny = los.y.shape[-1]
    real = layers.screens.dtype
    index = np.int32 if n_layer * n * n < 2 ** 31 else np.int64
    corners = (2, 2, n_src, n_layer, ny, nx)
    return types.SimpleNamespace(
        offsets=np.empty((n_layer, 2), dtype=np.float64),
        floor_x=np.empty((n_src, n_layer, nx), dtype=real),
        floor_y=np.empty((n_src, n_layer, ny), dtype=real),
        ix=np.empty((2, n_src, n_layer, nx), dtype=index),
        iy=np.empty((2, n_src, n_layer, ny), dtype=index),
        wx=np.empty((2, n_src, n_layer, nx), dtype=real),
        wy=np.empty((2, n_src, n_layer, ny), dtype=real),
        base=(np.arange(n_layer, dtype=index) * (n * n))[:, None],
        idx=np.empty(corners, dtype=index),
        vals=np.empty(corners, dtype=real),
        opd=np.empty((n_src, ny, nx), dtype=real))


def _neighbours(c, offset, n, floor, i, w):
    """Lower/upper screen indices and bilinear weights along one axis."""
    np.add(c, offset[:, None], out=w[1])
    np.floor(w[1], out=floor)
    np.subtract(w[1], floor, out=w[1])
    np.subtract(1, w[1], out=w[0])
    np.remainder(floor, n, out=floor)
    np.copyto(i[0], floor, casting='unsafe')
    np.add(i[0], 1, out=i[1])
    np.remainder(i[1], n, out=i[1])


def sample_in_place(layers, los, t, buf):
    """atmosphere.sample_atmosphere as it was until 2026-12-03."""
    n = layers.screens.shape[-1]
    offset = np.multiply(layers.wind_px, -t, out=buf.offsets)
    np.remainder(offset, n, out=offset)
    _neighbours(los.x, offset[:, 0], n, buf.floor_x, buf.ix, buf.wx)
    _neighbours(los.y, offset[:, 1], n, buf.floor_y, buf.iy, buf.wy)
    np.multiply(buf.iy, n, out=buf.iy)
    np.add(buf.iy, buf.base, out=buf.iy)
    np.add(buf.iy[:, None, ..., None], buf.ix[None, :, ..., None, :], out=buf.idx)
    np.take(layers.screens.reshape(-1), buf.idx, out=buf.vals)
    np.multiply(buf.vals, buf.wy[:, None, ..., None], out=buf.vals)
    np.multiply(buf.vals, buf.wx[None, :, ..., None, :], out=buf.vals)
    return np.sum(buf.vals, axis=(0, 1, 3), out=buf.opd)


# ---------------------------------------------------- other allocating forms

def _positions(layers, los, t):
    """Lower screen indices and upper-neighbour weights per axis."""
    n = layers.screens.shape[-1]
    real = layers.screens.dtype
    shift = layer_offsets(t, layers)
    x = (los.x + shift[:, 0, None]).astype(real)
    y = (los.y + shift[:, 1, None]).astype(real)
    x0, y0 = np.floor(x), np.floor(y)
    return x0.astype(np.int32) % n, x - x0, y0.astype(np.int32) % n, y - y0


def lerp(a, b, w):
    return a + w * (b - a)


def sample_flat_take(layers, los, t):
    """atmosphere.sample_atmosphere from 2026-12-03 to 2026-12-04."""
    n_layer, n, _ = layers.screens.shape
    real = layers.screens.dtype
    index = np.int32 if n_layer * n * n < 2 ** 31 else np.int64
    shift = layer_offsets(t, layers)
    x = (los.x + shift[:, 0, None]).astype(real)
    y = (los.y + shift[:, 1, None]).astype(real)
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    ix = np.stack([x0, x0 + 1]).astype(index) % n
    iy = np.stack([y0, y0 + 1]).astype(index) % n
    wx = np.stack([1 - fx, fx])
    wy = np.stack([1 - fy, fy])
    row = iy * n + (np.arange(n_layer, dtype=index) * (n * n))[:, None]
    idx = row[:, None, ..., None] + ix[None, :, ..., None, :]
    corners = np.take(layers.screens.reshape(-1), idx)
    corners = corners * wy[:, None, ..., None] * wx[None, :, ..., None, :]
    return corners.sum(axis=(0, 1, 3))


def sample_corners(layers, los, t):
    """Four gathers indexed by (layer, row, column) arrays."""
    n_layer, n, _ = layers.screens.shape
    ix0, wx, iy0, wy = _positions(layers, los, t)
    ix1, iy1 = (ix0 + 1) % n, (iy0 + 1) % n
    wx, wy = wx[..., None, :], wy[..., :, None]
    layer = np.arange(n_layer)[:, None, None]

    def screen(iy, ix):                                  # (n_src, n_layer, ny, nx)
        return layers.screens[layer, iy[..., :, None], ix[..., None, :]]

    values = lerp(lerp(screen(iy0, ix0), screen(iy0, ix1), wx),
                  lerp(screen(iy1, ix0), screen(iy1, ix1), wx), wy)
    return values.sum(axis=1)


def sample_separable(layers, los, t):
    """Interpolate along x on every screen row, then along y."""
    n_layer, n, _ = layers.screens.shape
    ix0, wx, iy0, wy = _positions(layers, los, t)
    ix1, iy1 = (ix0 + 1) % n, (iy0 + 1) % n
    layer = np.arange(n_layer)[:, None, None]
    every_row = np.arange(n)[:, None]

    def columns(ix):                                     # (n_src, n_layer, n, nx)
        return layers.screens[layer, every_row, ix[..., None, :]]

    def rows(a, iy):                                     # (n_src, n_layer, ny, nx)
        return np.take_along_axis(a, iy[..., :, None], axis=-2)

    along_x = lerp(columns(ix0), columns(ix1), wx[..., None, :])
    return lerp(rows(along_x, iy0), rows(along_x, iy1), wy[..., :, None]).sum(axis=1)


# ---------------------------------------------------- harness

def timed(fn, n):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return ts


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--calls', type=int, default=250,
                        help='calls per variant per round')
    parser.add_argument('--t', type=float, default=0.123,
                        help='simulation time sampled, s')
    args = parser.parse_args()

    if keck_prysm.BACKEND == 'cupy':
        from bench_extrusion_block import contention_check
        median, p90 = contention_check()
        print(f'contention check: tiny op + sync median {median:.0f} us, '
              f'p90 {p90:.0f} us (tens of us when idle)')

    cfg = load_config()
    atm = build_system(cfg).atmosphere
    layers, los, t = atm.layers, atm.los, args.t
    buf = make_sample_buffers(layers, los)
    print(f'{keck_prysm.BACKEND}: screens {tuple(layers.screens.shape)}, '
          f'lines of sight {tuple(los.x.shape)}')

    variants = {
        'in place': lambda: sample_in_place(layers, los, t, buf),
        'model': lambda: sample_atmosphere(layers, los, t),
        'flat take': lambda: sample_flat_take(layers, los, t),
        'corners': lambda: sample_corners(layers, los, t),
        'separable': lambda: sample_separable(layers, los, t),
    }
    ref = variants['in place']().copy()
    for name, f in variants.items():
        diff = float(abs(f() - ref).max())
        print(f'  {name:10s} max |diff| from in place {diff:.1e} nm '
              f'(OPD rms {float(ref.std()):.0f} nm)')

    times = {name: [] for name in variants}
    for _ in range(args.rounds):
        for name, f in variants.items():
            times[name] += timed(f, args.calls)

    base = statistics.mean(times['in place'])
    print()
    for name, ts in times.items():
        ts = sorted(ts)
        mean = statistics.mean(ts)
        print(f'{name:10s} mean {1e3 * mean:8.3f}  median '
              f'{1e3 * ts[len(ts) // 2]:8.3f}  p99 '
              f'{1e3 * ts[int(0.99 * len(ts))]:8.3f} ms   '
              f'{1e3 * (mean - base):+.3f} ms')


if __name__ == '__main__':
    main()
