"""Benchmark DM and DTT surfaces: preallocated buffers vs inline (design 1.4).

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner.

Times adding the DM surface (gy @ A @ gx_t) and the DTT ramps to their rows
of an OPD array, with random DM commands and a small DTT command, two ways:

- inline:   opd[rows] += gy @ A @ gx_t; new temporaries each call (the model's
            run.step since 2026-12-03)
- buffered: matmul and multiply with out= into preallocated buffers, then
            added to a view of the rows (run.step until 2026-12-03, kept here
            as reference)

Variants alternate in rounds.  A contention check (from bench_extrusion_block)
runs first.

Usage (from the repo root):

    .venv/bin/python benchmarks/bench_mirror_surfaces.py

Result of 2026-12-03 (idle RTX 5090, default config): buffered 0.068 ms,
inline 0.061 ms per step, agreeing to 5e-4 nm.  See design_notes.md section
1.4.

This is a benchmark, not model code, so it uses CuPy directly for timing and
synchronization.
"""
import argparse
import statistics
import time
import warnings

warnings.filterwarnings('ignore')

import keck_prysm  # noqa: E402  (float32, backend from KECK_PRYSM_BACKEND)
from prysm.conf import config  # noqa: E402
from prysm.mathops import np  # noqa: E402

from keck_prysm.config import build_system, load_config  # noqa: E402


def sync():
    if keck_prysm.BACKEND == 'cupy':
        import cupy
        cupy.cuda.Device().synchronize()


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
    parser.add_argument('--calls', type=int, default=500,
                        help='calls per variant per round')
    args = parser.parse_args()

    if keck_prysm.BACKEND == 'cupy':
        from bench_extrusion_block import contention_check
        median, p90 = contention_check()
        print(f'contention check: tiny op + sync median {median:.0f} us, '
              f'p90 {p90:.0f} us (tens of us when idle)')

    cfg = load_config()
    system = build_system(cfg)
    dm, dtt = system.dm, system.dtt
    n, k, f32 = system.telescope.samples, dm.actuators, config.precision
    opd = np.zeros((len(cfg.sources), n, n), dtype=f32)

    rng = np.random.default_rng(3)
    command = rng.standard_normal((k, k), dtype=f32) * 50  # nm
    tilt = np.asarray([0.05, -0.03], dtype=f32)             # arcsec

    # preallocated buffers of the old DeformableMirror and TipTilt records
    temp = np.zeros((k, n), dtype=f32)
    dm_surface = np.zeros((n, n), dtype=f32)
    dtt_surface = np.zeros((n, n), dtype=f32)

    def buffered():
        np.matmul(command, dm.gx_t, out=temp)
        np.matmul(dm.gy, temp, out=dm_surface)
        rows = opd[dm.rows]
        rows += dm_surface
        np.multiply(dtt.tilt[:, None], tilt[1], out=dtt_surface)
        np.add(dtt_surface, dtt.tip[None, :] * tilt[0], out=dtt_surface)
        rows = opd[dtt.rows]
        rows += dtt_surface

    def inline():
        opd[dm.rows] += dm.gy @ command @ dm.gx_t
        opd[dtt.rows] += dtt.tip[None, :] * tilt[0] + dtt.tilt[:, None] * tilt[1]

    variants = {'buffered': buffered, 'inline': inline}
    results = {}
    for name, f in variants.items():
        opd[...] = 0
        f()
        results[name] = opd.copy()
    print(f'{keck_prysm.BACKEND}: {n}^2 grid, {k}^2 actuators; max |diff| '
          f'{float(abs(results["inline"] - results["buffered"]).max()):.1e} nm')

    for f in variants.values():  # warm up
        timed(f, 50)
    times = {name: [] for name in variants}
    for _ in range(args.rounds):
        for name, f in variants.items():
            times[name] += timed(f, args.calls)

    base = statistics.mean(times['buffered'])
    for name, ts in times.items():
        ts = sorted(ts)
        mean = statistics.mean(ts)
        print(f'{name:9s} mean {1e3 * mean:.4f}  median '
              f'{1e3 * ts[len(ts) // 2]:.4f} ms   {1e3 * (mean - base):+.4f} ms')


if __name__ == '__main__':
    main()
