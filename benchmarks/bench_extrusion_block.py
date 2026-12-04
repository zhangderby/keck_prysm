"""Benchmark infinite-screen extrusion block size on the GPU (design 4.5).

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner.

Builds the atmosphere from configs/default.toml with each extrusion block size
and times extrude_layers and sample_atmosphere over many 1 kHz steps.  Each
block runs in its own process so GPU memory starts clean.  A contention check
runs first: on an idle GPU a tiny operation plus synchronize takes tens of us;
much more means another job is sharing the GPU and absolute times are
inflated.

Usage (from the repo root):

    .venv/bin/python benchmarks/bench_extrusion_block.py
    .venv/bin/python benchmarks/bench_extrusion_block.py --blocks 1 4 8 \
        --wind 20 --steps 2000

Result of 2026-12-01 (RTX 5090, shared with another job): block = 1 kept.
Rerun 2026-12-03 on the idle RTX 5090: block = 2 adopted (fastest with 3,
and 0.3 ms per step faster than 1 at 20 m/s); see design_notes.md section
4.5 and the infinite_layers docstring.

This is a benchmark, not model code, so it uses CuPy directly for timing and
synchronization.
"""
import argparse
import dataclasses
import statistics
import subprocess
import sys
import time
import warnings


def contention_check(n=300):
    """Median and p90 of a tiny GPU operation plus synchronize, us."""
    import cupy as cp
    a = cp.zeros(16, dtype=cp.float32)
    cp.cuda.Device().synchronize()
    times = []
    for _ in range(n):
        t = time.perf_counter()
        a += 1
        cp.cuda.Device().synchronize()
        times.append(time.perf_counter() - t)
    times.sort()
    return 1e6 * times[n // 2], 1e6 * times[int(0.9 * n)]


def run_one(block, wind, steps, warmup=50):
    """Time one block size; prints one line."""
    warnings.filterwarnings('ignore')
    from prysm.conf import config
    from prysm.mathops import np, set_backend_to_cupy
    config.precision = 32
    set_backend_to_cupy()
    import cupy as cp
    from prysm.coordinates import make_xy_grid

    from keck_prysm.atmosphere import extrude_layers, sample_atmosphere
    from keck_prysm.atmosphere import build_atmosphere
    from keck_prysm.config import grid_diameter, load_config

    sync = cp.cuda.Device().synchronize
    cfg = load_config()
    n_layer = len(cfg.atmosphere.heights)
    acfg = dataclasses.replace(cfg.atmosphere, block=block,
                               wind_speed=(wind,) * n_layer)
    x, y = make_xy_grid(cfg.samples, diameter=grid_diameter(cfg))

    t0 = time.perf_counter()
    atm = build_atmosphere(acfg, cfg, x, y)
    sync()
    setup = time.perf_counter() - t0

    layers, los = atm.layers, atm.los
    rng = np.random.default_rng(7)
    window = ((0, 0),) * n_layer
    dt = 1 / cfg.loop_rate
    for k in range(1, warmup + 1):  # FFT plans, memory pool, first rounds
        window = extrude_layers(layers, window, k * dt, rng)
        opd = sample_atmosphere(layers, los, k * dt)
    sync()

    t_ext, t_smp, t_step = [], [], []
    for k in range(warmup + 1, warmup + 1 + steps):
        a = time.perf_counter()
        window = extrude_layers(layers, window, k * dt, rng)
        sync()
        b = time.perf_counter()
        opd = sample_atmosphere(layers, los, k * dt)
        sync()
        c = time.perf_counter()
        t_ext.append(b - a)
        t_smp.append(c - b)
        t_step.append(c - a)

    p99 = sorted(t_step)[int(0.99 * len(t_step))]
    print(f'block {block:2d} | wind {wind:4.1f} m/s | screen '
          f'{layers.screens.shape[-1]} | B {layers.extrusion.B.nbytes / 1e9:.2f} '
          f'GB | setup {setup:5.1f} s | per step: mean '
          f'{1e3 * statistics.mean(t_step):.2f} ms (extrude '
          f'{1e3 * statistics.mean(t_ext):.2f}, sample '
          f'{1e3 * statistics.mean(t_smp):.2f}) | p99 {1e3 * p99:.2f} ms | '
          f'finite {bool(cp.isfinite(opd).all())}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--blocks', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--wind', type=float, default=9.5,
                        help='wind speed for every layer, m/s')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--one', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one is not None:  # child process: one block size
        run_one(args.one, args.wind, args.steps)
        return

    median, p90 = contention_check()
    print(f'contention check: tiny op + sync median {median:.0f} us, '
          f'p90 {p90:.0f} us', flush=True)
    if median > 100:
        print('  WARNING: the GPU looks busy; absolute times will be '
              'inflated (check nvidia-smi)', flush=True)
    for block in args.blocks:
        subprocess.run([sys.executable, '-W', 'ignore', __file__,
                        '--one', str(block), '--wind', str(args.wind),
                        '--steps', str(args.steps)], check=True)


if __name__ == '__main__':
    main()
