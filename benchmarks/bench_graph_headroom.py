"""Upper bound on the speedup CUDA-graph capture could give (design 1.5, open item 7).

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner.

A CUDA graph removes the CPU cost of launching each kernel (Python, CuPy and
driver); it does not make kernels faster.  So the most it can gain is the
ratio of the eager time to the GPU-only time of the same work.

- eager: steps run back to back as the model runs them, wall time per step.
- GPU-only: a spin kernel holds the GPU while the CPU queues the same work
  behind it; CUDA events then time the queued work on the GPU.  Every launch
  is already queued, so this is the time without launch overhead, about what
  a graph replay achieves.  It is valid only if the CPU finished queueing
  before the spin ended.  A stream holds about 1024 pending launches (a
  full step is about 260-340), so as many calls are queued as fit, and the
  median of several runs is reported.  A stage that never fits even once
  has a host sync and is marked.

A contention check runs first (from bench_extrusion_block): another job on
the GPU inflates both columns.

A launch-cost test also times many tiny kernels eagerly and replayed from a
captured graph (elementwise kernels can be captured; cuBLAS cannot, 1.5).

Usage (from the repo root):

    .venv/bin/python benchmarks/bench_graph_headroom.py
    .venv/bin/python benchmarks/bench_graph_headroom.py --steps 200 --queued 8

Result of 2026-12-02 (RTX 5090, shared with another job): see
design_notes.md section 1.5.

This is a benchmark, not model code, so it uses CuPy directly for timing and
synchronization.
"""
import argparse
import os
import statistics
import time
import warnings

os.environ.setdefault('KECK_PRYSM_BACKEND', 'cupy')
warnings.filterwarnings('ignore')

import cupy as cp  # noqa: E402

SPIN = cp.RawKernel(r'''
extern "C" __global__ void spin(long long cycles) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {}
}''', 'spin')


def spin(ms):
    """Hold the GPU for about ms milliseconds."""
    khz = cp.cuda.Device().attributes['ClockRate']
    SPIN((1,), (1,), (int(ms * khz),))


def eager_ms(work, reps):
    """Wall time per call, calls back to back with one sync at the end."""
    work()
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        work()
    cp.cuda.Device().synchronize()
    return 1e3 * (time.perf_counter() - t) / reps


def gpu_ms(work, queued, spin_ms=1000.0):
    """GPU time per call with every launch queued before the GPU starts.

    Returns (ms per call, ms the CPU took to queue all calls, True if the
    queueing ended before the spin did, i.e. the measurement is valid).  The
    spin counts SM clock cycles, so on a GPU shared with another job it can
    end early in wall time; rerun or raise spin_ms if a row is not valid.
    """
    start, end = cp.cuda.Event(), cp.cuda.Event()
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    spin(spin_ms)
    start.record()
    for _ in range(queued):
        work()
    end.record()
    enqueue = 1e3 * (time.perf_counter() - t)
    end.synchronize()
    valid = enqueue < 0.8 * spin_ms
    return cp.cuda.get_elapsed_time(start, end) / queued, enqueue, valid


def gpu_ms_fitting(work, most, repeats=5):
    """Median GPU ms per call, queueing as many calls (<= most) as fit.

    Returns (ms, calls queued), or (None, 0) if not even one call fits:
    the work then contains a host sync.
    """
    queued = most
    while queued >= 1:
        runs = [gpu_ms(work, queued) for _ in range(repeats)]
        if all(ok for _, _, ok in runs):
            return statistics.median(g for g, _, _ in runs), queued
        queued //= 2
    return None, 0


def launch_cost(n=1000, reps=20):
    """Per-kernel cost in us: eager launches vs replay of a captured graph."""
    a = cp.zeros(1024, dtype=cp.float32)
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        def many():
            for _ in range(n):
                a.__iadd__(1)
        many()
        stream.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            many()
        stream.synchronize()
        eager = 1e6 * (time.perf_counter() - t) / (reps * n)

        stream.begin_capture()
        many()
        graph = stream.end_capture()
        graph.launch(stream)
        stream.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            graph.launch(stream)
        stream.synchronize()
        replay = 1e6 * (time.perf_counter() - t) / (reps * n)
    return eager, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--steps', type=int, default=100,
                        help='eager repetitions per stage')
    parser.add_argument('--queued', type=int, default=8,
                        help='most repetitions queued behind the spin')
    args = parser.parse_args()

    from keck_prysm.atmosphere import extrude_layers, sample_atmosphere
    from keck_prysm.config import load_config, build_system
    from keck_prysm.detector import read_out
    from keck_prysm.run import initial_state, step

    cfg = load_config()
    system = build_system(cfg)
    state = [initial_state(system)]
    atm = system.atmosphere
    clock = {'k': 0, 'window': state[0].window}

    def whole_step():
        state[0], _ = step(state[0], system, cfg)

    def atmosphere():
        clock['k'] += 1
        t = clock['k'] / cfg.loop_rate
        clock['window'] = extrude_layers(atm.layers, clock['window'], t,
                                         state[0].rng)
        sample_atmosphere(atm.layers, atm.los, t)

    stages = {'step (all)': whole_step, 'atmosphere': atmosphere}
    for _ in range(20):  # warm up: FFT plans, memory pool, extrusion rounds
        whole_step()
    cp.cuda.Device().synchronize()

    for s in system.sensors.values():  # expose the OPD of the last warm-up step
        opd = state[0].opd[s.rows]
        stages[f'{s.name} expose'] = (lambda s=s, opd=opd: s.expose(opd, s))
        stages[f'{s.name} expose + read out + measure'] = (
            lambda s=s, opd=opd: s.measure(
                read_out(s.expose(opd, s), s.detector, s.method.oversample,
                         state[0].rng), s))

    from bench_extrusion_block import contention_check
    median, p90 = contention_check()
    dev = cp.cuda.runtime.getDeviceProperties(0)['name'].decode()
    print(f'{dev}, CuPy {cp.__version__}, {cfg.samples}^2 grid, '
          f'{len(cfg.sources)} sources')
    print(f'contention check: tiny op + sync median {median:.0f} us, p90 '
          f'{p90:.0f} us (tens of us when idle)\n')
    print(f'{"stage":32s} {"eager ms":>9s} {"GPU ms":>8s} {"launch share":>13s} '
          f'{"max speedup":>12s} {"queued":>7s}')
    for name, work in stages.items():
        e = statistics.median(eager_ms(work, args.steps) for _ in range(3))
        g, q = gpu_ms_fitting(work, args.queued)
        if g is None:
            print(f'{name:32s} {e:9.3f}   host sync: GPU-only time not measurable')
            continue
        print(f'{name:32s} {e:9.3f} {g:8.3f} {max(0.0, 1 - g / e):12.0%} '
              f'{e / g:11.2f}x {q:7d}')
    print('("measure" rows include an expose, since measure needs a frame)')

    eager, replay = launch_cost()
    print(f'\nper tiny kernel: eager {eager:.1f} us, graph replay {replay:.1f} us')


if __name__ == '__main__':
    main()
