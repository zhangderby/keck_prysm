"""Where the time goes in run.step, phase by phase, on the GPU (design 1.1).

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner.

run.step is copied below as timed_step, with a device sync and a host timer
around each phase; fwd_mdft and elongate (inside each sensor's expose) and
read_out are wrapped so they are timed too.  timed_step must be kept in step
with run.step.  Syncing serializes host and device, so the table also gives
the unsynced run.step time.  Last, one wavelength of fwd_mdft is split into
its prysm calls for each sensor.

Usage (from the repo root):

    .venv/bin/python benchmarks/bench_step_phases.py
    .venv/bin/python benchmarks/bench_step_phases.py --steps 1000

Results (idle RTX 5090, default config): see design_notes.md section 1.2.

This is a benchmark, not model code, so it uses CuPy directly for timing and
synchronization.
"""
import argparse
import time
import warnings
from collections import defaultdict
from dataclasses import replace

warnings.filterwarnings('ignore')
from prysm.conf import config
from prysm.mathops import np, set_backend_to_cupy
config.precision = 32
set_backend_to_cupy()
import cupy as cp

from keck_prysm import run, shackhartmann, tracker
from keck_prysm.config import build_system, load_config
from keck_prysm.prop import fwd_mdft
from keck_prysm.lgs import elongate
from keck_prysm.detector import read_out
from keck_prysm.atmosphere import extrude_layers, sample_atmosphere
from prysm.propagation.dft import focus_dft
from prysm.propagation.wavefront import Wavefront

sync = cp.cuda.Device().synchronize
T = defaultdict(float)   # phase -> total seconds
N = defaultdict(int)     # phase -> calls
current = ['']           # sensor prefix for wrapped calls


class timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        sync()
        self.t = time.perf_counter()

    def __exit__(self, *a):
        sync()
        T[self.name] += time.perf_counter() - self.t
        N[self.name] += 1


def wrap(fn, label):
    def inner(*a, **k):
        with timer(f'{current[0]}{label}'):
            return fn(*a, **k)
    return inner


tracker.fwd_mdft = wrap(fwd_mdft, 'MDFT (all wvl)')
shackhartmann.fwd_mdft = wrap(fwd_mdft, 'MDFT (all wvl)')
shackhartmann.elongate = wrap(elongate, 'LGS elongation')
timed_read_out = wrap(read_out, 'read_out (bin, tile, noise)')


def timed_step(state, system, cfg):
    k, t = state.k, state.k / cfg.loop_rate
    atm, window = system.atmosphere, state.window
    current[0] = ''
    with timer('atmosphere: extrude'):
        if window is not None:
            window = extrude_layers(atm.layers, window, t, state.rng)
    with timer('atmosphere: sample LOS'):
        turbulence = sample_atmosphere(atm.layers, atm.los, t)
    with timer('telescope OPD add'):
        opd = turbulence + system.telescope.opd
    with timer('DM surface'):
        dm = system.dm
        opd[dm.rows] += dm.gy @ state.dm @ dm.gx_t
    with timer('DTT surface'):
        dtt = system.dtt
        opd[dtt.rows] += (dtt.tip[None, :] * state.dtt[0]
                          + dtt.tilt[:, None] * state.dtt[1])
    meas, sensors = {}, {}
    for s in system.sensors.values():
        current[0] = f'{s.name}: '
        with timer(f'{s.name}: expose total'):
            intensity = s.expose(opd[s.rows], s)
        frame = state.sensors[s.name].frame
        image = state.sensors[s.name].image
        det = s.detector
        f = run.readout_fraction(k, det.steps_per_readout)
        with timer(f'{s.name}: accumulate / split'):
            if f is None:
                frame = run._accumulate(frame, intensity)
            else:
                light = intensity if f == 1.0 else f * intensity
                acc = run._accumulate(frame, light)
        if f is not None:
            image = timed_read_out(acc, det, s.method.oversample, state.rng)
            with timer(f'{s.name}: measure'):
                meas[s.name] = s.measure(image, s)
            with timer(f'{s.name}: accumulate / split'):
                frame = None if f == 1.0 else (1 - f) * intensity
        sensors[s.name] = run.SensorState(frame=frame, image=image,
                                          intensity=intensity)
    return replace(state, k=k + 1, window=window, opd=opd,
                   sensors=sensors), meas


def per_wavelength(s, opd_rows, reps=50):
    """Split one wavelength of fwd_mdft into its prysm calls (first wvl)."""
    m = s.method
    win = opd_rows + s.ncpa
    if isinstance(s, shackhartmann.ShackHartmann):
        win = shackhartmann._subapertures(win, s.subaps)
    else:
        win = win[:, None]
    wvl, ex, w = s.wvls[0], m.executors[0], s.weights[0]
    out = {}
    wf = Wavefront.from_amp_and_phase(m.amp, win, wvl, dx=None)
    foc = focus_dft(wf.data, ex)
    steps = {
        'field: from_amp_and_phase (exp)':
            lambda: Wavefront.from_amp_and_phase(m.amp, win, wvl, dx=None),
        'MDFT: focus_dft (2 matmuls)': lambda: focus_dft(wf.data, ex),
        'intensity: w*|E|^2': lambda: w * np.abs(foc) ** 2,
    }
    for name, fn in steps.items():
        fn(); sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        sync()
        out[name] = 1e3 * (time.perf_counter() - t0) / reps
    return out, tuple(win.shape), tuple(foc.shape)


def main(n_steps=600, warm=60):
    cfg = load_config()
    system = build_system(cfg)
    print(f'GPU: {cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}; '
          f'{n_steps} steps after {warm} warm-up')
    for name, s in system.sensors.items():
        print(f'  {name}: {len(s.wvls)} wvl, oversample {s.method.oversample},'
              f' steps/readout {s.detector.steps_per_readout}')

    # untimed reference
    state = run.initial_state(system)
    for _ in range(warm):
        state, _ = run.step(state, system, cfg)
    sync(); t0 = time.perf_counter()
    for _ in range(n_steps):
        state, _ = run.step(state, system, cfg)
    sync(); plain = 1e3 * (time.perf_counter() - t0) / n_steps

    # timed copy
    for _ in range(warm):
        state, _ = timed_step(state, system, cfg)
    T.clear(); N.clear()
    sync(); t0 = time.perf_counter()
    for _ in range(n_steps):
        state, _ = timed_step(state, system, cfg)
    sync(); synced = 1e3 * (time.perf_counter() - t0) / n_steps

    print(f'\nstep(), no syncs: {plain:.2f} ms/step;  timed copy: '
          f'{synced:.2f} ms/step\n')
    print(f'{"phase":46s} {"ms/step":>8s} {"share":>6s} {"calls/step":>10s}'
          f' {"ms/call":>8s}')
    nested = ('MDFT', 'LGS', 'read_out')
    for name in T:
        per_step = 1e3 * T[name] / n_steps
        indent = '    ' if any(x in name for x in nested) else ''
        print(f'{indent + name:46s} {per_step:8.3f} {per_step / synced:6.1%}'
              f' {N[name] / n_steps:10.2f} {1e3 * T[name] / N[name]:8.3f}')
    print('(indented rows are inside the row above them: expose total, or '
          'the sensor\'s readout)')

    print('\none wavelength of fwd_mdft, ms per call:')
    for name, s in system.sensors.items():
        parts, wshape, fshape = per_wavelength(s, state.opd[s.rows])
        print(f'  {name}: pupil windows {wshape} -> focal {fshape}')
        for k, v in parts.items():
            print(f'    {k:36s} {v:7.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--warm', type=int, default=60)
    args = parser.parse_args()
    main(args.steps, args.warm)
