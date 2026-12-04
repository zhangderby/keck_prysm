"""Speed and accuracy of tracker exposure options on the GPU (design 1.4).

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner.

Times one noiseless tracker exposure (tracker.tracker_expose, without the
detector) for several options and compares each frame's center of gravity
and flux with a reference of 13 + 37 wavelengths (0.4-0.565 and
0.615-1.0965 um, about 0.014 um apart), oversample 65 (Nyquist at 0.4 um
needs >= 45) and the full pupil grid.  Options:

    wavelengths   samples of each tracker sub-band (the spectrum's samples)
    oversample    focal samples per detector pixel before binning
    pupil bin     pupil OPD and amplitude averaged down by this factor
                  before the MDFT (the pupil sample grows to match)
    prysm calls   Wavefront.from_amp_and_phase + focus_dft, allocating every
                  product (the tracker_expose before 2026-12-01)
    TF32          CuPy TF32 matmuls (CUPY_TF32=1), run in its own process

Test wavefronts: telescope OPD + tracker NCPA + a (0.07", 0.03") tilt
("static"), plus 10 % ("residual") and 100 % ("seeing") of a KAON 1303
atmosphere sample for three seeds.  The table reports the worst centroid
error over all cases, in mas, and the worst flux change.

Usage (from the repo root):

    .venv/bin/python benchmarks/bench_tracker_options.py
    .venv/bin/python benchmarks/bench_tracker_options.py --set combos --tf32

Result of 2026-12-01 (RTX 5090, shared with another job; 0.59-0.96 um band,
reference 25 wavelengths and oversample 33): 7 wavelengths + oversample 17 +
preallocated buffers adopted, 12.2 -> 2.0 ms per exposure, worst centroid
change 0.13 mas; see design_notes.md section 1.4.  Rerun 2026-12-04 for the
notched 0.4-0.565 + 0.615-1.0965 um band (variants and reference above).

This is a benchmark, not model code, so it uses CuPy directly for timing and
synchronization.
"""
import argparse
import dataclasses
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings

REFERENCE = 'reference (13+37 wvl, oversample 65)'
REF_OPTS = dict(samples=(13, 37), k=65)

SETS = {
    'single': {
        'prysm calls': dict(REF_OPTS, buffers=False),
        **{f'{a}+{b} wavelengths': dict(REF_OPTS, samples=(a, b))
           for a, b in ((7, 19), (5, 13), (4, 9), (3, 7), (2, 5), (2, 3))},
        **{f'oversample {k}': dict(REF_OPTS, k=k) for k in (45, 33, 25, 17)},
        'pupil bin 2': dict(REF_OPTS, pbin=2),
    },
    'combos': {
        **{f'4+9 wvl + oversample {k}': dict(samples=(4, 9), k=k)
           for k in (17, 25, 33, 45)},
        **{f'3+7 wvl + oversample {k}': dict(samples=(3, 7), k=k)
           for k in (17, 25, 33)},
        '5+13 wvl + oversample 25': dict(samples=(5, 13), k=25),
    },
}


def run(variants, out_path):
    """Time every variant on the test wavefronts; save frames to out_path."""
    warnings.filterwarnings('ignore')
    from prysm.conf import config
    from prysm.mathops import np, set_backend_to_cupy
    config.precision = 32
    set_backend_to_cupy()
    import cupy as cp
    import numpy
    from prysm.coordinates import make_xy_grid
    from prysm.detector import bindown
    from prysm.propagation.dft import focus_dft, prepare_executor
    from prysm.propagation.wavefront import Wavefront

    from keck_prysm.atmosphere import build_atmosphere, sample_atmosphere
    from keck_prysm.config import build_system, grid_diameter, load_config
    from keck_prysm.prop import _unit_power, focal_shift
    from keck_prysm.detector import band_weights

    sync = cp.cuda.Device().synchronize
    cfg = load_config()
    system = build_system(dataclasses.replace(cfg, atmosphere=None))
    trk = system.sensors['tracker']
    tcfg = cfg.sensors['tracker']
    tel = system.telescope
    n_pix, dx = tcfg.detector.samples, tcfg.detector.dx

    # test wavefronts, OPD nm
    x, y = make_xy_grid(cfg.samples, diameter=grid_diameter(cfg))
    nm_per_mm_arcsec = math.pi / 180 / 3600 * 1e6
    static = tel.opd + trk.ncpa + (x * 0.07 + y * 0.03) * nm_per_mm_arcsec
    cases = {'static': static}
    for seed in (11, 12, 13):
        atm = build_atmosphere(dataclasses.replace(cfg.atmosphere, seed=seed),
                               cfg, x, y)
        turb = sample_atmosphere(atm.layers, atm.los, 0.0)[0]
        cases[f'residual {seed}'] = static + 0.1 * turb
        cases[f'seeing {seed}'] = static + turb
        del atm
    cp.get_default_memory_pool().free_all_blocks()

    def setup(samples=(4, 9), k=17, pbin=1, buffers=True):
        """expose(opd) -> (n_pix, n_pix) noiseless frame, e-."""
        scfg = dataclasses.replace(
            tcfg, oversample=k,
            spectrum=dataclasses.replace(tcfg.spectrum, samples=samples))
        wvls, weights = band_weights(scfg, cfg, tel)
        amp = (trk.method.amp[0] if pbin == 1
               else _unit_power(bindown(tel.pupil, pbin, mode='avg')))
        n = amp.shape[-1]
        n_focal, focal_dx = n_pix * k, dx / k
        shift = focal_shift(n_focal, focal_dx)
        exs = [prepare_executor(pupil_dx=tel.dx * pbin, pupil_samples=n,
                                focal_dx=focal_dx, focal_samples=n_focal,
                                wavelength=w, efl=tcfg.efl,
                                focal_shift=(shift, shift), kind='mdft')
               for w in wvls]

        def pupil(opd):
            return opd if pbin == 1 else bindown(opd, pbin, mode='avg')

        if not buffers:
            def expose(opd):
                o, image = pupil(opd), 0
                for w, ex, wt in zip(wvls, exs, weights):
                    wf = Wavefront.from_amp_and_phase(amplitude=amp, phase=o,
                                                      wavelength=w, dx=None)
                    image = image + wt * np.abs(focus_dft(wf.data, ex)) ** 2
                return bindown(image, k, mode='sum')
            return expose

        # as tracker.tracker_expose
        ey = [ex.Ey * ex.norm for ex in exs]
        ex_t = [cp.ascontiguousarray(ex.Ex.T) for ex in exs]
        field = cp.empty((n, n), dtype=cp.complex64)
        left = cp.empty((n_focal, n), dtype=cp.complex64)
        focal = cp.empty((n_focal, n_focal), dtype=cp.complex64)
        power = cp.empty((n_focal, n_focal), dtype=cp.float32)
        image = cp.empty((n_focal, n_focal), dtype=cp.float32)

        def expose(opd):
            o = pupil(opd)
            image.fill(0)
            for w, a, b, wt in zip(wvls, ey, ex_t, weights):
                cp.multiply(o, 2j * math.pi / (w * 1e3), out=field)
                cp.exp(field, out=field)
                cp.multiply(field, amp, out=field)
                cp.matmul(a, field, out=left)
                cp.matmul(left, b, out=focal)
                cp.abs(focal, out=power)
                cp.square(power, out=power)
                cp.multiply(power, wt, out=power)
                cp.add(image, power, out=image)
            return bindown(image, k, mode='sum')
        return expose

    def timed(expose, opd, reps=10):
        expose(opd)
        sync()
        t = time.perf_counter()
        for _ in range(reps):
            expose(opd)
        sync()
        return 1e3 * (time.perf_counter() - t) / reps

    tf32 = os.environ.get('CUPY_TF32', '0') == '1'
    saved = {}
    for i, (name, opts) in enumerate(variants.items()):
        expose = setup(**opts)
        ms = timed(expose, static)
        saved[f'time|{i}'] = ms
        for c, o in cases.items():
            saved[f'frame|{i}|{c}'] = cp.asnumpy(expose(o))
        del expose
        cp.get_default_memory_pool().free_all_blocks()
        print(f'{"[TF32] " if tf32 else ""}{name}: {ms:.2f} ms', flush=True)
    pixel_mas = dx * 1e-3 / tcfg.efl * 180 / math.pi * 3600e3
    numpy.savez(out_path, names=list(variants), cases=list(cases),
                pixel_mas=pixel_mas, **saved)


def child(variants, out_path, tf32=False):
    """Run variants in a fresh process (clean GPU memory, TF32 switch)."""
    env = dict(os.environ, CUPY_TF32='1' if tf32 else '0')
    subprocess.run([sys.executable, '-W', 'ignore', __file__, '--child',
                    out_path, '--names', *variants], env=env, check=True)


def table(paths):
    """Print time, worst centroid error and flux change vs the reference."""
    import numpy
    rows = []
    for path, prefix in paths:
        d = numpy.load(path)
        for i, name in enumerate(d['names']):
            frames = {c: d[f'frame|{i}|{c}'] for c in d['cases']}
            rows.append((prefix + str(name), float(d[f'time|{i}']), frames))
        pixel_mas = float(d['pixel_mas'])
    ref = next(r for r in rows if r[0] == REFERENCE)[2]

    def cog(im):
        c = numpy.arange(im.shape[-1]) - (im.shape[-1] - 1) / 2
        f = im.sum()
        return (im.sum(0) * c).sum() / f, (im.sum(1) * c).sum() / f

    print(f'\n{"option":40s} {"ms":>7s} {"worst cog, mas":>15s} '
          f'{"worst flux":>11s}')
    for name, ms, frames in rows:
        err = max(math.hypot(*(numpy.subtract(cog(frames[c]), cog(ref[c]))))
                  for c in ref) * pixel_mas
        flux = max((frames[c].sum() / ref[c].sum() - 1 for c in ref), key=abs)
        print(f'{name:40s} {ms:7.2f} {err:15.3f} {100 * flux:+10.2f}%')


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--set', choices=[*SETS, 'all'], default='all')
    parser.add_argument('--tf32', action='store_true',
                        help='also run the reference with TF32 matmuls')
    parser.add_argument('--child', help=argparse.SUPPRESS)
    parser.add_argument('--names', nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args()

    every = {REFERENCE: REF_OPTS,
             **{k: v for s in SETS.values() for k, v in s.items()}}
    if args.child:
        run({n: every[n] for n in args.names}, args.child)
        return

    chosen = {REFERENCE: REF_OPTS}
    for name in (SETS if args.set == 'all' else [args.set]):
        chosen.update(SETS[name])
    with tempfile.TemporaryDirectory() as tmp:
        paths = [(os.path.join(tmp, 'fp32.npz'), '')]
        child(chosen, paths[0][0])
        if args.tf32:
            paths.append((os.path.join(tmp, 'tf32.npz'), '[TF32] '))
            child({REFERENCE: REF_OPTS}, paths[1][0], tf32=True)
        table(paths)


if __name__ == '__main__':
    main()
