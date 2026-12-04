"""Detectors: readout timing, photometry and readout noise, shared by every
sensor kind.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
section 1.4.

A sensor's expose returns the oversampled focal intensity of one loop step,
e- per focal sample.  run.step accumulates it until a readout, where
read_out bins it to pixels, tiles the windows into the detector image and
adds the detector's noise; the sensor's measure then turns that image into
its signal.  band_weights gives the e- per loop step at each wavelength that
expose scales its intensity by (source flux, collecting area, QE).

References
----------
Basden, Haniff & Mackay 2003, MNRAS 345, 985 (EMCCD excess noise)
"""
import csv
import math
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from prysm.detector import bindown

from keck_prysm.config import LGSConfig, source_rows

DATA_DIR = Path(__file__).with_name('data')


# ---------------------------------------------------------------- record

@dataclass(frozen=True, slots=True, eq=False)
class Detector:
    pixels: int                 # pixels across
    pixel_scale: float          # arcsec per pixel, on sky (host)
    steps_per_readout: Fraction  # loop steps per readout, loop_rate /
                                # readout_rate exactly (host); >= 1, may be
                                # fractional (run.readout_fraction)
    read_noise: float           # e- RMS
    excess_noise: float         # shot-noise variance factor: 2 for an EMCCD
                                # at high gain, else 1
    dark: float                 # e-/pix per readout
    sky: float                  # e-/pix per readout; 0 for now (open item 13)


# ---------------------------------------------------------------- read out

def read_out(frame, det, oversample, rng):
    """Detector image of the light accumulated since the last readout.

    The oversampled intensity is binned to pixels and its windows tiled into
    the detector image (one window for a tracker, one per subaperture,
    row-major (y, x), for a Shack-Hartmann).  Shot noise on signal, sky and
    dark charge (Poisson) is multiplied by an EMCCD's excess noise factor
    F^2 = det.excess_noise through a gamma draw that keeps the mean and
    multiplies the variance by F^2 (Basden, Haniff & Mackay 2003); Gaussian
    read noise is added once.  The mean dark charge is subtracted, as the
    real-time controller subtracts its background.

    Parameters
    ----------
    frame : ndarray
        (n_src, n_win, N, N) e- per focal sample, N = p * oversample
    det : Detector
    oversample : int
        focal samples per pixel
    rng : Generator

    Returns
    -------
    ndarray
        (n_src, n_pix, n_pix) float32, e-

    """
    pixels = bindown(frame, (1, 1, oversample, oversample), mode='sum')
    image = _tile(pixels, math.isqrt(pixels.shape[-3]))
    counts = rng.poisson(image + det.sky + det.dark).astype(image.dtype)
    excess = det.excess_noise - 1
    if excess > 0:
        counts = rng.gamma(counts / excess, excess).astype(image.dtype)
    noise = det.read_noise * rng.standard_normal(image.shape, dtype=image.dtype)
    return counts + noise - det.dark


def _tile(blocks, n):
    """(..., n*n, p, p) -> (..., n*p, n*p): windows row-major (y, x) into one
    image (the inverse of shackhartmann._subapertures)."""
    *lead, _, py, px = blocks.shape
    tiles = blocks.reshape(*lead, n, n, py, px).swapaxes(-3, -2)
    return tiles.reshape(*lead, n * py, n * px)


# ---------------------------------------------------------------- build

def build_detector(scfg, cfg, pixel_scale):
    """Detector record of a sensor.

    Parameters
    ----------
    scfg : TrackerConfig or ShackHartmannConfig
        its detector table and readout_rate
    cfg : Config
    pixel_scale : float
        arcsec per pixel on sky, from the sensor's focal length

    Returns
    -------
    Detector

    """
    det = scfg.detector
    return Detector(pixels=det.samples, pixel_scale=pixel_scale,
                    steps_per_readout=_steps_per_readout(scfg, cfg),
                    read_noise=det.read_noise,
                    excess_noise=det.excess_noise,
                    dark=det.dark_current / scfg.readout_rate, sky=0.0)


def _steps_per_readout(scfg, cfg):
    """Loop steps per readout, loop_rate / readout_rate, as an exact Fraction
    so that run.readout_fraction schedules readouts without rounding error."""
    if not 0 < scfg.readout_rate <= cfg.loop_rate:
        raise ValueError(f'{scfg.name}: readout_rate {scfg.readout_rate} Hz '
                         f'must be positive and at most loop_rate '
                         f'{cfg.loop_rate} Hz')
    return Fraction(cfg.loop_rate) / Fraction(scfg.readout_rate)


# ---------------------------------------------------------------- photometry

def band_weights(scfg, cfg, telescope):
    """Detected electrons per loop step at each wavelength (design 1.4).

    w_j = A dt F f T QE(lambda_j) [x d lambda_j for an NGS], with A the
    collecting area seen by the unit-power amplitude.  All of a sensor's
    sources must have the same flux.

    Returns
    -------
    wvls : tuple of float
        um, the sensor's band
    weights : tuple of float
        e- per loop step at each wavelength

    """
    sources = tuple(cfg.sources.values())[source_rows(cfg)[scfg.name]]
    kinds = {type(g) for g in sources}
    fluxes = {g.reference_flux * 10 ** (-0.4 * (g.magnitude
                                                 - g.reference_magnitude))
              for g in sources}
    if len(kinds) > 1 or len(fluxes) > 1:
        raise ValueError(f'{scfg.name}: its sources must be of one kind and '
                         f'have the same flux')
    flux = fluxes.pop()
    line = kinds.pop() is LGSConfig
    if line and scfg.spectrum.samples != (1,):
        raise ValueError(f'{scfg.name}: an LGS is a single line; use one '
                         f'sub-band with samples = [1]')

    area = float((telescope.pupil ** 2).sum()) * telescope.dx ** 2 / 1e6  # m^2
    scale = (area * flux / cfg.loop_rate * scfg.light_fraction
             * scfg.optics_throughput)
    wvls, widths = _wavelengths(scfg.spectrum, scfg.name)
    qe = _qe_curve(scfg.detector.qe_file)
    weights = tuple(scale * qe(w) * (1.0 if line else dw)
                    for w, dw in zip(wvls, widths))
    return wvls, weights


def _wavelengths(spectrum, name):
    """Wavelengths (um) and their quadrature widths (um) as host floats.

    Each sub-band is sampled on its own with trapezoid widths (one sample: its
    center, with the full width), and the sub-bands are joined in order, so
    nothing is sampled or weighted in the gaps between them.
    """
    lows, highs, ks = spectrum.low, spectrum.high, spectrum.samples
    if not len(lows) == len(highs) == len(ks) >= 1:
        raise ValueError(f'{name}: spectrum low, high and samples need one '
                         f'entry per sub-band')
    for i, (lo, hi, k) in enumerate(zip(lows, highs, ks)):
        if not (lo <= hi and k >= 1 and (k == 1 or lo < hi)):
            raise ValueError(f'{name}: sub-band {i} needs low <= high and '
                             f'samples >= 1 (low < high for more than one)')
        if i and lo < highs[i - 1]:
            raise ValueError(f'{name}: sub-bands must be in increasing order '
                             f'and must not overlap')
    wvls, widths = [], []
    for lo, hi, k in zip(lows, highs, ks):
        if k == 1:
            wvls.append((lo + hi) / 2)
            widths.append(hi - lo)
            continue
        step = (hi - lo) / (k - 1)
        wvls += [lo + i * step for i in range(k)]
        widths += [step / 2 if i in (0, k - 1) else step for i in range(k)]
    return tuple(wvls), tuple(widths)


def _qe_curve(name):
    """Linear interpolation of a QE file in data/ (nm, percent) -> fraction."""
    with open(DATA_DIR / name, newline='') as f:
        rows = list(csv.reader(f))[1:]
    wl = [float(r[0]) / 1e3 for r in rows]  # um
    qe = [float(r[1]) / 100 for r in rows]

    def at(w):
        if not wl[0] <= w <= wl[-1]:
            raise ValueError(f'{name}: no QE data at {w} um')
        i = min(max(bisect_left(wl, w), 1), len(wl) - 1)
        t = (w - wl[i - 1]) / (wl[i] - wl[i - 1])
        return qe[i - 1] + t * (qe[i] - qe[i - 1])
    return at
