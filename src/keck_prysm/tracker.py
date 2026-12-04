"""Tip-tilt tracker: full-pupil image on a small detector, and its centroid.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
sections 1.4 and 3.3.

Every sensor kind provides two functions that share one signature, so
run.step treats all sensors alike:

    expose(opd, s) -> intensity
        this step's light: the oversampled focal intensity of every window,
        (n_src, n_win, N, N) e- per focal sample; a tracker has one window
    measure(image, s) -> signal
        at readout: the signal from the noisy detector image made by
        detector.read_out

opd is the sensor's rows of the shared OPD array, (n_src, ny, nx) nm; it is a
view and must not be modified.  s is the sensor's record.  run.step
accumulates the intensity until a readout and reads it out with
detector.read_out (binning, tiling, noise).  Propagation is shared
(prop.py): expose calls the forward propagation of its method record's type,
prop.fwd_mdft for a PropMDFT; a new method adds a branch here.  Nothing is
written in place: every function returns new arrays (design 1.4).
"""
from dataclasses import dataclass

from prysm.fttools import fftrange
from prysm.mathops import np

from keck_prysm.detector import Detector, band_weights, build_detector
from keck_prysm.opd import aberration_map
from keck_prysm.prop import PropMDFT, build_prop_mdft, fwd_mdft
from keck_prysm.utils import ARCSEC, Array, Function


# ---------------------------------------------------------------- record

@dataclass(frozen=True, slots=True, eq=False)
class Tracker:
    name: str
    rows: slice                 # rows of the shared OPD array: its sources
    expose: Function            # tracker_expose
    measure: Function           # tracker_measure
    detector: Detector          # pixels, readout timing, noise
    wvls: tuple[float, ...]     # um, the sensor's band
    weights: tuple[float, ...]  # detected e- per loop step at each wavelength
                                # (unit-power amp)
    method: PropMDFT            # one window: the whole pupil grid
    ncpa: Array                 # (ny, nx) float32, OPD, nm


# ---------------------------------------------------------------- expose and measure

def tracker_expose(opd, s):
    """Full-pupil focal intensity, summed over wavelength.

    Parameters
    ----------
    opd : ndarray
        (n_src, ny, nx) nm, the sensor's rows of the shared OPD
    s : Tracker

    Returns
    -------
    ndarray
        (n_src, 1, N, N) float32, e- per focal sample

    """
    m = s.method
    window = (opd + s.ncpa)[:, None]                   # one window
    if isinstance(m, PropMDFT):
        return fwd_mdft(window, s.wvls, s.weights, m)
    raise TypeError(f'{s.name}: no propagation for {type(m).__name__}')


def tracker_measure(image, s):
    """Center of gravity of the tracker image.

    Parameters
    ----------
    image : ndarray
        (n_src, n_pix, n_pix) e-, the read-out image (detector.read_out)
    s : Tracker

    Returns
    -------
    ndarray
        (n_src, 2) float32, (x, y) pixels from the frame center

    """
    n_pix = image.shape[-1]
    c = fftrange(n_pix, dtype=image.dtype) + (0.5 if n_pix % 2 == 0 else 0.0)
    flux = image.sum(axis=(-2, -1))
    cx = (image.sum(axis=-2) * c).sum(axis=-1) / flux
    cy = (image.sum(axis=-1) * c).sum(axis=-1) / flux
    return np.stack([cx, cy], axis=-1)


# ---------------------------------------------------------------- build

def build_tracker(scfg, cfg, telescope, rows, x, y):
    """Tip-tilt sensor: full-pupil MDFT image on a small detector.

    Parameters
    ----------
    scfg : TrackerConfig
    cfg : Config
    telescope : Telescope
    rows : slice
        rows of the shared OPD array, from config.source_rows
    x, y : ndarray
        (n, n) pupil-grid coordinates, mm

    Returns
    -------
    Tracker

    """
    det, k = scfg.detector, scfg.oversample
    wvls, weights = band_weights(scfg, cfg, telescope)
    return Tracker(
        name=scfg.name, rows=rows, expose=tracker_expose,
        measure=tracker_measure,
        detector=build_detector(scfg, cfg,
                                pixel_scale=det.dx / (scfg.efl * 1e3 * ARCSEC)),
        wvls=wvls, weights=weights,
        method=build_prop_mdft(telescope, windows=1, efl=scfg.efl,
                               pixel_dx=det.dx, pixels=det.samples,
                               oversample=k, wvls=wvls),
        ncpa=aberration_map(scfg.ncpa, x, y, telescope.pupil,
                            cfg.telescope.pupil_diameter))
