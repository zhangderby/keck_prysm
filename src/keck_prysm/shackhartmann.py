"""Shack-Hartmann wavefront sensor: one spot per subaperture, and its slopes.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
sections 1.4 and 3.3.

expose(opd, s) -> intensity and measure(image, s) -> signal share their
signatures with every sensor kind (tracker.py).  Each subaperture is one
window of the shared propagation (prop.py); LGS spots are elongated by
lgs.elongate.  run.step accumulates the intensity until a readout, and
detector.read_out bins it, tiles the subapertures into the detector image and
adds noise.  Centroids are centers of gravity in pixels.  Nothing is
written in place: every function returns new arrays (design 1.4).
"""
from dataclasses import dataclass

from prysm.conf import config
from prysm.coordinates import cart_to_polar, make_xy_grid
from prysm.fttools import fftrange
from prysm.mathops import np

from keck_prysm.detector import Detector, band_weights, build_detector
from keck_prysm.lgs import ElongationKernels, build_beacon, elongate
from keck_prysm.opd import aberration_map
from keck_prysm.prop import PropMDFT, build_prop_mdft, focal_shift, fwd_mdft
from keck_prysm.utils import ARCSEC, Array, Function


# ---------------------------------------------------------------- record

@dataclass(frozen=True, slots=True, eq=False)
class ShackHartmann:
    name: str
    rows: slice                 # rows of the shared OPD array: its sources
    expose: Function            # sh_expose
    measure: Function           # sh_measure
    detector: Detector          # pixels (subaps x pix_per_subap), readout
                                # timing, noise
    subaps: int
    pix_per_subap: int
    wvls: tuple[float, ...]     # um, the sensor's band
    weights: tuple[float, ...]  # detected e- per loop step at each wavelength
                                # (unit-power amp)
    method: PropMDFT            # one window per subaperture, row-major (y, x)
    beacon: ElongationKernels | None  # None for an NGS
    field_stop: Array | None    # (N, N) float32, 1 inside the field stop, 0
                                # outside, on every subaperture's window;
                                # None: no field stop
    ncpa: Array                 # (ny, nx) float32, OPD, nm
    centroid_x: Array           # (p,) float32, pixel offsets from subap center
    valid: Array                # (n_sub,) float32, 1 = used, 0 = ignored
    ref_slopes: Array           # (n_src, n_sub, 2) float32, pix


# ---------------------------------------------------------------- expose and measure

def sh_expose(opd, s):
    """Shack-Hartmann spots, one window per subaperture (design 3.3).

    Steps: add NCPA and cut the OPD into subaperture windows; propagate every
    window at every wavelength with s.method's forward propagation (MDFT for
    a PropMDFT) and sum the intensities; blur LGS spots by their elongation
    kernels; apply the field stop, if any.

    Parameters
    ----------
    opd : ndarray
        (n_src, ny, nx) nm, the sensor's rows of the shared OPD
    s : ShackHartmann

    Returns
    -------
    ndarray
        (n_src, n_sub, N, N) float32, e- per focal sample, every
        subaperture's spot after elongation and field stop

    """
    m = s.method
    windows = _subapertures(opd + s.ncpa, s.subaps)
    if isinstance(m, PropMDFT):
        spots = fwd_mdft(windows, s.wvls, s.weights, m)
    else:
        raise TypeError(f'{s.name}: no propagation for {type(m).__name__}')
    if s.beacon is not None:
        spots = elongate(spots, s.beacon)
    if s.field_stop is not None:
        spots = spots * s.field_stop
    return spots


def sh_measure(image, s):
    """Center-of-gravity slopes of every subaperture.

    Invalid subapertures (s.valid == 0) and empty ones read 0.

    Parameters
    ----------
    image : ndarray
        (n_src, n_pix, n_pix) e-, the read-out image (detector.read_out)
    s : ShackHartmann

    Returns
    -------
    ndarray
        (n_src, n_sub, 2) float32, (x, y) pixels minus the reference slopes

    """
    sub = _subapertures(image, s.subaps)              # (n_src, n_sub, p, p)
    flux = sub.sum(axis=(-2, -1))
    lit = (flux > 0) & (s.valid > 0)
    safe = np.where(lit, flux, 1)
    cx = (sub.sum(axis=-2) * s.centroid_x).sum(axis=-1) / safe
    cy = (sub.sum(axis=-1) * s.centroid_x).sum(axis=-1) / safe
    slopes = np.stack([cx, cy], axis=-1) - s.ref_slopes
    return slopes * lit[..., None]


def _subapertures(a, n):
    """(..., n*m, n*m) -> (..., n*n, m, m): n x n windows, row-major (y, x)."""
    *lead, ny, nx = a.shape
    blocks = a.reshape(*lead, n, ny // n, n, nx // n).swapaxes(-3, -2)
    return blocks.reshape(*lead, n * n, ny // n, nx // n)


# ---------------------------------------------------------------- build

def build_shack_hartmann(scfg, cfg, telescope, rows, x, y):
    """Shack-Hartmann with the MDFT method (design 3.3).

    Each subaperture is an m x m block of the pupil grid, propagated by one
    MDFT per wavelength to a p*oversample window, with the reducer folded into
    the effective focal length.  LGS sources get elongation kernels.

    Parameters
    ----------
    scfg : ShackHartmannConfig
    cfg : Config
    telescope : Telescope
    rows : slice
        rows of the shared OPD array, from config.source_rows
    x, y : ndarray
        (n, n) pupil-grid coordinates, mm

    Returns
    -------
    ShackHartmann

    """
    det, k, s = scfg.detector, scfg.oversample, scfg.subaps
    n, n_src, n_sub = telescope.samples, rows.stop - rows.start, s * s
    if n % s:
        raise ValueError(f'{scfg.name}: {n} grid samples do not divide into '
                         f'{s} subapertures')
    m = n // s

    # lenslet pitch on the detector, in pixels
    p_exact = scfg.lenslet_pitch * 1e3 * scfg.reducer_magnification / det.dx
    p = round(p_exact)
    if abs(p - p_exact) > 1e-6 or det.samples != s * p:
        raise ValueError(f'{scfg.name}: {p_exact:g} pixels per lenslet and '
                         f'{det.samples} pixels across do not match {s} '
                         f'subapertures')
    n_focal = p * k
    focal_dx = det.dx / k
    shift = focal_shift(n_focal, focal_dx)

    # effective focal length in telescope pupil coordinates (design 3.3)
    efl = (scfg.reducer_magnification * scfg.lenslet_efl
           * cfg.telescope.pupil_diameter / scfg.pupil_diameter)
    um_per_arcsec = efl * 1e3 * ARCSEC
    wvls, weights = band_weights(scfg, cfg, telescope)
    fill = telescope.pupil.reshape(s, m, s, m).sum(axis=(1, 3)) / (m * m)
    valid = (fill.ravel() >= scfg.min_illumination).astype(config.precision)

    # circular field stop on each window, in detector um; None: no stop
    field_stop = None
    if scfg.field_stop is not None:
        fx, fy = make_xy_grid(n_focal, dx=focal_dx)
        fr, _ = cart_to_polar(fx + shift, fy + shift)
        field_stop = (fr <= scfg.field_stop / 2 * um_per_arcsec
                      ).astype(config.precision)

    f32 = config.precision
    beacon = build_beacon(scfg, cfg, rows, s, m, telescope.dx, n_focal,
                          focal_dx / um_per_arcsec)

    return ShackHartmann(
        name=scfg.name, rows=rows, expose=sh_expose, measure=sh_measure,
        detector=build_detector(scfg, cfg,
                                pixel_scale=det.dx / um_per_arcsec),
        subaps=s, pix_per_subap=p, wvls=wvls, weights=weights,
        method=build_prop_mdft(telescope, windows=s, efl=efl,
                               pixel_dx=det.dx, pixels=p, oversample=k,
                               wvls=wvls),
        beacon=beacon, field_stop=field_stop,
        ncpa=aberration_map(scfg.ncpa, x, y, telescope.pupil,
                            cfg.telescope.pupil_diameter),
        centroid_x=(fftrange(p, dtype=f32) + (0.5 if p % 2 == 0 else 0.0)),
        valid=valid,
        ref_slopes=np.zeros((n_src, n_sub, 2), dtype=f32))
