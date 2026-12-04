"""Propagation from pupil windows to oversampled focal windows, shared by
every sensor kind.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
sections 1.4, 3.3 and 3.5.

Every sensor holds a propagation method record (its method field), and its
expose calls the forward propagation of that record's type: a PropMDFT runs
fwd_mdft, which uses prysm's Wavefront and MDFT focus (prepare_executor,
focus_dft).  A new method adds its record, a fwd_* function and a builder.
A tracker is the one-window case of a Shack-Hartmann.

Units follow prysm: pupil coordinates in mm, focal-plane coordinates in um,
wavelengths in um, OPD in nm.
"""
import math
from dataclasses import dataclass

from prysm.conf import config
from prysm.mathops import np
from prysm.propagation.dft import focus_dft, prepare_executor
from prysm.propagation.wavefront import Wavefront

from keck_prysm.utils import Array


# ---------------------------------------------------------------- MDFT

@dataclass(frozen=True, slots=True, eq=False)
class PropMDFT:
    """Pupil windows to oversampled focal windows by MDFT (design 3.3, 3.5).

    A tracker has one window (the whole pupil grid), a Shack-Hartmann one
    per subaperture.  All windows share their sampling, so one prysm MDFT
    executor per wavelength serves them all (fwd_mdft).  The
    wavelengths and weights belong to the sensor (its wvls and weights);
    executors[i] is built for the sensor's wvls[i].
    m: pupil samples across a window; N = p * oversample: focal samples
    across a window of p pixels.
    """
    oversample: int             # focal samples per pixel
    executors: tuple            # per wavelength of the sensor, prysm MDFT
                                # executor
                                # (prysm.propagation.dft.prepare_executor)
    amp: Array                  # (n_win, m, m) float32, unit power over the
                                # full pupil


def fwd_mdft(opd, wvls, weights, prop):
    """Oversampled focal intensity of every pupil window, summed over wavelength.

    Parameters
    ----------
    opd : ndarray
        (n_src, n_win, m, m) nm, the OPD of every window
    wvls : tuple of float
        the sensor's wavelengths, um
    weights : tuple of float
        detected e- per loop step at each wavelength
    prop : PropMDFT
        built for these wavelengths (one executor each)

    Returns
    -------
    ndarray
        (n_src, n_win, N, N) float32, e- per focal sample

    """
    image = 0
    for wvl, executor, weight in zip(wvls, prop.executors, weights):
        wf = Wavefront.from_amp_and_phase(prop.amp, opd, wvl, dx=None)
        image = image + weight * np.abs(focus_dft(wf.data, executor)) ** 2
    return image


# ---------------------------------------------------------------- build

def build_prop_mdft(telescope, windows, efl, pixel_dx, pixels, oversample,
                    wvls):
    """MDFT propagation record for windows x windows pupil windows.

    The pupil grid is cut into windows x windows square windows (1: the whole
    grid), each imaged onto pixels x pixels detector pixels sampled
    oversample times per pixel.

    Parameters
    ----------
    telescope : Telescope
    windows : int
        windows across the pupil grid; must divide its samples
    efl : float
        effective focal length in telescope pupil coordinates, mm
    pixel_dx : float
        detector pixel pitch, um
    pixels : int
        pixels across one window's image
    oversample : int
        focal samples per pixel
    wvls : tuple of float
        the sensor's wavelengths, um; one executor is built for each

    Returns
    -------
    PropMDFT

    """
    n = telescope.samples
    m = n // windows
    n_focal = pixels * oversample
    focal_dx = pixel_dx / oversample
    shift = focal_shift(n_focal, focal_dx)
    executors = tuple(prepare_executor(pupil_dx=telescope.dx, pupil_samples=m,
                                       focal_dx=focal_dx, focal_samples=n_focal,
                                       wavelength=w, efl=efl,
                                       focal_shift=(shift, shift), kind='mdft')
                      for w in wvls)
    return PropMDFT(
        oversample=oversample, executors=executors,
        amp=_subapertures(_unit_power(telescope.pupil), windows, m))


def _unit_power(pupil):
    """Pupil amplitude with unit total power (design 1.4)."""
    return (pupil / math.sqrt(float((pupil ** 2).sum()))
            ).astype(config.precision)


def _subapertures(field, s, m):
    """(n, n) -> (s*s, m, m) blocks, row-major over (y, x) subapertures."""
    return np.ascontiguousarray(
        field.reshape(s, m, s, m).transpose(0, 2, 1, 3).reshape(s * s, m, m))


def focal_shift(n_focal, focal_dx):
    """Shift that puts pixel edges, not sample centers, on the window axes.

    fftrange puts a sample at the center; with an even number of samples the
    center should fall between two pixels, so the grid moves half a sample.
    """
    return focal_dx / 2 if n_focal % 2 == 0 else 0.0
