"""Static OPD maps: PSD-generated surface errors, Zernike modes and segment
errors.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
section 1.4.  abc_psd_2d, von_karman_psd_2d and psd_to_opd are the project
owner's (formerly psd.py).

Units follow prysm: pupil coordinates in mm, OPD in nm; PSD frequencies in
cycles/m.
"""
import math

from prysm.conf import config
from prysm.coordinates import cart_to_polar
from prysm.mathops import np
from prysm.polynomials.fitting import sum_of_2d_modes
from prysm.polynomials.zernike import noll_to_nm, zernike_nm_seq

from keck_prysm.utils import grid_spacing


# ---------------------------------------------------------------- PSD

def abc_psd_2d(samples, dx, a, b, c):
    
    df = 1 / (samples * dx / 1e3) # 1/m
    fx = (df * (np.arange(-samples / 2, samples / 2, 1) + 0.5))
    fx, fy = np.meshgrid(fx, fx)
    fr = np.sqrt(fx ** 2 + fy ** 2)

    psd = a / ((1 + ((fr / b) ** 2)) ** (c / 2.))

    return psd, fr


def von_karman_psd_2d(samples, dx, norm, index, outer_scale, inner_scale, surf_rough):

    df = 1 / (samples * dx / 1e3) # 1/m
    fx = (df * (np.arange(-samples / 2, samples / 2, 1) + 0.5))
    fx, fy = np.meshgrid(fx, fx)
    fr = np.sqrt(fx ** 2 + fy ** 2)

    denom = ((1 / outer_scale) ** 2 + fr ** 2) ** (index / 2)
    psd = ((norm / denom) * np.exp(-((fr / inner_scale) ** 2))) + surf_rough

    return psd, fr


def psd_to_opd(psd, seed=727):

    samples = psd.shape[0]

    rng = np.random.RandomState(seed=seed)
    random_phase = rng.rand(samples, samples) * (2 * math.pi) - math.pi

    psd_noisy = np.sqrt(psd) * np.exp(1.0j * random_phase)

    opd = samples ** 2 * np.fft.ifftshift(np.fft.ifft2(np.fft.ifftshift(psd_noisy))).real
    opd -= np.mean(opd)

    return opd


# ---------------------------------------------------------------- aberration maps

def aberration_map(acfg, x, y, pupil, diameter):
    """Static OPD map from an AberrationConfig, nm.

    PSD map (von_karman_psd_2d, psd_to_opd) plus Zernike modes
    normalized to unit RMS on the circle of the given diameter; piston, tip
    and tilt are then removed over the pupil (weighted by its transmission).

    Returns
    -------
    ndarray
        (n, n) float32, nm
    """
    n = x.shape[-1]
    dx = grid_spacing(x)
    psd, _ = von_karman_psd_2d(samples=n, dx=dx, norm=acfg.norm,
                               index=acfg.index, outer_scale=acfg.outer_scale,
                               inner_scale=acfg.inner_scale,
                               surf_rough=acfg.surf_rough)
    opd = psd_to_opd(psd, seed=acfg.seed).astype(config.precision)

    if acfg.noll:
        if len(acfg.noll) != len(acfg.coefs):
            raise ValueError('noll and coefs need one entry per mode')
        r, t = cart_to_polar(x, y)
        modes = zernike_nm_seq([noll_to_nm(j) for j in acfg.noll],
                               r / (diameter / 2), t)
        opd = opd + sum_of_2d_modes(modes, np.asarray(acfg.coefs,
                                                      dtype=modes.dtype))
    return _remove_ptt(opd, x, y, pupil)


def _remove_ptt(opd, x, y, weight):
    """Remove the weighted least-squares piston, tip and tilt."""
    basis = np.stack([np.ones_like(x), x, y]).astype(np.float64)
    weighted = basis * weight
    gram = np.tensordot(weighted, basis, axes=([1, 2], [1, 2]))
    proj = np.tensordot(weighted, opd.astype(np.float64), axes=([1, 2], [0, 1]))
    c = np.linalg.solve(gram, proj)
    return (opd - np.tensordot(c, basis, axes=(0, 0))).astype(config.precision)


# ---------------------------------------------------------------- segments

def segment_coefs(tcfg, pupil, windows, bases):
    """Segment piston errors as segment-mode coefficients.

    One uniform random piston per segment; the mean over the pupil is removed
    and the result scaled to segment_piston RMS over the pupil, both applied
    to the coefficients so compose_segments reproduces the map exactly.

    Returns
    -------
    ndarray
        (n_segment, 4) float32, nm RMS over each segment; only piston is
        nonzero
    """
    n_seg, n_modes = len(bases), bases[0].shape[0]
    coefs = np.zeros((n_seg, n_modes), dtype=config.precision)
    piston = np.random.default_rng(tcfg.segment_seed).uniform(-1, 1, n_seg)
    coefs[:, 0] = piston.astype(config.precision)

    # piston modes are 1 on their segment, so the map's pupil mean and RMS
    # follow directly from the coefficients' map
    seg = compose_segments(coefs, windows, bases, pupil.shape[-1])
    weight = float(pupil.sum())
    mean = float((seg * pupil).sum()) / weight
    rms = math.sqrt(float((pupil * (seg - mean) ** 2).sum()) / weight)
    coefs[:, 0] = (coefs[:, 0] - mean) * (tcfg.segment_piston / rms)
    return coefs


def compose_segments(coefs, windows, bases, dim):
    """Sum per-segment modes into a full-size map, e.g. an OPD.

    Parameters
    ----------
    coefs : ndarray
        shape (36, 4), coefficients for each segment and mode
    windows : list of tuple of slice
        from keck_primary
    bases : list of ndarray
        from keck_primary
    dim : tuple of int
        dimensions of the output, (dim, dim)

    Returns
    -------
    ndarray
        sum of the weighted modes

    """
    out = np.zeros((dim, dim), dtype=bases[0].dtype)
    for win, base, c in zip(windows, bases, coefs):
        out[win] += sum_of_2d_modes(base, c)
    return out
