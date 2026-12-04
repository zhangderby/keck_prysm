"""LGS sodium beacon: sodium profile, spot-elongation kernels and their
convolution with the Shack-Hartmann spots.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic)
at the request of the project owner; design in docs/design/design_notes.md,
sections 2.2 and 2.3.

Units: altitudes and heights in m, angles on sky in arcsec, pupil
coordinates in mm (prysm convention).  Heights are measured from the
telescope at zenith, as in atmosphere.los_coordinates.

References
----------
Brown, Fedrigo & van der Werf 2004, arXiv:astro-ph/0407445 (sodium beacon)
COMPASS ``shesha/init/lgs_init.py`` (elongation kernels)
    https://github.com/ANR-COMPASS/shesha
Pfrommer & Hickson 2014, A&A 565, A102 (sodium centroid statistics)
"""
import math
from dataclasses import dataclass

from prysm.conf import config
from prysm.fttools import crop_center, fftrange, pad2d
from prysm.mathops import fft, np

from keck_prysm.config import LGSConfig
from keck_prysm.utils import ARCSEC, Array

# W. M. Keck Observatory, Maunakea summit, m above sea level
KECK_ALTITUDE = 4145.0


# ---------------------------------------------------------------- record

@dataclass(frozen=True, slots=True, eq=False)
class ElongationKernels:        # used with PropMDFT
    kernel_ft: Array            # (n_sub, 2N, N + 1) complex64, rfft2 of the
                                # zero-padded kernels, centered on the
                                # origin, N = p*oversample; a leading n_src
                                # axis if launch points differ


# ---------------------------------------------------------------- sodium profile

def sodium_profile(centroids=(90e3,), fwhms=(10e3,), weights=(1.0,),
                   altitudes=None, n=201):
    """Sodium density profile as a sum of Gaussians.

    The default is a single Gaussian at 90 km above sea level with 10 km
    FWHM, typical of long-term lidar statistics (mean centroid 90.8 km;
    Pfrommer & Hickson 2014).  No Maunakea-specific peer-reviewed profile was
    found; pass measured arrays directly where available.

    Parameters
    ----------
    centroids : sequence of float
        center altitude of each component, m above sea level
    fwhms : sequence of float
        FWHM of each component, m
    weights : sequence of float
        relative peak density of each component
    altitudes : ndarray, optional
        altitudes to evaluate at, m above sea level; by default n samples
        spanning 2 FWHM beyond the outermost components
    n : int
        number of samples when altitudes is None

    Returns
    -------
    altitudes : ndarray
        m above sea level
    densities : ndarray
        relative density, sums to 1

    """
    if altitudes is None:
        lo = min(c - 2 * f for c, f in zip(centroids, fwhms))
        hi = max(c + 2 * f for c, f in zip(centroids, fwhms))
        altitudes = np.linspace(lo, hi, n, dtype=config.precision)

    densities = np.zeros_like(altitudes)
    for c, f, w in zip(centroids, fwhms, weights):
        sigma = f / (2 * math.sqrt(2 * math.log(2)))
        densities += w * np.exp(-(altitudes - c) ** 2 / (2 * sigma ** 2))
    return altitudes, densities / densities.sum()


def _photon_weights(altitudes, densities, site_altitude):
    """Heights above the site and the fraction of WFS photons from each.

    Return flux per sample is proportional to density / height^2 (geometric
    dilution; Brown et al. 2004 eq. 3).  Two-way transmission is common to
    all samples and drops out after normalization.
    """
    h = altitudes - site_altitude
    w = densities / h ** 2
    return h, w / w.sum()


def sodium_centroid_height(altitudes, densities, site_altitude=KECK_ALTITUDE):
    """Height of the sodium beacon above the telescope at zenith, m.

    Defined by 1/H = sum(w / h) with photon weights w, so that defocus,
    which goes as 1/H, has no residual from the profile.  This is the
    height to give los_coordinates and the true range behind the focus
    term (design 2.4); elongation_kernels is centered on the same value.
    Setup only: syncs device to host.
    """
    h, w = _photon_weights(altitudes, densities, site_altitude)
    return 1 / float((w / h).sum())


def elongation_kernels(sub_x, sub_y, altitudes, densities, n, dtheta,
                       spot_fwhm, launch=(0.0, 0.0), zenith=0.0,
                       site_altitude=KECK_ALTITUDE):
    """LGS spot elongation kernel of each subaperture.

    Each sodium sample at range R appears at angle b (1/R_c - 1/R) from the
    beacon centroid, with b the subaperture position relative to the launch
    point and R_c the centroid range (sodium_centroid_height / cos z).  The
    kernel is the photon-weighted sum of Gaussian uplink spots at those
    angles.  This is COMPASS's kernel (profile convolved with a Gaussian
    along the elongation, Gaussian across, rotated to the subaperture
    azimuth), evaluated directly on the grid as a separable sum so no
    rotation or interpolation is needed.

    Angles are on sky with the orientation of the pupil coordinates.  Each
    kernel sums to 1 and its centroid is at zero, apart from truncation at
    the window edge.

    Parameters
    ----------
    sub_x, sub_y : ndarray
        (n_sub,) subaperture centers in the pupil, mm
    altitudes, densities : ndarray
        sodium profile, from sodium_profile
    n : int
        samples across each kernel (the oversampled detector window)
    dtheta : float
        kernel sample spacing, arcsec
    spot_fwhm : float
        FWHM of the Gaussian uplink spot at the sodium layer, arcsec
    launch : (float, float) or sequence of them
        launch position(s) in the pupil, mm; give one per LGS only when they
        differ, otherwise one kernel set serves all LGS
    zenith : float
        zenith angle, deg
    site_altitude : float
        telescope altitude, m above sea level

    Returns
    -------
    ndarray
        (n_sub, n, n) for a single launch position, else
        (n_launch, n_sub, n, n); axes (..., y, x), center at n // 2

    """
    h, w = _photon_weights(altitudes, densities, site_altitude)
    secz = 1 / math.cos(math.radians(zenith))
    r = h * secz
    inv_rc = (w / r).sum()  # 1 / R_c
    per_baseline = (inv_rc - 1 / r) / ARCSEC  # arcsec per m of baseline

    sub_x = np.asarray(sub_x, dtype=config.precision)
    sub_y = np.asarray(sub_y, dtype=config.precision)
    launch = np.asarray(launch, dtype=config.precision)
    single = launch.ndim == 1
    launch = launch.reshape(-1, 2)
    bx = (sub_x[None, :] - launch[:, :1]) * 1e-3  # (n_launch, n_sub), m
    by = (sub_y[None, :] - launch[:, 1:]) * 1e-3

    theta = fftrange(n, dtype=config.precision) * dtheta
    sigma = spot_fwhm / (2 * math.sqrt(2 * math.log(2)))
    # (n_launch, n_sub, n_sodium, n): Gaussian profile of each sodium sample
    # along each axis; the 2D kernel is sum_j w_j gy_j(theta_y) gx_j(theta_x)
    gx = np.exp(-(theta - (bx[..., None] * per_baseline)[..., None]) ** 2
                / (2 * sigma ** 2))
    gy = np.exp(-(theta - (by[..., None] * per_baseline)[..., None]) ** 2
                / (2 * sigma ** 2)) * w[:, None]
    k = np.swapaxes(gy, -1, -2) @ gx
    k /= k.sum(axis=(-2, -1), keepdims=True)
    return k[0] if single else k


# ---------------------------------------------------------------- elongation

def elongate(spots, beacon):
    """Convolve each subaperture's spot with its LGS elongation kernel.

    Each spot is zero-padded to twice its width, centered (prysm pad2d), and
    the kernel is centered on the origin, so the FFT convolution does not
    wrap; the center is cropped back out (prysm crop_center).
    """
    *lead, n, _ = spots.shape
    padded = pad2d(spots, out_shape=(*lead, 2 * n, 2 * n))
    blurred = fft.irfft2(fft.rfft2(padded) * beacon.kernel_ft,
                         s=padded.shape[-2:])
    return crop_center(blurred, (*lead, n, n))


def build_beacon(scfg, cfg, rows, s, m, dx, n_focal, dtheta):
    """Elongation kernels for LGS sources; None for NGS.

    Kernels are evaluated on the n_focal window at dtheta arcsec per sample,
    zero-padded to 2 n_focal so the convolution does not wrap, and stored as
    rfft2 with their center moved to the origin (elongate pads each
    spot to the same size).
    """
    sources = tuple(cfg.sources.values())[rows]
    if not all(isinstance(g, LGSConfig) for g in sources):
        return None
    first = sources[0]
    for g in sources[1:]:
        if (g.spot_fwhm, g.sodium_centroids, g.sodium_fwhms,
                g.sodium_weights) != (first.spot_fwhm, first.sodium_centroids,
                                      first.sodium_fwhms, first.sodium_weights):
            raise ValueError(f'{scfg.name}: its LGS need the same spot and '
                             f'sodium profile')

    # subaperture centers in the pupil, mm
    centers = (fftrange(s * m, dtype=config.precision) * dx
               ).reshape(s, m).mean(axis=1)
    sub_y, sub_x = np.meshgrid(centers, centers, indexing='ij')
    launches = {g.launch for g in sources}
    launch = (launches.pop() if len(launches) == 1
              else [g.launch for g in sources])

    altitudes, densities = sodium_profile(first.sodium_centroids,
                                          first.sodium_fwhms,
                                          first.sodium_weights)
    kernels = elongation_kernels(sub_x.ravel(), sub_y.ravel(), altitudes,
                                 densities, n_focal, dtheta, first.spot_fwhm,
                                 launch=launch, zenith=cfg.zenith)

    n_pad, lo = 2 * n_focal, n_focal // 2
    padded = np.zeros((*kernels.shape[:-2], n_pad, n_pad),
                      dtype=config.precision)
    padded[..., lo:lo + n_focal, lo:lo + n_focal] = kernels
    kernel_ft = fft.rfft2(fft.ifftshift(padded, axes=(-2, -1)))
    return ElongationKernels(
        kernel_ft=kernel_ft.astype(config.precision_complex))
