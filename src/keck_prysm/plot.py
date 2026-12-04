"""Plots of the system records: pupil, OPD maps, sensor intensity and images.

Written with Claude Opus 5.5 (claude-opus-5-5), Anthropic.  The styles follow
notebooks/dev.ipynb (cells 13, 17, 29, 32 and 73).

Every show_* function takes the System first, draws on ax (a new figure if
None) and returns the matplotlib AxesImage (its axes are ``im.axes``).
Sensors are named as in the config.  Sensor plots read a State returned by
step(), so they show that step's exposure (show_psf) or the last readout
before it (show_image).  Trackers and imagers are drawn in arcsec on sky,
Shack-Hartmanns in subapertures.  Images are drawn with origin='lower', so
+y is up, as on the pupil grid.

Example
-------
>>> show_multi(system, [('opd', state.opd[0], {'title': 'NGS'}),
...                     ('pupil',),
...                     ('psf', state, 'tracker'),
...                     ('image', state, 'howfs')], ncols=2)
"""
import math

import matplotlib.pyplot as plt

from prysm.mathops import np

from keck_prysm.shackhartmann import ShackHartmann


def show_pupil(system, ax=None, title='Pupil'):
    """Telescope transmission on the pupil grid, black (0) to white (1).

    Parameters
    ----------
    system : System
    ax : matplotlib Axes, optional
    title : str

    Returns
    -------
    AxesImage

    """
    ax = _axes(ax)
    t = system.telescope
    im = ax.imshow(_host(t.pupil), extent=_pupil_extent(t), origin='lower',
                   cmap='gray', vmin=0, vmax=1)
    _colorbar(im, 'Transmission')
    ax.set_title(title)
    ax.set_xlabel('mm')
    ax.set_ylabel('mm')
    return im


def show_opd(system, opd, source=0, ax=None, title='OPD', clim=None,
             remove_piston=True, cmap='RdBu_r'):
    """An OPD map over the pupil, with its RMS in the title.

    Parameters
    ----------
    system : System
    opd : ndarray
        (ny, nx) nm on the pupil grid, e.g. system.telescope.opd; or
        (n_src, ny, nx), e.g. state.opd, of which row source is shown
    source : int
        row of a 3D opd
    ax : matplotlib Axes, optional
    title : str
        the RMS is appended
    clim : float or (float, float), optional
        color limits, nm; a single value v means (-v, v).  Default: symmetric
        about 0 at the largest value inside the pupil
    remove_piston : bool
        subtract the mean over the pupil before plotting and computing the
        RMS (piston has no optical effect)
    cmap : str

    Returns
    -------
    AxesImage

    """
    ax = _axes(ax)
    t = system.telescope
    opd = opd[source] if opd.ndim == 3 else opd
    inside = t.pupil > 0
    values = opd[inside]
    if remove_piston:
        piston = float(values.mean())
        opd, values = opd - piston, values - piston
    rms = float(np.sqrt(np.mean(values ** 2)))
    if clim is None:
        clim = float(np.abs(values).max())
    vmin, vmax = (-clim, clim) if isinstance(clim, (int, float)) else clim

    shown = np.where(inside, opd, np.nan)  # blank outside the pupil
    im = ax.imshow(_host(shown), extent=_pupil_extent(t), origin='lower',
                   cmap=cmap, vmin=vmin, vmax=vmax)
    _colorbar(im, 'OPD (nm)')
    ax.set_title(f'{title}: {rms:.1f} nm RMS')
    ax.set_xlabel('mm')
    ax.set_ylabel('mm')
    return im


def show_psf(system, state, sensor, source=0, ax=None, title=None, log=True,
             vmin=1e-5, cmap='magma'):
    """Noiseless focal-plane intensity of the last exposure, peak 1.

    The oversampled intensity before binning to pixels,
    state.sensors[name].intensity: a tracker's wavelength-summed image, or a
    Shack-Hartmann's spots after elongation and field stop, tiled into one
    image.

    Parameters
    ----------
    system : System
    state : State
        from step()
    sensor : str or sensor record
        name, as in the config
    source : int
        row among the sensor's sources
    ax : matplotlib Axes, optional
    title : str, optional
        default: sensor name and source
    log : bool
        logarithmic color scale from vmin to 1
    vmin : float
        lower color limit when log is True
    cmap : str

    Returns
    -------
    AxesImage

    """
    ax = _axes(ax)
    s = _sensor(system, sensor)
    intensity = state.sensors[s.name].intensity
    if intensity is None:
        raise ValueError(f'{s.name}: no exposure yet; run step() first')
    windows = intensity[source]                       # (n_win, N, N)
    n, w = math.isqrt(windows.shape[0]), windows.shape[-1]
    data = windows.reshape(n, n, w, w).transpose(0, 2, 1, 3).reshape(n * w,
                                                                     n * w)
    peak = float(data.max())
    if peak <= 0:
        raise ValueError(f'{s.name}: the last exposure has no light')

    extent, unit = _focal_extent(s)
    im = ax.imshow(_host(data / peak), extent=extent, origin='lower',
                   cmap=_black_bad(cmap), norm='log' if log else 'linear',
                   vmin=vmin if log else 0, vmax=1)
    _colorbar(im, 'Normalized intensity')
    ax.set_title(title or f'{s.name} intensity, source {source}')
    ax.set_xlabel(unit)
    ax.set_ylabel(unit)
    return im


def show_image(system, state, sensor, source=0, ax=None, title=None,
               cmap='magma'):
    """Detector image of the last readout, e-: noise added, dark subtracted.

    Parameters
    ----------
    system : System
    state : State
        from step()
    sensor : str or sensor record
        name, as in the config
    source : int
        row among the sensor's sources
    ax : matplotlib Axes, optional
    title : str, optional
        default: sensor name and source
    cmap : str

    Returns
    -------
    AxesImage

    """
    ax = _axes(ax)
    s = _sensor(system, sensor)
    image = state.sensors[s.name].image
    if image is None:
        raise ValueError(f'{s.name}: not read out yet; run step() until a '
                         f'readout step')
    data = image[source]

    extent, unit = _focal_extent(s)
    im = ax.imshow(_host(data), extent=extent, origin='lower',
                   cmap=_black_bad(cmap), interpolation='nearest')
    _colorbar(im, 'e-')
    ax.set_title(title or f'{s.name} image, source {source}')
    ax.set_xlabel(unit)
    ax.set_ylabel(unit)
    return im


def show_multi(system, panels, ncols=3, figsize=None):
    """Several show_* panels in one figure.

    Parameters
    ----------
    system : System
    panels : sequence of tuple
        one per panel, in reading order: (kind, *args) or
        (kind, *args, kwargs), where kind is 'pupil', 'opd', 'psf' or
        'image', args are what follows system in that show_* function, and
        kwargs is a dict of its keyword arguments.  For example
        ('opd', state.opd[0], {'title': 'NGS', 'clim': 3000}),
        ('psf', state, 'tracker', {'title': 'Tracker PSF'}) or
        ('image', state, 'howfs')
    ncols : int
        panels per row
    figsize : (float, float), optional
        default: 4 x 3.6 in per panel

    Returns
    -------
    matplotlib Figure

    """
    kinds = {'pupil': show_pupil, 'opd': show_opd, 'psf': show_psf,
             'image': show_image}
    ncols = min(ncols, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig, axs = plt.subplots(nrows, ncols, squeeze=False,
                            figsize=figsize or (4 * ncols, 3.6 * nrows))
    for ax, (kind, *args) in zip(axs.flat, panels):
        if kind not in kinds:
            raise ValueError(f'unknown panel kind {kind!r}; use one of '
                             f'{sorted(kinds)}')
        kwargs = args.pop() if args and isinstance(args[-1], dict) else {}
        kinds[kind](system, *args, ax=ax, **kwargs)
    for ax in axs.flat[len(panels):]:
        ax.remove()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- helpers

def _host(a):
    """Host copy of a backend array, for matplotlib."""
    return a.get() if hasattr(a, 'get') else a


def _axes(ax):
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _black_bad(cmap):
    """The colormap with bad values (NaN, and zeros or negatives on a log
    scale) drawn black instead of transparent."""
    return plt.get_cmap(cmap).with_extremes(bad='black')


def _colorbar(im, label):
    im.axes.figure.colorbar(im, ax=im.axes, pad=0.04, fraction=0.046,
                            label=label)


def _sensor(system, sensor):
    """A sensor or imager record by name (records pass through)."""
    if not isinstance(sensor, str):
        return sensor
    records = {**system.sensors, **system.imagers}
    if sensor not in records:
        raise KeyError(f'no sensor or imager {sensor!r}; have '
                       f'{list(records)}')
    return records[sensor]


def _pupil_extent(t):
    """Pixel-edge extent of the pupil grid, mm (make_xy_grid centers)."""
    lo = (-(t.samples // 2) - 0.5) * t.dx
    hi = lo + t.samples * t.dx
    return (lo, hi, lo, hi)


def _focal_extent(s):
    """Extent of a sensor's detector: subapertures for a Shack-Hartmann,
    otherwise arcsec on sky.  The same for the pixel frame and the
    oversampled focal plane, which cover the same detector."""
    if isinstance(s, ShackHartmann):
        half, unit = s.subaps / 2, 'subapertures'
    else:
        det = s.detector
        half, unit = det.pixels * det.pixel_scale / 2, 'arcsec'
    return (-half, half, -half, half), unit
