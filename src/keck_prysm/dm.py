"""Pupil-conjugate deformable mirror (Keck Xinetics), separable Gaussian
influence functions.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
section 1.4.  The surface itself is computed in run.step (gy @ A @ gx_t).

Units follow prysm: pupil coordinates in mm, OPD in nm.
"""
import math
from dataclasses import dataclass

from prysm.conf import config
from prysm.fttools import fftrange
from prysm.mathops import np

from keck_prysm.utils import Array, grid_spacing


# ---------------------------------------------------------------- record

@dataclass(frozen=True, slots=True, eq=False)
class DeformableMirror:
    """DM surface as separable Gaussian influence functions.

    surface = gy @ A @ gx_t, with A the (n_act, n_act) actuator commands
    (state), in nm of reflected OPD at each actuator.  Acts on the OPD rows
    in rows.
    """
    rows: slice                 # rows of the shared OPD array: all sources
    actuators: int              # across
    pitch: float                # mm on the pupil grid
    gy: Array                   # (ny, n_act) float32, influence along y
    gx_t: Array                 # (n_act, nx) float32, influence along x


# ---------------------------------------------------------------- build

def build_dm(dcfg, x, y, rows):
    """Pupil-conjugate DM with separable Gaussian influence functions.

    Fried geometry: the n_act actuators per axis span the pupil grid edge to
    edge (the Shack-Hartmann lenslet array), so they sit on lenslet corners,
    which are sample boundaries.  Each influence function is a Gaussian of
    FWHM ifn_fwhm pitches and peak 1, so a command is nm of reflected OPD at
    the actuator, and the surface is gy @ A @ gx_t.

    Parameters
    ----------
    dcfg : DMConfig
    x, y : ndarray
        (n, n) pupil-grid coordinates, mm
    rows : slice
        rows of the shared OPD array it acts on

    Returns
    -------
    DeformableMirror

    """
    n = x.shape[-1]
    dx = grid_spacing(x)
    k = dcfg.actuators
    pitch = n * dx / (k - 1)
    # grid edge (sample boundary) at -(n/2 + 1/2) dx; actuator j at
    # edge + j pitch
    act = (fftrange(k, dtype=np.float64) + k // 2) * pitch - (n / 2 + 0.5) * dx
    sigma = dcfg.ifn_fwhm * pitch / (2 * math.sqrt(2 * math.log(2)))

    def influence(coord):
        """(n, k): Gaussian of each actuator evaluated along one axis."""
        d = coord.astype(np.float64)[:, None] - act[None, :]
        return np.exp(-d ** 2 / (2 * sigma ** 2)).astype(config.precision)

    gx = influence(x[0])
    gy = influence(y[:, 0])
    return DeformableMirror(rows=rows, actuators=k, pitch=pitch, gy=gy,
                            gx_t=np.ascontiguousarray(gx.T))
