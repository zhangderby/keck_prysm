"""Downlink tip-tilt mirror (fast steering mirror): linear OPD ramps per
arcsec on sky.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
section 1.4.  The ramps are applied in run.step.

Units follow prysm: pupil coordinates in mm, OPD in nm; commands in arcsec.
"""
from dataclasses import dataclass

from prysm.conf import config

from keck_prysm.utils import ARCSEC, Array


# ---------------------------------------------------------------- record

@dataclass(frozen=True, slots=True, eq=False)
class TipTilt:
    """Downlink tip-tilt mirror: OPD = cx tip[x] + cy tilt[y].

    The command (cx, cy) is the image motion on sky in arcsec (state).
    """
    rows: slice                 # rows of the shared OPD array: all sources
    tip: Array                  # (nx,) float32, nm OPD per arcsec along x
    tilt: Array                 # (ny,) float32, nm OPD per arcsec along y


# ---------------------------------------------------------------- build

def build_tip_tilt(x, y, rows):
    """Downlink tip-tilt mirror: linear OPD ramps per arcsec on sky.

    A command of 1 arcsec along x adds OPD = x tan(1 arcsec) across the pupil,
    i.e. x [mm] * ARCSEC * 1e6 nm; the image moves 1 arcsec (direction set by
    the propagation convention).

    Parameters
    ----------
    x, y : ndarray
        (n, n) pupil-grid coordinates, mm
    rows : slice
        rows of the shared OPD array it acts on

    Returns
    -------
    TipTilt

    """
    nm_per_arcsec = ARCSEC * 1e6  # per mm of pupil coordinate
    f32 = config.precision
    return TipTilt(rows=rows, tip=(x[0] * nm_per_arcsec).astype(f32),
                   tilt=(y[:, 0] * nm_per_arcsec).astype(f32))
