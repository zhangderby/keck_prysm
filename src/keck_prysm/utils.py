"""Small helpers shared by the model.

Written with Claude Opus 5.5 (claude-opus-5-5), Anthropic.
"""
import math

ARCSEC = math.pi / 180 / 3600  # rad per arcsec

# field types of the records
Array = object     # prysm backend array (CuPy or NumPy)
Function = object  # module-level function


def grid_spacing(x):
    """Sample spacing of a uniform grid from make_xy_grid, as a Python float.

    Taken over the full span, not between neighbours: in float32 the
    difference of two adjacent coordinates near the grid edge keeps only
    about 4 significant digits (4e-5 relative error at 1280 samples), while
    the span gives about 5e-8.

    Parameters
    ----------
    x : ndarray
        x coordinates, 2D (rows equal) or 1D

    Returns
    -------
    float

    """
    row = x[0] if x.ndim == 2 else x
    return (float(row[-1]) - float(row[0])) / (row.shape[0] - 1)
