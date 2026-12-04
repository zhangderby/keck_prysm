"""Keck adaptive-optics model built on prysm.

Importing the package configures prysm:

- precision float32 / complex64 (CLAUDE.md).  To run in float64, set
  ``prysm.conf.config.precision = 64`` after importing keck_prysm and before
  building the system.
- backend CuPy if CuPy imports and a CUDA device answers, otherwise NumPy.
  The environment variable ``KECK_PRYSM_BACKEND`` (``auto``, the default,
  ``cupy`` or ``numpy``) overrides this; it must be set before the import.
  ``prysm.mathops.set_backend_to_defaults()`` / ``set_backend_to_cupy()``
  still switch afterwards, but arrays already built keep their backend.
  ``keck_prysm.BACKEND`` records the choice made on import.

Precision and backend defaults added with Claude Opus 5.5
(claude-opus-5-5), Anthropic.
"""
import os

from prysm.conf import config as _prysm_config
from prysm.mathops import set_backend_to_cupy

_prysm_config.precision = 32


def gpu_available():
    """True if CuPy imports and sees at least one CUDA device."""
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # not installed, no driver, or no device
        return False


BACKEND = (os.environ.get('KECK_PRYSM_BACKEND') or 'auto').lower()
if BACKEND not in ('auto', 'cupy', 'numpy'):
    raise ValueError(f'KECK_PRYSM_BACKEND={BACKEND!r}: use auto, cupy or numpy')
if BACKEND == 'auto':
    BACKEND = 'cupy' if gpu_available() else 'numpy'
if BACKEND == 'cupy':
    set_backend_to_cupy()


def main() -> None:
    print("Hello from keck-prysm!")
