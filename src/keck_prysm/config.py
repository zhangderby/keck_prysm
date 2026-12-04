"""Configuration: the TOML config records, their loader and the system build.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
sections 1.3 and 1.4.

load_config reads the TOML file into the config records below.  Nested
tables become nested records, built from each class's field types, and TOML
arrays become tuples.  [sources.<name>], [sensors.<name>] and
[imagers.<name>] tables become one record each, chosen by their kind, with the
table key as the record's name.

build_system turns a Config into a System with the builder of each part:
telescope.build_telescope (pupil, static aberrations, segment errors),
atmosphere.build_atmosphere (screens and lines of sight), dm.build_dm,
tiptilt.build_tip_tilt, and sensors.build_tracker /
sensors.build_shack_hartmann, with everything the time step needs
precomputed.  The builder modules import their config records from here, so
build_system imports them when it runs; importing them at the top would be
circular.

Records hold data only (no methods, no inheritance); config records hold host
values only.  Units follow prysm: pupil coordinates in mm, focal-plane
coordinates in um, wavelengths in um, OPD in nm.
"""
from __future__ import annotations

import tomllib
import types
import typing
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path

from prysm.coordinates import make_xy_grid

if typing.TYPE_CHECKING:  # System field types; imported for type checkers only
    from keck_prysm.atmosphere import Atmosphere
    from keck_prysm.dm import DeformableMirror
    from keck_prysm.telescope import Telescope
    from keck_prysm.tiptilt import TipTilt

DEFAULT_CONFIG = Path(__file__).with_name('configs') / 'default.toml'


# ---------------------------------------------------------------- config records

@dataclass(frozen=True, slots=True)
class SpectrumConfig:
    """A sensor's band as one or more sub-bands, e.g. split by a notch filter.

    Sub-band i runs from low[i] to high[i] with samples[i] evenly spaced
    wavelengths (detector._wavelengths); a line is one sub-band with
    low == high and one sample.  Sub-bands must be in increasing order and
    must not overlap.
    """
    low: tuple[float, ...]   # um, one per sub-band
    high: tuple[float, ...]  # um
    samples: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class DetectorConfig:
    samples: int
    dx: float                # um
    read_noise: float        # e- RMS
    dark_current: float      # e-/pix/s
    excess_noise: float      # variance factor on signal, sky and dark shot
                             # noise: 2 for an EMCCD at high gain, else 1
    qe_file: str


@dataclass(frozen=True, slots=True)
class AberrationConfig:
    """Static OPD map: von Karman PSD map plus optional Zernike modes.

    Used for the telescope OPD and each sensor's non-common-path OPD.  Piston,
    tip and tilt are removed over the pupil after the two are summed.
    """
    norm: float              # PSD amplitude, not an RMS
    index: float
    outer_scale: float       # m
    inner_scale: float       # cycles/m, high-frequency cutoff
    surf_rough: float
    seed: int
    noll: tuple[int, ...] = ()     # Noll indices of the Zernike modes
    coefs: tuple[float, ...] = ()  # nm RMS over the full circle, one per mode


@dataclass(frozen=True, slots=True)
class TelescopeConfig:
    """Telescope pupil and static aberrations.

    Segment errors are piston only for now: one uniform random piston per
    segment, mean over the pupil removed, scaled to segment_piston RMS over the
    pupil.
    """
    style: str               # "keck"
    pupil_diameter: float    # mm
    rotation: float          # deg, clocking of the whole pupil
    segment_piston: float    # nm RMS OPD over the pupil
    segment_seed: int
    opd: AberrationConfig    # static telescope aberrations


@dataclass(frozen=True, slots=True)
class NGSConfig:
    """Natural guide star at infinity.

    Photon flux density = reference_flux * 10**(-0.4 * (magnitude -
    reference_magnitude)), held constant over each sensor's band.
    """
    name: str
    direction: tuple[float, float]  # arcsec, (x, y) on sky
    magnitude: float                # Vega I magnitude
    reference_magnitude: float
    reference_flux: float           # photons/s/m^2/um at reference_magnitude


@dataclass(frozen=True, slots=True)
class LGSConfig:
    """Sodium laser guide star.

    Photon flux = reference_flux * 10**(-0.4 * (magnitude -
    reference_magnitude)).  Its height is the sodium centroid, computed from
    the profile (lgs.sodium_centroid_height).
    """
    name: str
    direction: tuple[float, float]  # arcsec, (x, y) on sky
    launch: tuple[float, float]     # mm, (x, y) in the pupil
    magnitude: float                # equivalent R magnitude of the return
    reference_magnitude: float
    reference_flux: float           # photons/s/m^2 at reference_magnitude
    spot_fwhm: float                # arcsec, uplink spot at the sodium layer
    sodium_centroids: tuple[float, ...]  # m above sea level, one per Gaussian
    sodium_fwhms: tuple[float, ...]      # m
    sodium_weights: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    name: str
    sources: tuple[str, ...] # one NGS, one LGS or four LGS
    efl: float               # mm, pupil-referred
    oversample: int
    readout_rate: float      # Hz, at most loop_rate
    light_fraction: float    # tracker/LBWFS beamsplitter share
    optics_throughput: float # tracker's own optics
    spectrum: SpectrumConfig
    detector: DetectorConfig
    ncpa: AberrationConfig


@dataclass(frozen=True, slots=True)
class ShackHartmannConfig:
    name: str
    sources: tuple[str, ...]    # one NGS, one LGS or four LGS
    subaps: int                 # lenslets across the pupil grid
    lenslet_pitch: float        # mm, physical
    lenslet_efl: float          # mm, physical
    reducer_magnification: float  # lenslet focus -> detector; the effective
                                # focal length is this times lenslet_efl
    pupil_diameter: float       # mm, telescope pupil on the lenslet array
    oversample: int             # focal samples per pixel, before binning
    min_illumination: float     # relative to a fully lit subaperture
    readout_rate: float      # Hz, at most loop_rate
    light_fraction: float       # share of light sent to this sensor
    optics_throughput: float    # this sensor's own optics
    spectrum: SpectrumConfig
    detector: DetectorConfig
    ncpa: AberrationConfig
    field_stop: float | None = None  # arcsec, diameter of the circular field
                                # stop; None (key omitted): no field stop


@dataclass(frozen=True, slots=True)
class AtmosphereConfig:
    """Frozen-flow turbulent layers shared by every source (design section 4).

    Heights are above the telescope at zenith; r0 is the total at zenith and
    r0_wvl.  The screens use the pupil-grid sampling and are sized to the
    footprint of every source's line of sight.
    """
    provider: str                       # "infinite" (extruded) or "fft"
                                        # (periodic)
    r0: float                           # m, total at zenith and r0_wvl
    r0_wvl: float                       # um
    L0: float                           # m, outer scale, all layers
    heights: tuple[float, ...]          # m above the telescope, at zenith
    fractions: tuple[float, ...]        # Cn2 fraction per layer
    wind_speed: tuple[float, ...]       # m/s
    wind_direction: tuple[float, ...]   # deg the layer moves toward, CCW
                                        # from +x
    seed: int
    block: int = 2                      # lines per extrusion, "infinite" only


@dataclass(frozen=True, slots=True)
class DMConfig:
    """Pupil-conjugate deformable mirror (Keck Xinetics), Fried geometry.

    The actuators sit on the lenslet corners of the Shack-Hartmann, i.e. they
    span the pupil grid edge to edge.  Each influence function is a Gaussian,
    so the surface is separable (design 1.4).
    """
    actuators: int           # across, e.g. 21 for 20 x 20 subapertures
    ifn_fwhm: float          # influence-function FWHM, actuator pitches


@dataclass(frozen=True, slots=True)
class TipTiltConfig:
    """Downlink tip-tilt mirror (fast steering mirror); commands in arcsec
    on sky.  No settings yet: the table only switches it on."""


@dataclass(frozen=True, slots=True)
class Config:
    """Everything read from the TOML file (load_config).

    sources, sensors and imagers are dicts, name -> record, with one record
    per [<group>.<name>] table in file order; the table key is the record's
    name and its kind selects the record type.
    """
    samples: int                # pupil-grid samples across
    loop_rate: float            # Hz
    zenith: float               # deg, zenith angle of the pointing
    telescope: TelescopeConfig
    sources: dict[str, NGSConfig | LGSConfig]
    sensors: dict[str, TrackerConfig | ShackHartmannConfig]
    atmosphere: AtmosphereConfig | None = None  # None: no turbulence
    dm: DMConfig | None = None                  # None: no DM
    dtt: TipTiltConfig | None = None            # None: no DTT
    imagers: dict = field(default_factory=dict)  # no imager kinds defined yet


# kind -> config record, for each group of named tables
SOURCE_KINDS = {'ngs': NGSConfig, 'lgs': LGSConfig}
SENSOR_KINDS = {'tracker': TrackerConfig, 'shack_hartmann': ShackHartmannConfig}
IMAGER_KINDS = {}
GROUPS = {'sources': SOURCE_KINDS, 'sensors': SENSOR_KINDS,
          'imagers': IMAGER_KINDS}


# ---------------------------------------------------------------- load

def load_config(path=DEFAULT_CONFIG):
    """Read a TOML config file.

    Parameters
    ----------
    path : str or Path
        TOML file; configs/default.toml next to this module by default

    Returns
    -------
    Config
        all config records: telescope, and dicts of sources, sensors and
        imagers, name -> record in file order

    Raises
    ------
    ValueError
        for an unknown, missing or wrongly typed key, an unknown kind, or a
        sensor or imager that names an undefined source; the message gives
        the TOML path

    """
    with open(path, 'rb') as f:
        table = tomllib.load(f)

    groups = {key: _entries(table.pop(key, {}), kinds, key)
              for key, kinds in GROUPS.items()}
    cfg = _record(Config, table, 'config', **groups)

    for group in ('sensors', 'imagers'):
        for entry in getattr(cfg, group).values():
            for src in set(entry.sources) - set(cfg.sources):
                raise ValueError(f'{group}.{entry.name}: source {src!r} is '
                                 f'not defined under [sources]')
    return cfg


def _entries(tables, kinds, where):
    """One record per [<where>.<name>] table, chosen by its kind: name ->
    record in file order."""
    records = {}
    for name, table in tables.items():
        here = f'{where}.{name}'
        table = dict(table)
        kind = table.pop('kind', None)
        if kind not in kinds:
            raise ValueError(f'{here}: kind {kind!r} is not one of '
                             f'{sorted(kinds)}')
        if 'name' in table:
            raise ValueError(f'{here}: the name is the table key; remove '
                             f'"name"')
        records[name] = _record(kinds[kind], table, here, name=name)
    return records


def _record(cls, table, where, **ready):
    """Build a config record from a TOML table; ready fields pass through."""
    if not isinstance(table, dict):
        raise ValueError(f'{where}: expected a table, got {table!r}')
    hints = typing.get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    unknown = sorted(set(table) - set(names))
    if unknown:
        raise ValueError(f'{where}: unknown keys {unknown}')
    missing = [f.name for f in fields(cls)
               if f.name not in table and f.name not in ready
               and f.default is MISSING]
    if missing:
        raise ValueError(f'{where}: missing keys {missing}')
    values = {key: _convert(hints[key], value, f'{where}.{key}')
              for key, value in table.items()}
    return cls(**values, **ready)


def _convert(hint, value, where):
    """Convert one TOML value to the field's type."""
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        # optional record (X | None): a present table is an X
        options = [a for a in typing.get_args(hint) if a is not type(None)]
        if len(options) == 1:
            return _convert(options[0], value, where)
    if is_dataclass(hint):
        return _record(hint, value, where)
    if typing.get_origin(hint) is tuple:
        if not isinstance(value, list):
            raise ValueError(f'{where}: expected an array, got {value!r}')
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            args = (args[0],) * len(value)
        elif len(args) != len(value):
            raise ValueError(f'{where}: expected {len(args)} values, got '
                             f'{len(value)}')
        return tuple(_convert(a, v, f'{where}[{i}]')
                     for i, (a, v) in enumerate(zip(args, value)))
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if hint in (int, float, str, bool) and (type(value) is not hint):
        raise ValueError(f'{where}: expected {hint.__name__}, got {value!r}')
    return value


# ---------------------------------------------------------------- system

@dataclass(frozen=True, slots=True, eq=False)
class System:
    """The built optical system: always a telescope, plus optional instruments.

    Instruments are dicts, name -> record in config order (the same keys as
    State.sensors), so step() loops over whatever the config lists; an empty
    dict means none of that kind.
    """
    telescope: Telescope
    atmosphere: Atmosphere | None = None  # None: no turbulence
    dm: DeformableMirror | None = None    # None: no DM
    dtt: TipTilt | None = None            # None: no downlink tip-tilt
    sensors: dict = field(default_factory=dict)  # name -> wavefront sensor:
                                                 # Tracker, ShackHartmann
    imagers: dict = field(default_factory=dict)  # name -> imaging instrument
                                                 # (none defined yet)


# margin around the pupil when no Shack-Hartmann sets the grid; keck_primary
# draws the pupil about 0.2% wider than pupil_diameter
GRID_MARGIN = 1.03


def build_system(cfg):
    """Build the optical system described by a Config.

    Parameters
    ----------
    cfg : Config
        from load_config

    Returns
    -------
    System
        the telescope and sensors, name -> record in config order

    """
    # the builders import their config records from this module, so they are
    # imported here rather than at the top (a circular import)
    from keck_prysm.atmosphere import build_atmosphere
    from keck_prysm.dm import build_dm
    from keck_prysm.shackhartmann import build_shack_hartmann
    from keck_prysm.telescope import build_telescope
    from keck_prysm.tiptilt import build_tip_tilt
    from keck_prysm.tracker import build_tracker

    if cfg.imagers:
        raise NotImplementedError('no imager kinds are defined yet')

    x, y = make_xy_grid(cfg.samples, diameter=grid_diameter(cfg))
    telescope = build_telescope(cfg.telescope, x, y)
    atmosphere = (None if cfg.atmosphere is None
                  else build_atmosphere(cfg.atmosphere, cfg, x, y))
    all_rows = slice(0, len(cfg.sources))  # the DM and DTT act on every source
    dm = None if cfg.dm is None else build_dm(cfg.dm, x, y, all_rows)
    dtt = None if cfg.dtt is None else build_tip_tilt(x, y, all_rows)
    rows = source_rows(cfg)
    builders = {TrackerConfig: build_tracker,
                ShackHartmannConfig: build_shack_hartmann}
    sensors = {s.name: builders[type(s)](s, cfg, telescope, rows[s.name], x, y)
               for s in cfg.sensors.values()}
    return System(telescope=telescope, atmosphere=atmosphere, dm=dm, dtt=dtt,
                  sensors=sensors)


def grid_diameter(cfg):
    """Width of the shared pupil grid, mm.

    The grid spans the Shack-Hartmann lenslet array, so subaperture edges fall
    on sample boundaries (design 3.3): subaps x lenslet_pitch /
    pupil_diameter (on the lenslets) x telescope pupil_diameter.  All
    Shack-Hartmanns must agree.  Without one, the grid is the telescope pupil
    plus GRID_MARGIN.
    """
    widths = {round(s.subaps * s.lenslet_pitch / s.pupil_diameter
                    * cfg.telescope.pupil_diameter, 6)
              for s in cfg.sensors.values()
              if isinstance(s, ShackHartmannConfig)}
    if len(widths) > 1:
        raise ValueError(f'Shack-Hartmann sensors need different pupil grids '
                         f'({sorted(widths)} mm); one shared grid is assumed')
    if widths:
        return widths.pop()
    return cfg.telescope.pupil_diameter * GRID_MARGIN


def source_rows(cfg):
    """Rows of the shared OPD array read by each sensor, as slices.

    Sources keep their config order.  Each sensor must read an unbroken run
    of rows (design 1.4), so its sources must be adjacent in [sources].
    """
    index = {name: i for i, name in enumerate(cfg.sources)}
    rows = {}
    for entry in (*cfg.sensors.values(), *cfg.imagers.values()):
        idx = sorted(index[n] for n in entry.sources)
        if idx != list(range(idx[0], idx[0] + len(idx))):
            raise ValueError(f'{entry.name}: its sources {entry.sources} are '
                             f'not adjacent in [sources]; reorder them')
        rows[entry.name] = slice(idx[0], idx[0] + len(idx))
    return rows
