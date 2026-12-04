"""Time step of the model.

AI use disclaimer: written with Claude Opus 5.5 (claude-opus-5-5, Anthropic) at
the request of the project owner; design in docs/design/design_notes.md,
section 1.4.

step() advances the model by one loop cycle, 1 / loop_rate.  It reads top to
bottom as transformations of the wavefront: turbulence along every source's
line of sight, the telescope's static aberrations, then the corrections of
the DM and the downlink tip-tilt mirror, then every sensor's exposure and, on
its readout steps, its read-out image (detector.read_out: binning and noise)
and its measurement.  Every array that changes is a new
array each step, kept in the returned State: the OPD of every source
(State.opd) and each sensor's frame, image and focal intensity
(State.sensors).

The loop is open for now: the DM and DTT hold whatever commands are in the
state.  Control laws will update them from the measurements.

Usage:

    from keck_prysm.config import load_config, build_system
    from keck_prysm.run import initial_state, step

    cfg = load_config()
    system = build_system(cfg)
    state = initial_state(system)
    for _ in range(1000):
        state, meas = step(state, system, cfg)
"""
import math
from dataclasses import dataclass, replace

from prysm.conf import config
from prysm.mathops import np

from keck_prysm.atmosphere import extrude_layers, sample_atmosphere
from keck_prysm.detector import read_out
from keck_prysm.utils import Array


# ---------------------------------------------------------------- records

@dataclass(frozen=True, slots=True, eq=False)
class SensorState:
    """One sensor's detector and its last outputs (design 1.4)."""
    frame: Array | None         # (n_src, n_win, N, N) float32, e- per focal
                                # sample: noiseless oversampled intensity
                                # accumulated since the last readout; None
                                # when none has been (start, or a readout at
                                # the end of the last step)
    image: Array | None         # (n_src, n_pix, n_pix) float32, e-, last
                                # read-out image: noise added, mean dark
                                # subtracted; None before the first readout
    intensity: Array | None     # (n_src, n_win, N, N) float32, e-, last
                                # exposure's oversampled focal intensity
                                # (after elongation and field stop), for
                                # plot.show_psf; None before the first step


@dataclass(frozen=True, slots=True, eq=False)
class State:
    """Everything that changes from step to step (design 1.3).

    step() returns a new State with k, window, opd and sensors replaced; the
    command arrays are updated in place.  Control-law memory will be added
    with the laws.  The one thing that changes but stays in System is the
    phase screens (System.atmosphere.layers.screens): a ring buffer that
    extrusion writes in place, since each step changes only a few lines of
    them (design 1.3).
    """
    k: int                      # steps taken; time t = k / loop_rate (host)
    window: tuple | None        # infinite-screen extrusion window per layer,
                                # ((wx, wy), ...); None for FFT screens or no
                                # atmosphere (host)
    rng: object                 # backend Generator: extrusion and detector
                                # noise
    opd: Array | None           # (n_src, ny, nx) float32, nm: OPD of every
                                # source at the last step (atmosphere,
                                # telescope, DM, DTT); None before the first
    dm: Array | None            # (n_act, n_act) float32, nm OPD per actuator
    dtt: Array | None           # (2,) float32, arcsec on sky (x, y)
    sensors: dict               # sensor name -> SensorState


# ---------------------------------------------------------------- step


def initial_state(system, seed=0):
    """State at t = 0: mirrors flat, extrusion windows at the origin, empty
    detector frames, no OPD.

    Parameters
    ----------
    system : System
        from config.build_system
    seed : int
        seed of the generator for extrusion and detector noise

    Returns
    -------
    State

    """
    atm = system.atmosphere
    window = None
    if atm is not None and atm.layers.extrusion is not None:
        window = ((0, 0),) * len(atm.layers.heights)
    dm = system.dm
    sensors = {s.name: SensorState(frame=None, image=None, intensity=None)
               for s in system.sensors.values()}
    return State(
        k=0, window=window, rng=np.random.default_rng(seed), opd=None,
        dm=(None if dm is None
            else np.zeros((dm.actuators, dm.actuators), dtype=config.precision)),
        dtt=(None if system.dtt is None
             else np.zeros(2, dtype=config.precision)),
        sensors=sensors)


def step(state, system, cfg):
    """Advance the model by one loop cycle.

    Parameters
    ----------
    state : State
    system : System
    cfg : Config
        for loop_rate and the number of sources

    Returns
    -------
    state : State
        k advanced by one; window, opd and sensors replaced
    meas : dict
        sensor name -> measurement (a new array), for the sensors read out
        this step

    """
    k, t = state.k, state.k / cfg.loop_rate
    atm, window = system.atmosphere, state.window

    # turbulence along every source's line of sight, (n_src, ny, nx) nm
    if atm is None:
        n = system.telescope.samples
        turbulence = np.zeros((len(cfg.sources), n, n), dtype=config.precision)
    else:
        if window is not None:
            window = extrude_layers(atm.layers, window, t, state.rng)
        turbulence = sample_atmosphere(atm.layers, atm.los, t)

    # telescope: static aberrations and segment errors, every source
    opd = turbulence + system.telescope.opd

    # corrections, added only to the rows each mirror acts on
    if system.dm is not None:
        dm = system.dm
        opd[dm.rows] += dm.gy @ state.dm @ dm.gx_t
    if system.dtt is not None:
        dtt = system.dtt
        opd[dtt.rows] += (dtt.tip[None, :] * state.dtt[0]
                          + dtt.tilt[:, None] * state.dtt[1])

    # sensors: accumulate light every step; when a readout falls in this
    # step, the part of the step's light before it completes the frame, which
    # is read out (binned, noise added) and measured, and the rest starts the
    # next frame
    meas, sensors = {}, {}
    for s in system.sensors.values():
        intensity = s.expose(opd[s.rows], s)              # e- per focal sample
        frame = state.sensors[s.name].frame
        image = state.sensors[s.name].image
        det = s.detector
        f = readout_fraction(k, det.steps_per_readout)    # host float or None
        if f is None:
            frame = _accumulate(frame, intensity)
        else:
            light = intensity if f == 1.0 else f * intensity
            image = read_out(_accumulate(frame, light), det,
                             s.method.oversample, state.rng)
            meas[s.name] = s.measure(image, s)
            frame = None if f == 1.0 else (1 - f) * intensity
        sensors[s.name] = SensorState(frame=frame, image=image,
                                      intensity=intensity)

    return replace(state, k=k + 1, window=window, opd=opd,
                   sensors=sensors), meas


def readout_fraction(k, steps_per_readout):
    """Fraction of loop step k that comes before a readout falling in it.

    Step k spans times k to k + 1, in loop steps; readouts fall at whole
    multiples of steps_per_readout (>= 1, so at most one per step).  A readout
    is reported at the end of the step it falls in, so its measurement is
    rounded to the loop's time grid.  Host-side only: exact with a Fraction.

    Parameters
    ----------
    k : int
        loop step
    steps_per_readout : Fraction
        loop_rate / readout_rate

    Returns
    -------
    float or None
        in (0, 1], 1 for a readout at the end of the step; None if no readout
        falls in the step

    """
    n = math.floor((k + 1) / steps_per_readout)  # readouts up to step end
    boundary = n * steps_per_readout
    if boundary <= k:
        return None
    return float(boundary - k)


def _accumulate(frame, light):
    """Add light to a frame; None is an empty frame."""
    return light if frame is None else frame + light
