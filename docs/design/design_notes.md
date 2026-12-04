# Keck End-to-End Optical Model Design Notes

*Drafted 2026-11-13 with Claude Opus 5.5 (claude-opus-5-5) from a literature/package survey; decisions confirmed by the project owner. Code architecture added 2026-11-23; document restructured and Shack-Hartmann section added 2026-11-24; atmosphere, LOS sampling, sodium profile and elongation-kernel implementation decisions recorded 2026-11-24 (sections 2.2, 2.3, 4.2, 4.5, 4.6); run-time target, host/device rule, static OPD and broadband weights added 2026-12-01 (sections 1.1, 1.3, 1.4, 3.3, 3.4); `setup` renamed to `system`, and readout noise, Fresnel sampling, detector resampling and the LGS sub-layer reference revised 2026-12-01 (sections 1.3, 1.4, 3.3–3.5); sensor TOML layout, NGS zero points and sky background added 2026-12-01 (section 1.4, open item 13); current scope narrowed to one LGS on Keck I and LBWFS details removed 2026-12-01 (sections 1.1, 3.3, 3.4; open items 8, 10, 13); Keck I wavefront sensor from KAON 1304, MDFT with field stop, 2026-12-01 (sections 1.1, 3.1, 3.3; open items 10, 11); LGS return flux, uplink spot and OCAM2K detector from KAONs 1303 and 1337, 2026-12-01 (sections 1.4, 2.1, 2.3; open item 10); EMCCD excess noise, throughput ignored for all sensors, 2026-12-01 (section 1.4, open item 10); NGS brightness simplified to a Vega I-band reference flux and sky background dropped, 2026-12-01 (section 1.4, open item 13); telescope records and segment-piston generation, 2026-12-01 (section 1.4); `System` record, 2026-12-01 (sections 1.3, 1.4); `Config` record, source records and `factory.load_config`, 2026-12-01 (section 1.4); `factory.build_system`, zenith setting and host-side random maps, 2026-12-01 (section 1.4); atmosphere config and builder, default Maunakea profile, 2026-12-01 (sections 1.4, 4.7; open item 2); extrusion block = 1 from a GPU benchmark, 2026-12-01 (section 4.5); DM and downlink tip-tilt mirror records and builders, 2026-12-01 (section 1.4); open-loop `run.step`, `State`, and sensor `expose`/`measure` in `sensors.py`, 2026-12-01 (section 1.4); tracker: 7 wavelengths, oversample 17 and in-place MDFT buffers from a GPU benchmark, 2026-12-01 (sections 1.4, 3.5; open items 6, 12); float32 package default, backend auto-detected on import, sensor `image` and `pixel_scale` fields and `plot.py`, grid spacing from the grid span, all random numbers from the backend generator (same seed differs between CPU and GPU), 2026-12-02 (sections 1.3, 1.4, 4.7); allocating atmosphere sampler, OPD in `State.opd`, DM and DTT surfaces computed inline, 2026-12-03 (sections 1.3, 1.4, 1.5, 4.6); the `src` field of mirrors and sensors renamed `rows`, 2026-12-03 (section 1.4); default extrusion block = 2 from an idle-GPU and CPU rerun, 2026-12-03 (sections 4.5, 4.7); sensor frames, images and focal intensity moved from the sensor records into `State.sensors`, `expose`/`measure` return new arrays, 2026-12-03 (sections 1.3, 1.4); `System.sensors` and `System.imagers`, and `Config.sources`, `Config.sensors` and `Config.imagers`, keyed by name, 2026-12-03 (sections 1.3, 1.4); modules reorganized by part of the system (`data.py` and `factory.py` split into `config.py`, `telescope.py`, `dm.py`, `tiptilt.py`, `prop.py` and the existing modules; `psd.py` → `opd.py`; `pupil.py` merged into `telescope.py`), 2026-12-03 (section 1.4); loop rate 1.5 kHz, sensor `readout_rate` in Hz and fractional readouts that split a step's light at the readout, 2026-12-03 (section 1.4); `sensors.py` split into `tracker.py`, `shackhartmann.py` and `detector.py`, `Detector` record, `detector.read_out` (binning and noise) separate from `measure`, frames accumulate the oversampled intensity, 2026-12-03 (section 1.4); tracker band split by the wavefront sensor's notch filter into 0.400–0.565 and 0.615–1.0965 µm, `SpectrumConfig` as sub-bands, tracker sampling benchmark rerun for it, tracker 4 + 9 wavelengths with oversample 25, atmospheric dispersion open item, 2026-12-04 (section 1.4; open items 12–14); run-time target 10 ms per step (reach 5 ms), measured `run.step` breakdown, two-pass separable line-of-sight sampler, fused sampling kernel noted as a future optimization, 2026-12-04 (sections 1.1, 1.2, 4.6; open items 5, 15).*

## 1. Code architecture

### 1.1 Scope and target systems

The code must support all three systems through configuration alone (no system-specific code paths):

| System | Telescope | LGS | Launch | Notes |
|---|---|---|---|---|
| Current LGS AO (first target) | Keck I | 1 | Behind secondary (center) | 20x20 Shack-Hartmann |
| KAPA | Keck I | 4 on a 7.6" radius asterism | Behind secondary (center); asterism generator in secondary module | Laser tomography |
| HAKA | Keck II | 1 | Behind secondary (center); verified by project owner 2026-11-24 | ALPAO 2844-actuator DM, finer WFS sampling |

Current scope decisions:
- Diffractive (physical-optics) Shack-Hartmann WFS, not geometric slopes, with the propagation method chosen from the sampling parameters (section 3).
- **Current build (confirmed by project owner 2026-12-01): Keck I, one LGS, two loops.**
  - The LGS wavefront sensor (a Shack-Hartmann, `[sensors.howfs]`) drives the DM.
  - The NGS tracker drives the DTT.
  - Deferred, to be added later through configuration without restructuring: KAPA, HAKA, the LBWFS and its focus-stage loop, the uplink tip-tilt loop, the pyramid WFS, and NIRC2/OSIRIS. Sections below that describe them are the long-term design.
  - The wavefront sensor follows KAON 1304, section 6 (lenslet array LA3, 1.5″/pixel; 0.48× reducer; OCAM2K) and uses the MDFT method with its circular field stop (confirmed by project owner 2026-12-01). Fresnel and `"auto"` are deferred.
- Static sodium profile now; a time-varying profile must be possible later without restructuring.
- Simulation length 1–60 s.
- **End goal: closed loop at about 1 kHz for up to 60 s (about 60,000 steps).**
  - **Run-time target (project owner, 2026-12-04):** an average of **10 ms** of wall-clock time per step for the whole loop on the RTX 5090 (60,000 steps in 10 minutes), with a **reach target of 5 ms** per step (5 minutes). Real-time operation (1 ms per step) is not required. *Until 2026-12-04 the target was 60 ms per step (60,000 steps in 1 hour).*
- **Future WFS:** the model must be able to add a pyramid wavefront sensor (the IWA project on Keck II) later without restructuring.
- **Future science instruments:** the model must support simulations of NIRC2 and OSIRIS.
  - Both are intended for on-sky phase retrieval simulations.
  - NIRC2 is also intended for coronagraphy and dark-hole digging simulations.

### 1.2 Where the time goes

Container choice (dict vs. class) has no measurable effect on speed: attribute or key access costs tens of ns, while one 1024² FFT costs tens of µs on the GPU. At 1 kHz × 60 s (about 60,000 steps), the real costs are:

- **Per-step Python and kernel-launch overhead.** Hundreds of small GPU kernels at about 5–10 µs each can dominate a step. Mitigate by batching over (source, layer, subaperture) and, if needed, CUDA-graph capture (1.5).
- **Allocation inside the loop.** Preallocate buffers; write with `out=` or slice assignment.
- **Host↔device syncs.** No `.get()`, `float(arr)`, or data-dependent Python `if` on device arrays inside the loop.

**Measured breakdown of `run.step` (2026-12-04, idle RTX 5090, default config: one NGS tracker with 13 wavelengths and oversample 25, one LGS 20×20 Shack-Hartmann, 7 layers; `benchmarks/bench_step_phases.py`, 600 steps).** Each phase is timed with a device sync around it; the syncs add about 4%.

| Phase | ms/step | Share |
|---|---|---|
| Tracker exposure (MDFT, 13 × 0.18 ms) | 2.39 | 43% |
| Atmosphere: line-of-sight sampling (two-pass, 4.6) | 1.78 | 32% |
| Shack-Hartmann exposure (MDFT 0.18, LGS elongation 0.17) | 0.40 | 7% |
| Atmosphere: extrusion (block 2) | 0.34 | 6% |
| Shack-Hartmann readout and slopes | 0.35 | 6% |
| Tracker readout and centroid (2 of every 3 steps) | 0.18 | 3% |
| Telescope OPD, DM and DTT surfaces | 0.11 | 2% |
| **Whole step, no syncs** | **5.40** | |

- Within the 10 ms target, just above the 5 ms reach target (1.1). It was 6.23 ms before the two-pass sampler (sampling 2.62 ms).
- The tracker MDFT is computation: two complex products per wavelength, (400×1280)·(1280×1280)·(1280×400), about 7 GFLOP in 0.15 ms (≈45 TFLOPS). Its cost scales with wavelengths × focal samples (1.4).
- Line-of-sight sampling is memory traffic and grows with the number of sources: KAPA's 4 LGS plus the NGS give 5 sources instead of 2.

### 1.3 Data tiers

Data is grouped by how often it changes. Physics lives in module-level pure functions.

| Tier | Contents | Changes | Location |
|---|---|---|---|
| `config` | r0, Cn², wavelengths, LGS asterism, launch position, loop rate, **list of sensors and list of imagers** (kind, sources, wavelength, readout rate, kind-specific parameters), **one control law per actuator** (kind, input measurements, gains, delay) | Never (read from TOML/YAML) | Host |
| `system` | Grids, pupil/segment masks, LOS coordinates, elongation kernels, FFT plans, **static OPD**, **one record per sensor/imager** (its functions and precomputed data), **one record per actuator** (`dm`, `dtt`, `utt`, `focus`: influence functions or modes, rows acted on, law function, reconstructor/control matrix) | Once at init (or on sodium-profile change). Since 2026-12-03 nothing in it changes in the loop except the phase screens, a ring buffer that extrusion writes in place (copying them every step to change a few lines would be wasteful) | Host and device (rule below) |
| `state` | Time, screen offsets/extrusion state, the OPD of every source and each sensor's detector frame, last image and focal intensity (2026-12-03), **`dm`** (`actuators` + law memory), **`dtt`** (`command` + law memory), **`utt`** (`command` + law memory), **`focus`** (`command` = LGS WFS focus-stage range + law memory), RNG state. Law memory = integrator state + delay line. | Every step | Device |

The `system` tier describes the built optical system; its top-level record is `System`. It always holds the `Telescope` and has dicts of wavefront sensors and imaging instruments, name → record in config order, which may be empty (2026-12-01; dicts with the same keys as `State.sensors` since 2026-12-03, before tuples). Records for the atmosphere sampling and actuators will be added to it as they are written. "At setup" in this document means the one-time build phase that creates it.

**Host or device (confirmed by project owner 2026-12-01).** The tiers separate data by lifetime, not by location. Keep small records, nested under one top-level record per tier; a `system` record may hold both host and device values. Choose the location field by field ("device" means a prysm backend array: CuPy on GPU, NumPy on CPU):

| Value | Location |
|---|---|
| Controls Python code (shapes, `steps_per_readout` (a `Fraction`), slices, names, functions, step counter `k`) | Host, Python value |
| Fixed scalar used in array math (wavelengths, weights, `dt`) | Host, Python `float` |
| Array used in array math (amplitude, OPD, transfer functions, frames) | Device, float32/complex64 unless a test shows more precision is needed |
| Scalar used in array math that changes each step (commands, time) | Device, preallocated array (1.5) |

- **Never store a fixed scalar as a 0-d backend array or NumPy scalar.** A float64 one promotes float32 arrays to float64; convert with `float()` or `.tolist()` at setup. Measured on the RTX 5090 (2026-12-01; 1280² pupil to 528² focal samples, 25 wavelengths): taking wavelengths from a float64 CuPy array made the MDFT complex128, and one exposure took 173 ms instead of 6.6 ms.
- **Time is needed in both places:** `k * cfg.dt` on the host for scheduling and screen extrusion, and a float64 device value for `sample_atmosphere` (float32 loses precision on long runs).
- **Precision (2026-12-02):** importing `keck_prysm` sets `prysm.conf.config.precision = 32`; nothing set it before, so the model ran in prysm's float64 default. Set it to 64 after the import to run in float64. Only the wind shifts (`Layers.wind_px` and the shift `layer_offsets` returns) stay float64, as above. Checked with the same random draws: float32 and float64 screens differ by at most 0.002 nm (464 nm rms), the t = 0 OPD by 0.004 nm, and extruded screens after 10 s have the same structure function to about 1%. The two runs drift apart during extrusion (about 100 nm rms after 5 s) because each new line is conditioned on the last ones; they are different realizations with the same statistics.
- **Grid spacing:** `utils.grid_spacing(x)` takes dx from the span of the grid. In float32, the difference of two neighbouring coordinates near the edge of a 1280² grid is off by about 4e-5, which moved the edge of each line of sight by about 0.01 px and changed the t = 0 OPD by up to 0.9 nm. Screen sizing and `check_coverage` allow `atmosphere.COVERAGE_TOL` (1e-3 px), so rounding cannot add two samples to a footprint that needs an exact even size.

### 1.4 Containers and the time step

- **Frozen, slotted dataclasses** (`@dataclass(frozen=True, slots=True)`) as plain data records: no methods, no inheritance. They catch typos (a misspelled field raises instead of silently creating a key) and document the schema; `dataclasses.asdict()` handles serialization of `config` (it deep-copies arrays, so do not use it on `system` or `state`). Use `eq=False` on records that hold arrays. Plain dicts with `typing.TypedDict` are an acceptable alternative.
- `frozen=True` freezes only the bindings, not the arrays. **Since 2026-12-03 (project owner) the step writes nothing in place except the phase screens** (extrusion) and its own new `opd` rows: every array that changes is a new array returned in `State`. Detector frames, read-out images and focal intensities moved from the sensor records into `State.sensors` (one `SensorState` per sensor); on the idle RTX 5090 this saved the two copies into kept outputs (about 0.02 ms) and allocating the frame costs about 1 µs, so the step is unchanged (4.65 → 4.60 ms). Before, in-place writes went to detector frames, which accumulate until readout, and kept outputs for inspection (`PropMDFT.intensity`, sensor `image`). **2026-12-02 (project owner):** the sensors call prysm directly for readability (+0.3 ms per step on the RTX 5090, none on the CPU; 1.4). An allocating atmosphere sampler was tried the same day and reverted: +0.55 ms per step on a GPU shared with another job. **2026-12-03 (project owner): the atmosphere sampler and the DM/DTT surfaces allocate**, so `step()` reads as a chain of new arrays and the per-step OPD lives in `State.opd` instead of being aliased to a sampling buffer. Measured on the idle RTX 5090 (default config, 1500 steps; `benchmarks/bench_atmosphere_sampler.py` and `bench_mirror_surfaces.py` repeat the sampler and mirror comparisons): the allocating sampler, with the same single flat `np.take` as the in-place one, costs +0.08 ms (2.53 → 2.61 ms), and the whole step 4.60 → 4.68 ms (+1.7%); the inline DM/DTT surfaces are 0.007 ms faster than the buffered ones; on the CPU the sampler is faster (201 → 188 ms). The CuPy pool reaches 2.8 GB, which does not matter on the 32 GB card (4.6).
- prysm's own classes (e.g. `Wavefront`) are used as-is.
- **Module layout (2026-12-03, project owner).** One module per part of the system, each with its records, its builder and its physics: `config.py` (config records, `System`, `load_config`, `build_system`, `grid_diameter`, `source_rows`), `telescope.py` (`Telescope`, `build_telescope`, `keck_primary`, `keck_secondary`), `opd.py` (PSD maps, `aberration_map`, segment errors, `compose_segments`), `atmosphere.py` (`Atmosphere`, `Layers`, `Extrusion`, `LineOfSight`, screens, line-of-sight sampling, `build_atmosphere`), `lgs.py` (`ElongationKernels`, sodium profile, elongation kernels, `elongate`, `build_beacon`), `dm.py` (`DeformableMirror`, `build_dm`), `tiptilt.py` (`TipTilt`, `build_tip_tilt`), `prop.py` (`PropMDFT`, `fwd_mdft`, `build_prop_mdft`), `tracker.py` (`Tracker`, `tracker_expose`/`tracker_measure`, `build_tracker`), `shackhartmann.py` (`ShackHartmann`, `sh_expose`/`sh_measure`, `build_shack_hartmann`), `detector.py` (`Detector`, `read_out`, `build_detector`, photometry: `band_weights` and the QE curves), `run.py` (`State`, `SensorState`, `initial_state`, `step`), `plot.py`, and `utils.py` (`grid_spacing`, `ARCSEC`). The builder modules import their config records from `config.py`, so `build_system` imports the builders inside the function (a top-level import would be circular). The DM and DTT surfaces stay inline in `run.step` (1.3). *`sensors.py` was split into `tracker.py`, `shackhartmann.py` and `detector.py` on 2026-12-03 (project owner). Until 2026-12-03 every record was in `data.py`, every builder in `factory.py`, and the PSD maps and the pupil in `psd.py` and `pupil.py`.*

**Sensors and imagers are chosen by `config`, not hard-coded in `step`.**

- `config` lists any number of sensors (`cfg.sensors`) and imagers (`cfg.imagers`). Each entry gives a `kind` (e.g. `"shack_hartmann"`, `"pyramid"`, `"nirc2"`, `"osiris"`), a name, its source(s), wavelength, `readout_rate` (Hz; `steps_per_readout` until 2026-12-03), and kind-specific parameters.
- In the TOML file, each sensor is a table named `[sensors.<name>]` (confirmed by project owner 2026-12-01); sources (`[sources.<name>]`, kind `"ngs"` or `"lgs"`) and imagers (`[imagers.<name>]`) use the same format. The table key is the entry's `name`, and `kind` (e.g. `"tracker"`, `"shack_hartmann"`) selects its code. The loader goes through every table in file order to build `cfg.sensors` and `cfg.imagers`, so it never refers to a particular sensor by name.
- **Loading (2026-12-01).** `config.load_config(path)` reads the TOML file (by default `configs/default.toml` in the package; `default_config.toml` until 2026-12-03) into one `Config` record (`samples`, `loop_rate`, `telescope`, and dicts of `sources`, `sensors` and `imagers`, name → record in file order; tuples until 2026-12-03). It builds nested records from each class's field types, converts TOML arrays to tuples, and stops with the TOML path of any unknown, missing or wrongly typed key, unknown `kind`, or sensor that names an undefined source.
- **Building (2026-12-01).** `config.build_system(cfg)` returns a `System`: the `Telescope` plus one record per sensor, with all setup data computed (and, until 2026-12-03, all work buffers allocated). `expose` and `measure` are `None` until written.
  - **Grid:** spans the Shack-Hartmann lenslet array (all Shack-Hartmanns must agree); without one, the telescope pupil plus 3%.
  - **Rows:** sources keep their config order, and each sensor's sources must be adjacent, giving it a `slice` of the shared OPD array, stored as its `rows` field (named `src` until 2026-12-03; renamed by the project owner because it read as a light source).
  - **Random numbers** (telescope PSD map, segment pistons, NCPA, phase screens, extrusion, detector noise) all come from the backend generator through `prysm.mathops`. **The same seed gives different results on CPU and GPU** (project owner, 2026-12-02: matching them is not needed and not worth the complexity). A seed is reproducible on one backend only.
  - **DM** (confirmed by project owner 2026-12-01): Keck I Xinetics DM in Fried geometry, 21 × 21 actuators on the lenslet corners (KAON 1303, Fig. 22), spanning the pupil grid (pitch 0.563 m; KAON 1303 uses 0.5625 m). Gaussian influence function with FWHM 1.2 pitches (KAON 1303 section 4.2.12, from KAON 1151; coupling 0.146, versus 0.17 fitted to a measured interaction matrix). Peak 1, so a command is nm of reflected OPD at the actuator. The influence functions are separable, so `DeformableMirror` stores `gy` (ny × 21) and `gx_t` (21 × nx) and the surface is `gy @ A @ gx_t` (a new array each step since 2026-12-03; into preallocated buffers before): 0.02 ms per step on the RTX 5090 (4.6 ms on the CPU), instead of a full-grid FFT per step with prysm's `DM` class. *Compared 2026-12-02 (project owner asked):* prysm's `prysm.x.dm.DM` reproduces the surface to 0.0003 nm (79 nm RMS), but needs a 1536² FFT grid (the edge-to-edge 21 × 64-sample lattice does not fit in 1280² and the convolution must not wrap), the influence function centered on the origin (its docstring says the N//2 sample; as documented the surface moves by half the grid), and a lattice shift of (63.5, 63.5) samples that depends on the grid size and actuator count. It took 0.26–0.28 ms vs 0.012–0.025 ms on the GPU and 18.3 ms vs 3.0 ms on the CPU. The separable form is kept (project owner, 2026-12-02). All 441 actuators are modeled; which are controlled is left to the reconstructor. Checked: poke peak on the lenslet corner (symmetric about the sample boundary).
  - **Downlink tip-tilt mirror** (confirmed by project owner 2026-12-01): the command (cx, cy) is image motion on sky in arcsec, and `TipTilt` stores the OPD ramps per arcsec along x and y (x · tan 1″). A positive command moves the image toward +x / +y. Checked on the tracker's oversampled image: commands of 0.05, 0.2 and 0.5″ moved it 0.0498, 0.1992 and 0.4980″. Both mirrors act on every source row.
    - *Note for the tip-tilt `measure`:* the tracker's centre of gravity on 0.169″ pixels is strongly nonlinear for a nearly diffraction-limited spot (0.05, 0.2, 0.5 and 1″ read as 0.080, 0.246, 0.456 and 0.943″ on the 16 × 16 frame).
    - Records are frozen dataclasses, so a field cannot be reassigned (`rec.buf += ...` raises); an array that changes belongs in `State` and is replaced with `dataclasses.replace`.
- **Time step (2026-12-01): `run.step(state, system, cfg)`**, open loop for now (project owner): extrude the screens and sample the atmosphere (a new `(n_src, ny, nx)` array, or zeros without one), add `telescope.opd` into a new array `opd`, add the DM surface (`gy @ A @ gx_t`) and DTT ramps to their rows (`opd[src] += ...`), then call every sensor's `expose` and, on readout steps, `measure`. It returns a new `State`, with `opd` in `State.opd`, and a dict of that step's measurements. `run.initial_state(system, seed)` starts with flat mirrors, the extrusion windows at the origin and `opd = None`. *Until 2026-12-03 the OPD was `System.opd`, the same array as the sampler's output buffer, written in place every step.* Control laws (DM, DTT) and their reconstructors come next.
  - **`State`** (run.py): step counter `k` (t = k / loop_rate, host), extrusion `window` (host), one backend random generator for extrusion and detector noise, the last step's OPD of every source `opd` ((n_src, ny, nx), nm; atmosphere, telescope, DM and DTT; 2026-12-03), the commands `dm` (n_act × n_act, nm) and `dtt` (2, arcsec), and `sensors`: sensor name → `SensorState` (`frame`, the noiseless e- since the last readout; `image`, the last read-out image; `intensity`, the last exposure's oversampled focal intensity; 2026-12-03). `step()` adds each exposure's pixels to the frame, and on a readout step passes the frame to `measure` and starts a new zero frame.
  - **Sensors (`tracker.py`, `shackhartmann.py`):** `tracker_expose`/`tracker_measure` and `sh_expose`/`sh_measure`, sharing `expose(opd, s) -> intensity` (the oversampled focal intensity of every window, `(n_src, n_win, N, N)` e-) and `measure(image, s) -> signal` (centroid for the tracker, slopes for the Shack-Hartmann, from the noisy read-out image). **Detector (2026-12-03, project owner):** each sensor holds a `Detector` record (`detector.py`: `pixels`, `pixel_scale`, `steps_per_readout`, `read_noise`, `excess_noise`, `dark` and `sky` in e-/pix per readout), and `detector.read_out(frame, det, oversample, rng)` bins the accumulated intensity to pixels (prysm `bindown`), tiles the windows into the detector image and adds the noise, so `run.step` reads expose → accumulate → `read_out` → `measure`. Since binning is linear, accumulating the oversampled intensity and binning at readout gives the same images as binning every step (bitwise, default config and 1 kHz rates; 4.21 vs 4.22 ms per step on the RTX 5090). The accumulated frame is oversampled ((1, 400, 64, 64) for the HOWFS, about 6.5 MB) and is `None` when empty. *History:* until 2026-12-03 `expose` also binned and tiled to pixels and added the sky, returning `(intensity, pixels)`, frames accumulated pixels, and `measure(frame, s, rng)` added the noise itself and returned `(signal, image)`; before that (2026-12-03), `expose(opd, s)` added to the record's frame and `measure(s, rng)` read and reset it. Expose calls the forward propagation of its `method` record's type, `fwd_mdft` for a `PropMDFT`, with an explicit `isinstance` branch (2026-12-02, project owner). The Shack-Hartmann exposure is: add NCPA while cutting into subaperture windows; per wavelength, field and one batched MDFT; sum intensities; LGS elongation by FFT convolution in the zero-padded window; field stop, if one is configured. At readout, `read_out` bins to pixels and tiles each subaperture's pixels into its place on the detector image.
  - **Shared MDFT propagation (2026-12-02, project owner):** every sensor holds its band (`wvls`, `weights`: detected e- per loop step at each wavelength; moved out of `PropMDFT` into the sensor records 2026-12-02, project owner) and a `PropMDFT` (`method`): one prysm MDFT executor per sensor wavelength (`prepare_executor`), and the unit-power `amp` (`(n_win, m, m)`). The last exposure's oversampled focal intensity, for `plot.show_psf`, was `PropMDFT.intensity` until 2026-12-03 and is now `State.sensors[name].intensity`. A tracker is the one-window case (the whole grid); a Shack-Hartmann has one window per subaperture, all sharing one executor per wavelength. `prop.fwd_mdft(opd_windows, wvls, weights, prop)` serves both, with prysm's `Wavefront.from_amp_and_phase` and `focus_dft`; binning is prysm's `bindown`, and LGS elongation pads with prysm's `pad2d` and crops with `crop_center`. `prop.build_prop_mdft` builds the record. What differs stays in the sensor record: NCPA, its `Detector` (size, plate scale, noise), and for a Shack-Hartmann the field stop, elongation kernels and subaperture tiling. Elongation has to come between intensity and field stop, so it is not part of the shared function. *Prysm calls instead of in-place buffers (2026-12-02, project owner):* images and slopes unchanged, intensities within 5e-7; GPU +0.26 ms tracker and +0.04 ms Shack-Hartmann per exposure (1.73 → 1.99 and 0.63 → 0.67 ms), CPU unchanged; the CuPy pool holds about 80 MB more. `measure` returns new arrays. `read_out` adds noise once (1.4), then `measure` takes the center of gravity in pixels (KAON 1303 baseline): per subaperture minus `ref_slopes`, zero for invalid or empty subapertures; over the whole frame for the tracker.
  - *Checked (2026-12-01, RTX 5090 shared with another job):* 8.4 ms per open-loop step after the tracker change below (tracker exposure 1.7 ms). Before it: 18.4 ms per open-loop step with turbulence, tracker and wavefront sensor (sampling 4.9 ms, tracker exposure 11.9 ms over 25 wavelengths, wavefront-sensor exposure 0.8 ms, measurements 0.5 ms). One step without turbulence put 98% of the expected electrons in the wavefront-sensor frame (2125 e⁻ in the brightest subaperture) and 97% in the tracker's. A 0.2″ DTT tilt read 0.226″ on the wavefront sensor (center-of-gravity gain 1.13) and 0.205″ on the tracker. A +200 nm DM poke turned the four neighbouring subapertures' slopes toward the actuator, the same sign as the DTT.
  - **Atmosphere:** `build_atmosphere` (4.7) makes the layers and lines of sight; `sample_atmosphere(layers, los, t)` returns a new array each step (2026-12-03; before, sampling buffers held the OPD and were filled once at setup). `System.atmosphere` is `None` when the config has no `[atmosphere]`.
  - **Shack-Hartmann:** the MDFT window has pixel edges on its axes (half-sample focal shift for an even number of samples), so a flat wavefront centroids at 0 px. Elongation kernels use the config's `zenith` and are zero-padded to twice the window before the FFT so the convolution does not wrap.
- At init, `kind` is looked up in a plain registry dict that maps the string to module-level functions:

  ```python
  SENSORS = {"shack_hartmann": (sh_expose, sh_measure),
             "pyramid":        (pyr_expose, pyr_measure)}
  IMAGERS = {"nirc2": nirc2_expose, "osiris": osiris_expose}
  ```

  Each instrument becomes one frozen record in `system` holding those functions, its source slice, `steps_per_readout` and precomputed data/buffers. All kinds share the same call signature, so adding the pyramid sensor or a coronagraphic NIRC2 mode means adding functions and a registry entry; `step` does not change. No inheritance.
- **The LBWFS is a second `shack_hartmann` entry** (on the NGS, its own lenslet sampling and a low `readout_rate`), not a new sensor kind. Deferred (1.1).
- **Batch inside an instrument, not across entries.** KAPA's four LGS WFS are one `shack_hartmann` entry over four sources, not four entries. The Python loops in `step` then run over only a handful of instruments, and each call is internally batched.
- **Source ordering.** All sources are stacked in one `opd` array of shape `(n_src, ny, nx)`. At setup, sources are ordered so each instrument's sources form one unbroken run of rows, and each instrument stores a `slice`. `opd[x.src]` is then a view: no allocation, no copy. Scattered rows would need index-list ("fancy") indexing such as `opd[[0, 2, 5]]`, which allocates and copies every step and breaks graph capture (1.5).
  - Slices may overlap or be identical. The tip-tilt sensor and the LBWFS always use the same NGS, so both read the same row; the atmosphere is sampled once for that star. Differences between their light paths (non-common-path aberrations, wavelength) are applied inside each sensor's `expose`.
  - A source needs a duplicate row only when the overlap pattern cannot be laid out as unbroken runs, e.g. three instruments that each use a shared star `s` plus one star of their own (`s` can neighbour at most two others). One instrument then gets its own copy of `s`, costing one extra sample per step. None of the planned configurations need this.
  - Example (KAPA): rows `[LGS0, LGS1, LGS2, LGS3, NGS, science]` → LGS WFS `0:4`, tip-tilt sensor and LBWFS `4:5`, NIRC2/OSIRIS `5:6`.
- **Multi-rate.** Each sensor sets its `readout_rate` in Hz, at most `loop_rate`; its record holds `steps_per_readout = loop_rate / readout_rate` as an exact `Fraction`, which may be fractional (≥ 1). The detector frame accumulates every step (a new array in `State.sensors` since 2026-12-03); the measurement is computed only on readout. **Fractional rates (2026-12-03, project owner):** with the Keck I loop at 1.5 kHz (the LGS WFS rate) and the tracker at 1 kHz, readouts fall partway through loop steps. Readouts fall at whole multiples of `steps_per_readout`; `run.readout_fraction(k, steps_per_readout)` gives the fraction f of step k before a readout in it. That share of the step's light (f × intensity) completes the frame, which is read out, and the rest ((1 − f) × intensity) starts the next frame, so every readout holds exactly one readout period of light and dark charge, and readouts average the configured rate. The OPD is frozen within a step, and the measurement is reported at the end of the step the readout falls in (rounded to the loop's time grid). For 1.5 steps per readout the tracker reads out after steps 1, 2, 4, 5, … with f = ½, 1, ½, 1; checked against the exact light split to 5e-8 (float32). Alternatives not taken: alternating whole-step exposures (2 and 1 steps, so the flux alternates 2:1), and a 3 kHz base loop (exact, but about twice the cost, since every sensor is exposed every step). *Until 2026-12-03 the config gave an integer `steps_per_readout` and a sensor read out when `(k + 1) % steps_per_readout == 0`.* The readout test uses the host-side step counter `k` and Python `Fraction`s, so it causes no device sync.
  - **Detector noise is added once per readout, not every step.** `run.step` accumulates `expose`'s noiseless electrons. At readout, `detector.read_out` draws Poisson noise from the whole exposure's signal plus dark current (`Detector.dark`, e-/pix per readout = dark current / `readout_rate`; sky background is ignored for now, open item 13), then adds read noise once; `measure` then computes the signal. An imager without `measure` does this once per saved frame. Adding read noise every step would make its RMS √`steps_per_readout` times too large.
  - *Plotting (2026-12-02):* `read_out` returns the read-out image (n_src, n_pix, n_pix, e-), kept in `State.sensors[name].image` until the next readout (a preallocated `image` buffer in the sensor record until 2026-12-03; returned by `measure` until 2026-12-03), and each sensor's `Detector` has `pixel_scale` (arcsec per pixel on sky, host float; Shack-Hartmann: detector pixel / effective focal length). `plot.py` reads them from a `State`: `show_pupil`, `show_opd`, `show_psf(system, state, sensor)` (oversampled noiseless intensity of the last exposure, tiled for a Shack-Hartmann), `show_image(system, state, sensor)` (last readout) and `show_multi` (panels by name). Trackers and imagers are drawn in arcsec, Shack-Hartmanns in subapertures.
  - **EMCCD excess noise** (confirmed by project owner 2026-12-01). Electron multiplication doubles the variance of the shot noise from signal, sky and dark charge at high gain (excess noise factor F² = 2; Robbins & Hadwen 2003; KAON 1303, eq. 29). Read noise is already quoted after the gain (0.36 e⁻, KAON 1337), so it is not multiplied. Each detector stores `excess_noise` (F²): 2.0 for OCAM2K and 1.0 for a camera without multiplication. Draw n ~ Poisson(mean), then Gamma(shape = n / (F² − 1), scale = F² − 1), which keeps the mean and multiplies the variance by F²; for F² = 2 this is Gamma(n, 1), the high-gain output distribution of the multiplication register divided by the gain (Basden, Haniff & Mackay 2003). For F² = 1, the Poisson draw alone is used. The mean dark charge is then subtracted, as the real-time controller subtracts its background.
- **Imagers as sensors.** For focal-plane wavefront sensing (dark-hole digging, phase retrieval), an imager kind can also be given a `measure` function and listed under `cfg.sensors`; its output then reaches the control laws like any WFS.
- **Wavelength.** Atmosphere, static OPD and correction are in OPD (nm), shared by all instruments; each `expose` converts to a prysm `Wavefront` at each of its own wavelengths.
- **Broadband weights.** An instrument stores its wavelengths λ_j and weights w_j as host tuples of Python floats. Its image is the incoherent sum I = Σ_j w_j |E_j|². An LGS WFS is the one-wavelength case and uses the same code.
  - **Sub-bands (2026-12-04, project owner).** A sensor's `spectrum` (`SpectrumConfig`) is one or more sub-bands, given as matching lists `low`, `high` (µm) and `samples`, in increasing order and not overlapping. `detector._wavelengths` samples each sub-band evenly with trapezoid widths (one sample: the center, with the full width) and joins them, so the gaps get no samples and no weight. A line is one sub-band with `low == high` and `samples = [1]` (the wavefront sensor: `[0.589]`, `[0.589]`, `[1]`). The flat `wvls` and `weights` in the sensor records, and `fwd_mdft`, are unchanged.
  - **Tracker band (2026-12-04, project owner).** The tracker sees 0.400–0.565 µm and 0.615–1.100 µm: a notch filter sends the middle (sodium, 589 nm) to the wavefront sensor. The model ends the red sub-band at 1.0965 µm, the last point of the Aries 6504 QE data (QE there is about 0.6%). The band was 0.59–0.96 µm until 2026-12-04. The other sampling at 0.4 µm was checked: r0 = 0.122 m, so 13.9 pupil samples (8.80 mm) per r0 and 0.29 rad RMS uncorrected phase difference between neighbouring samples; the MDFT image repeats every λ/dx = 9.4″ (13.8″ at 0.59 µm), so on the 2.7″ detector only light more than 8″ from the star wraps in. Both are fine. The focal sampling is not (next item).
  - Amplitudes have unit power over the full pupil (Σ|amp|² = 1), so w_j is the number of detected electrons per base loop step: w_j = A · dt · F(λ_j) · T(λ_j) · QE(λ_j) · Δλ_j. A is the clear collecting area, F the source photon flux density (per unit time, area and wavelength), T the transmission (leaving out any losses already included in F) and Δλ_j the quadrature width. For a line source, the line-integrated flux replaces F · Δλ_j.
  - **NGS flux** (simplified by project owner, 2026-12-01; replaces the KAON 764 zero-point method). Like the LGS, the NGS is a magnitude plus one reference flux: F = 4.97 × 10¹⁰ · 10^(−0.4 m) photons/s/m²/µm at the telescope. The reference is Vega in I band (KAON 764, Table 8: 2556 Jy at 776.5 nm, with 1 Jy = 1.51 × 10⁷ photons/s/m² per unit Δλ/λ). F is held constant over each sensor's band, so w_j = A · dt · F · f · T_sensor · QE(λ_j) · Δλ_j, with A the clear collecting area.
    - *Approximation:* Vega's real flux per µm is about 46% higher at 0.64 µm (R, 3080 Jy) and about 20% lower at 0.87 µm (Z, 2301 Jy) (same table), and the guide star's color is ignored. Over the 0.4–1.1 µm tracker band (2026-12-04) the approximation is rougher: in B (0.44 µm, 4063 Jy; Bessell, Castelli & Plez 1998) Vega gives about 2.8× more photons per µm than the I-band reference (open item 13).
    - Atmospheric transmission, throughput and **sky background are ignored for now**. The `Detector.sky` fields stay at zero until a sky model is added (open item 13).
  - **LGS return flux** (equivalent R magnitude confirmed by KAON 1303, 2026-12-01). The return is quoted as the R magnitude of an equivalent star, calibrated as R = 7.5 ↔ 12.1 × 10⁶ photons/s/m² at the telescope (KAON 1303, section 4.2.9, from KAON 1129; Keck II TOPTICA laser at elevations ≥ 75°). The flux is F = 12.1 × 10⁶ · 10^(−0.4 (m − 7.5)) photons/s/m², or 7.6 × 10⁶ at m = 8. It is a line source, so w = A · dt · F · f · T_sensor · QE(589 nm), with A the clear collecting area.
    - *For now, throughput is ignored for every sensor* (project owner, 2026-12-01): f = T_sensor = 1.0 for the wavefront sensor and the tracker, and only detector QE is applied. KAON 1303 Table 7 gives 0.36 for the 589 nm WFS path, excluding QE.
    - *Check:* at m = 8, a fully lit 0.563 m subaperture receives about 2400 photons per 1 ms frame, or about 780 detected electrons with the 0.36 throughput and 89% QE. KAON 1303 (section 5.2.8) uses about 1000 photons per subaperture per frame.
  - Weights are computed once at setup; transmission and QE curves are not kept for the loop.
  - Cost grows roughly with the number of wavelengths. Use the fewest that keep PSF and centroid errors acceptable (open item 12). `steps_per_readout` does not reduce this cost, because `expose` runs on every step.
  - **Tracker sampling (project owner, 2026-12-01; for the former 0.59–0.96 µm band, see the 2026-12-04 rerun below): 7 wavelengths, oversample 17, in-place buffers.** From `benchmarks/bench_tracker_options.py` (RTX 5090 shared with another job). Each noiseless exposure was compared with a reference of 25 wavelengths and oversample 33 on the 1280² pupil, using the static OPD with a (0.07″, 0.03″) tilt, plus 10% and 100% of three KAON 1303 turbulence samples. Errors are the worst over those cases (1 pixel = 169 mas).

    | Option (others at reference) | ms per exposure | Worst centroid change, mas | Worst flux change |
    |---|---|---|---|
    | prysm calls, 25 λ, oversample 33 (before) | 12.15 | 0 | 0 |
    | in-place buffers (reference) | 11.34 | 0 | 0 |
    | 13 / 9 / 7 / 5 λ | 5.83 / 3.65 / 3.25 / 2.50 | 0.04 / 0.09 / 0.09 / 0.06 | — / — / −0.3% / +1.1% |
    | 3 / 1 λ | 1.04 / 0.68 | 0.71 / 2.34 | |
    | oversample 31 / 17 | 9.80 / 6.04 | ~0 / 0.07 | |
    | pupil averaged 2× / 4× before the MDFT | 4.41 / 2.95 | ~1 / 2 | |
    | TF32 matmuls | 9.62 | 0.04 | 0 |
    | **7 λ + oversample 17 (adopted)** | **2.01** | **0.13** | **−0.3%** |
    | 5 λ + oversample 17 | 1.11–1.54 | 0.12 | +1.1% |
    | 7 λ + pupil averaged 2× | 1.53 | 0.99 | +0.7% |

    - Wavelengths and oversampling cut the time the most at almost no cost in accuracy. Averaging the pupil gives a systematic error of about 1 mas, and TF32 saves little. The buffers alone save about 7%, but they remove every allocation from the loop (3.5).
    - `tracker_expose` was prysm's `from_amp_and_phase` and `MDFT.__call__` written out with `out=` into preallocated buffers; it matched the harness to 1e-8 on both the GPU and the CPU. *Since 2026-12-02 it calls prysm directly through the shared `prop.fwd_mdft` (1.4).*
    - Times on a shared GPU vary by up to about 30% between runs (5 λ + oversample 17 took 1.54 and 1.11 ms on two runs).
  - **Tracker sampling for the notched band (rerun 2026-12-04, idle RTX 5090).** One focal sample at oversample 17 is 9.9 mas, against λ/D = 7.5 mas at 0.4 µm, so the intensity is sampled below Nyquist (λ/2D) for every oversample under 45 (31 at 0.59 µm; 17 was already below it there). Same harness and test wavefronts as above; the reference is 13 + 37 wavelengths (about 0.014 µm apart) and oversample 65. **Adopted (project owner, 2026-12-04): 4 + 9 wavelengths (0.055 and 0.060 µm apart, about the former spacing) and oversample 25**, worst centroid change 0.11 mas, −1.1% flux, 2.27 ms per exposure.

    | Option (others at reference) | ms per exposure | Worst centroid change, mas | Worst flux change |
    |---|---|---|---|
    | reference / prysm calls | 23.05 / 24.56 | 0 | 0 |
    | 7+19 / 5+13 / 4+9 λ | 12.21 / 8.50 / 6.13 | 0.04 / 0.04 / 0.05 | −0.8% / −0.5% / −1.1% |
    | 3+7 / 2+5 / 2+3 λ | 4.71 / 3.30 / 2.39 | 0.13 / 0.38 / 0.37 | −2.5% / −5.1% / −5.9% |
    | oversample 45 / 33 / 25 / 17 | 14.85 / 11.40 / 8.68 / 6.24 | 0.01 / 0.04 / 0.07 / 0.17 | 0 / 0 / 0 / −0.2% |
    | pupil averaged 2× | 9.58 | 0.60 | +1.1% |
    | 4+9 λ + oversample 17 / 25 / 33 / 45 | 1.64 / 2.27 / 3.00 / 3.84 | 0.33 / 0.11 / 0.07 / 0.05 | −1.1% to −1.3% |
    | 3+7 λ + oversample 17 / 25 / 33 | 1.26 / 1.76 / 2.32 | 0.41 / 0.16 / 0.13 | −2.5% to −2.6% |
    | 5+13 λ + oversample 25 | 3.15 | 0.10 | −0.5% |

    - Oversample 17 now costs 0.33 mas on the new band (0.13 mas on the old one). Oversample 25 (adopted) brings it back to 0.11 mas for +0.6 ms. The flux change comes from the trapezoid rule on the QE curve (steep beyond 0.9 µm), not from the gap.
- **Static OPD.** Telescope aberrations and segment errors are fixed during a run (confirmed by project owner 2026-12-01). They are combined once at setup into one `(ny, nx)` map, `system.telescope.opd` (nm), which is added to every source's row after atmosphere sampling. The `Telescope` record holds this map as `opd`, with the pupil and the segment coefficients, windows and bases; `TelescopeConfig` holds its settings.
  - The PSD part uses the same `AberrationConfig` as each sensor's NCPA (Zernike modes optional), with piston, tip and tilt removed over the pupil.
  - Segment errors are piston only for now (project owner, 2026-12-01): one uniform random piston per segment, mean over the pupil removed, then scaled to `segment_piston` (120 nm, `TelescopeConfig`) RMS over the pupil. The mean is removed because a global piston has no optical effect. The scaling is applied to the coefficients, so `Telescope.segment_coefs` holds the actual pistons and `compose_segments(segment_coefs)` reproduces the segment part of `Telescope.opd`. Segment coefficients are therefore builder inputs, not state. Non-common-path aberrations are not included; each `expose` applies its own. Inputs are stored as OPD. A surface-height map is converted once on loading: near normal incidence, reflected OPD is 2× surface height, with the sign set by the model's convention.

**Actuators and control laws.** Each corrector has its own state record, its own `system` record and its own control law (inputs and rows below confirmed by project owner 2026-11-24):

| Actuator | State | Rows it acts on | Input |
|---|---|---|---|
| DM | `state.dm.actuators` | All sources | LGS WFS, with **tip and tilt removed** (focus kept) |
| DTT: downlink tip-tilt (fast steering mirror) | `state.dtt.command` | All sources | Tip-tilt sensor on the NGS |
| UTT: laser uplink tip-tilt mirror | `state.utt.command` | LGS rows only | Tilt measured by the LGS WFS |
| LGS WFS focus stage | `state.focus.command` (stage position, expressed as the assumed sodium range) | LGS rows only (read only by the LGS WFS) | Focus measured by the LBWFS (Shack-Hartmann on the NGS) |

- Each record in `system` stores the rows it acts on as a `slice` (same ordering rule as above), its influence functions or modes, and its control-law function.
- Laws are chosen in `config` through a registry, like sensors (e.g. integrator or leaky integrator now; tomographic or LQG later), and read the named measurements they need from `meas`. Inputs stay configurable even though the table above is the Keck LGS-mode default.
- **Tip/tilt removal costs nothing per step.** It is folded into the LGS WFS reconstructor at setup (reconstructor multiplied by a projector that removes tip and tilt), so the DM law is still one matrix-vector product. The LGS WFS tilt used by the UTT law is a separate small projection of the same slopes.
- A law updates only when its inputs were read out this step (a host-side dict-membership test, no device sync), so each loop runs at its own sensor's rate. Otherwise it returns its state unchanged. The focus stage therefore moves only at the LBWFS rate.
- **Per-loop delay.** Each law has its own `delay` in `config`, in units of base loop steps (1 / `cfg.loop_rate`), because each loop's latency (readout, compute, mirror or stage response) differs.
  - A command computed at step `k` is applied at step `k + delay`. The law pushes each new command into a small preallocated delay line in its state; `state.dm.actuators`, `state.dtt.command`, `state.utt.command` and `state.focus.command` are always the delay line's output, i.e. the command currently on the hardware.
  - The delay line is a shift register updated in place (fixed memory addresses, so it stays graph-capturable, 1.5). It is tiny compared with the wavefront arrays, even for HAKA's 2844 actuators.
  - A fractional delay is applied by linear interpolation between the two nearest stored commands. `delay = 1` reproduces the one-step default.
- Each state record holds the applied command plus that law's own memory (integrator state and delay line).
- **UTT physics:** the UTT command, plus the uplink atmospheric tilt (2.4), sets where the beacon sits on sky. On the downlink this appears as a pure tilt on the LGS rows only; NGS and science rows are unaffected.
- **Focus-stage physics:** the LGS WFS sees a focus term set by the mismatch between the true sodium centroid range and the stage range (2.4). The DM loop keeps focus and nulls that term, so moving the stage changes the focus the DM applies to every source. This is how the NGS-based LBWFS corrects focus errors caused by sodium-altitude changes, which the LGS WFS alone cannot tell apart from atmospheric focus.

The time step reads top to bottom as wavefront transformations. Each correction is added **only to the rows it acts on** (`opd[x.rows]`), so, for example, the UTT tilt and the focus-stage term reach only the LGS WFS, while the DTT and DM reach every source:

```python
def step(k, state, system, screens, cfg):
    """Advance one loop cycle (1 / cfg.loop_rate). k is a host-side int step counter."""
    opd = sample_atmosphere(screens, system.los_coords, state, cfg) # (n_src, ny, nx), all sources batched
    opd += system.telescope.opd                                     # all rows: telescope aberrations + segment errors

    # Corrections: in-place adds into the rows each actuator acts on
    opd[system.utt.rows]   += tilt(state.utt.command, system.utt)            # LGS rows only: beacon pointing on sky
    opd[system.dtt.rows]   += tilt(state.dtt.command, system.dtt)            # all rows: downlink fast steering mirror
    opd[system.dm.rows]    += dm_surface(state.dm.actuators, system.dm)      # all rows: deformable mirror
    opd[system.focus.rows] += focus_term(state.focus.command, system.focus)  # LGS rows only: range mismatch -> focus

    meas = {}
    for s in system.sensors.values():                               # from cfg.sensors: LGS SH, TT, LBWFS (SH)
        intensity = s.expose(opd[s.rows], s)                        # this step's light, oversampled
        frame = state.sensors[s.name].frame                         # light since the last readout (State.sensors)
        f = readout_fraction(k, s.detector.steps_per_readout)       # share of step before a readout (host, no sync)
        if f is None:
            frame = _accumulate(frame, intensity)                   # accumulate
        else:
            image = read_out(_accumulate(frame, f * intensity),     # bin, tile, add noise
                             s.detector, s.method.oversample, state.rng)
            meas[s.name] = s.measure(image, s)                      # centroid / slopes
            frame = (1 - f) * intensity                             # rest of the step starts the next frame

    for im in system.imagers.values():                              # from cfg.imagers, e.g. NIRC2, OSIRIS
        ...                                                         # expose; science frame accumulates in State, as for sensors

    return replace(state,                                           # separate law per actuator; each pushes
        t     = state.t + cfg.dt,                                   # its new command into its own delay line
        dm    = system.dm.law(meas, state.dm, system.dm),           # LGS WFS (tip/tilt removed) -> DM
        dtt   = system.dtt.law(meas, state.dtt, system.dtt),        # TT sensor -> DTT
        utt   = system.utt.law(meas, state.utt, system.utt),        # LGS WFS tilt -> UTT
        focus = system.focus.law(meas, state.focus, system.focus),  # LBWFS focus -> LGS WFS focus stage
    )
```

### 1.5 CUDA-graph capture (set aside 2026-12-02)

CuPy can record the step into a CUDA graph with `Stream.begin_capture()` / `end_capture()` and replay it with one launch per step, removing per-kernel launch overhead. Constraints that shape the code now:

- Capture requires a non-default stream; synchronous device↔host transfers are not allowed during capture.
- A graph replays fixed memory addresses, so every per-step array must be **preallocated and written in place**, and time-varying scalars (t, wind shifts, gains) must live in **device arrays** rather than Python floats.
- Run one warm-up step before capture so cuFFT plans and memory-pool blocks already exist.
- Python-side branching (e.g. switching screen providers, recomputing LGS kernels) happens outside the graph, between replays.
- Multi-rate readouts change which kernels run, so capture one graph per distinct readout pattern (e.g. "every step" and "every step + LBWFS readout") and pick the graph in Python from `k`.
- The CPU backend (NumPy) runs the same `step` without capture.

Writing the step in this "preallocated, in-place, no host sync" style from the start keeps graph capture a drop-in option rather than a rewrite. *Since 2026-12-03 the atmosphere sampler and the DM/DTT surfaces allocate (1.4), so the step would need the stream-ordered pool or buffers again before capture.*

**Capture test (2026-12-02, CuPy 14.2, CUDA 13.0, RTX 5090): not a drop-in yet.** Each sensor's `expose` was captured on a non-blocking stream and replayed.
- **cuBLAS cannot be captured through CuPy.** Every CuPy cuBLAS wrapper calls `cublas.setStream` first, and CuPy raises `NotImplementedError: calling cuBLAS API during stream capture is currently unsupported` while a stream is capturing. This blocks the tracker and Shack-Hartmann MDFT matmuls and the DM surface (`gy @ A @ gx_t`), even though the tracker's exposure allocates nothing. Ways around it, untested: cuTENSOR contractions, a custom kernel, or a CuPy release that lifts the restriction. All but the last are CuPy-specific code.
- **Allocations inside a captured region corrupt memory with the default pool.** The Shack-Hartmann stages after the MDFT (elongation FFTs, field stop, binning, tiling) captured and replayed correctly, but the FFT temporaries return to the pool after capture and are reused by later arrays, which each replay then overwrites (3 of 40 decoy arrays changed). Fixes: cuFFT plans writing into preallocated output (`PlanNd.fft(a, out, ...)`), or the stream-ordered `MemoryAsyncPool`, whose allocations a graph records. With `MemoryAsyncPool` no decoys changed, but the results were NaN even without capture, cause not found, so that route is unverified.

**Headroom benchmark (2026-12-02, `benchmarks/bench_graph_headroom.py`, resolves open item 7): little to gain.** **Decision (project owner, 2026-12-02): graph capture is set aside for now.** A graph only removes CPU launch cost, so the most it can gain is eager time ÷ GPU-only time. GPU-only time was measured by queueing the work behind a spin kernel and timing it with CUDA events. Default config, RTX 5090 shared with a MAOS job (tiny op + sync 231 µs median; idle is tens of µs), two runs agreeing to 1%:

| Stage | Eager ms | GPU-only ms | Max speedup |
|---|---|---|---|
| Whole step | 8.27 | 8.08 | 1.02–1.03× |
| Atmosphere (extrude + sample) | 5.27 | 5.40–5.55 | none |
| Tracker expose | 1.73–1.76 | 1.74 | none |
| Tracker expose + measure | 1.97 | 1.86 | 1.06× |
| WFS expose | 0.58–0.60 | 0.58 | 1.01–1.03× |
| WFS expose + measure | 0.92 | 0.75 | 1.22× |

- The step is GPU-bound: the CPU queues its launches faster than the GPU runs them, so launch overhead is hidden. Only short, launch-heavy stages (Shack-Hartmann readout) show any headroom.
- Per tiny kernel, eager launch costs 4.1 µs and graph replay 1.4 µs. A step is about 260–340 launches (a stream holds about 1024 pending launches; 3 steps fit, 4 do not), so even on an idle GPU a graph could save at most about 1 ms of about 7 ms per step.
- The step contains no host sync: all of it queues behind the spin. An apparent sync in an earlier run was the 1024-launch queue filling up.
- KAPA adds work per kernel (sources are batched), not kernels, so it is more GPU-bound still.
- Recheck on an idle GPU before revisiting; the conclusion holds unless the GPU-only time falls well below the launch time. *Rechecked 2026-12-03 on the idle RTX 5090 (tiny op + sync 7 µs) with the allocating sampler: whole step 4.30 ms eager, 4.28 ms GPU-only (1.00×); atmosphere 2.69 / 2.68 ms; Shack-Hartmann expose + measure 0.50 / 0.49 ms (1.01×). Per tiny kernel: 3.5 µs eager, 0.8 µs replayed. The conclusion holds.*

### 1.6 Telemetry

Write per-step outputs (slopes, DM/DTT/UTT/focus-stage commands, Strehl, PSF accumulations) into preallocated device ring buffers; copy to host and to disk in chunks (e.g. every 1,000 steps), never per step.

## 2. LGS implementation

### 2.1 Standard three-stage decomposition

1. **Uplink → spot at the sodium layer.** Gaussian kernel of given FWHM (default). Full uplink wave optics is not needed unless studying spot size or photon return.
   - *Default FWHM (2026-12-01, provisional):* 0.92″, the quadrature sum of the uplink terms in KAON 1303 Table 21: laser beam quality 0.45″, focus on the sodium layer 0.40″, launch telescope diffraction 0.30″, and uplink seeing 0.63″ (median seeing, KAON 1303 Table 1). Downlink seeing and perspective elongation are left out because the model simulates them. The same table's predicted total of 1.41″ on axis matches the measured Keck I LGS spot sizes of 1.5–1.8″.
   - The uplink seeing is a long-exposure value that includes uplink tip-tilt, which the UTT loop partly removes (residual 39 mas, KAON 1316, section 2.2), so 0.92″ is somewhat large for a corrected uplink.
2. **Beacon.** Sodium layer as thin sub-layers weighted by the density profile, including geometric dilution and two-way transmission (Brown et al. 2004, eq. 3). Three sub-layers already captured the 3D beacon well in that study.
3. **Downlink.** Trace turbulence **once per LGS at the sodium centroid range**. The differential cone effect across the sodium thickness is negligible at Keck subaperture sizes (Brown et al. 2004). The sodium thickness enters only through the elongation kernel (MDFT method) or the sub-layer focus terms (Fresnel method); see 3.4.

### 2.2 Elongated spots

- Elongation direction and length per subaperture are computed from the **launch position** (a per-system parameter) and the sodium profile.
- All three target systems launch from behind the secondary, so elongation is radial about the pupil center and grows with subaperture distance from it. Keep launch position as a parameter anyway (costs nothing; allows side-launch studies).
- Kernel construction following COMPASS (`shesha/init/lgs_init.py`): convolve the 1D sodium profile with a 1D Gaussian along the elongation axis, multiply by a Gaussian across it, rotate to the subaperture azimuth.
  - *Implemented 2026-11-24 (`lgs.elongation_kernels`):* the same kernel, evaluated directly on the grid as the photon-weighted sum of isotropic Gaussian uplink spots at each sodium sample's angle b·(1/R_c − 1/R). It is separable, so it reduces to one batched matrix multiply, with no rotation or interpolation. Kernels sum to 1 and are centred on the sodium centroid (2.3). One kernel set serves all LGS that share a launch position.
- Precompute kernels; apply as batched FFT convolutions with the subaperture PSFs. This applies to the per-subaperture MDFT method (3.3). The Fresnel method needs a different treatment because the elongation varies across the focal plane (3.4).

### 2.3 Sodium profile interface

- Represent the profile as arrays `(altitudes_m, densities)`.
- A future time-varying profile is a function `profile(t)` returning the same arrays; kernels are recomputed (batched, on GPU) only when the profile changes. MAOS replays measured profiles with linear interpolation in time (Wang & Ellerbroek).
- **Default (confirmed by project owner 2026-11-24):** a single Gaussian at 90 km above sea level with 10 km FWHM, consistent with the Maunakea values in KAON 1303 Table 4 (mean altitude 90 km, mean thickness 10 km) (`lgs.sodium_profile`, which also takes a sum of Gaussians or measured arrays). No Maunakea-specific peer-reviewed profile was found. The default follows long-term lidar statistics (mean centroid 90.8 km; Pfrommer & Hickson 2014, near Vancouver). Site altitude is Keck, 4145 m.
- **Centroid definition:** photon weights w ∝ n(h)/h² (geometric dilution, Brown et al. 2004). The centroid height H_c is set by 1/H_c = Σ w/h, because defocus goes as 1/H. With the default profile, H_c ≈ 85.2 km above Keck. This H_c is the LGS height used for line-of-sight sampling (2.1) and the true range behind the focus-stage term (2.4), and the elongation kernels are centred on it, so the kernels add no extra focus.

### 2.4 Focus and tip-tilt (structure now, loops later)

- **Root cause of lost LGS focus:** changes in the sodium centroid altitude are indistinguishable from atmospheric focus (Pfrommer & Hickson; Herriot et al. 2006). The 3D structure separately causes quasi-static "LGS aberrations" (Clare et al.; up to 1200 nm RMS on Keck II).
- Keep the **true sodium centroid range** separate from the **WFS focus-stage (assumed) range**; treat the latter as state (`state.focus.command`), driven by the LBWFS focus loop (1.4). The difference appears as focus in the diffractive WFS images automatically.
- Future additions, each as a separate function: tip-tilt (and differential focus) projection out of LGS measurements (Gilles & Ellerbroek); LBWFS reference-centroid updates, as on Keck; uplink tip-tilt, sampled from the same shared screens over the launch-telescope footprint.

### 2.5 Multi-LGS

Vectorize everything over an LGS index so one LGS (Keck I, HAKA) and four LGS (KAPA) run through the same code path.

## 3. Shack-Hartmann WFS modeling

*prysm functions named here were checked against the prysm 0.22 source (GitHub master, 2026-07-25). prysm units: pupil coordinates and focal lengths in mm, wavelength and focal-plane coordinates in µm.*

### 3.1 Two propagation methods, chosen from the sampling parameters

*Current build (2026-12-01): MDFT only, with the field stop (3.3); there is no `method` setting. The Fresnel method and `"auto"` selection below are the long-term design.*

| Method | Use when | How | prysm functions |
|---|---|---|---|
| `"mdft"` (per subaperture) | Crosstalk between subapertures is negligible | Cut the pupil field into subapertures; propagate each to its own detector window with a matrix DFT | `prysm.propagation.dft.prepare_executor(..., kind="mdft")` |
| `"fresnel"` (full lenslet array) | Crosstalk matters | Multiply the full pupil field by a lenslet-array phase screen; propagate one lenslet focal length by angular spectrum | `prysm.x.shack_hartmann.shack_hartmann`, `prysm.propagation.angular_spectrum_transfer_function` |

- Each `shack_hartmann` entry in `config` sets `method = "auto" | "mdft" | "fresnel"`, the physical lenslet pitch and focal length, pixels per subaperture, pixel scale, oversampling factor and a crosstalk tolerance.
- The choice is made **once at setup**. *Changed 2026-12-02 (project owner):* the builder chooses the method record (`PropMDFT` now; a Fresnel record later), and `sh_expose` branches on the record's type to call its forward function (`fwd_mdft` for `PropMDFT`; later, e.g., `fwd_fresnel` for a `PropFresnel` or `fwd_angular_spectrum` for a `PropAngularSpectrum`), so `step` is unchanged. A full-array method propagates the whole lenslet array at once, not per window, so its branch will differ in more than the forward call.
- Both methods hand the same thing to `measure`: a detector frame of shape `(n_src, n_pix, n_pix)` (or per-subaperture windows), so centroiding, noise and telemetry code is written once.

### 3.2 When crosstalk matters

- The key parameter is the **lenslet Fresnel number** N_F = p² / (λ f), with p the lenslet pitch and f its focal length. It is unchanged by pupil magnification, so compute it from the physical lenslet. The detector window under one lenslet (width p) spans N_F diffraction widths (λ f / p).
- Light spills into neighbouring windows when the spot is not small compared with that window. Contributors to spot size:
  - diffraction, including the slowly decaying sinc² wings of a square lenslet;
  - seeing within the subaperture, about λ / r0 when d > r0;
  - LGS elongation, up to about (D/2)·Δh / H² at the pupil edge;
  - the uplink spot size;
  - large tip/tilt excursions (e.g. before the loop closes).
- Diffraction-only sanity check: for a centred spot behind a square lenslet, the fraction of energy outside the window along one axis is about 2 / (π² N_F) (about 1% at N_F = 20).
- **`"auto"` selection (setup only):** run the MDFT method with each window enlarged to 3×3 subaperture widths, for the worst-case subapertures (pupil edge, maximum elongation) and a sample turbulent screen at the configured r0. Measure the fraction of each subaperture's energy that lands outside its own window. Choose `"fresnel"` if it exceeds the crosstalk tolerance, otherwise `"mdft"`, and log the value. This reuses the MDFT code and captures all contributors at once.

### 3.3 MDFT method (no crosstalk)

Per sensor, batched over all sources and subapertures:

1. **Subaperture extraction.** Choose the pupil grid so each subaperture has an integer number of samples m and subaperture edges fall on sample boundaries. A `(n_src, ny, nx)` OPD then reshapes to `(n_src, n_y, m, n_x, m)` and is copied once into a preallocated `(n_src, n_sub, m, m)` buffer. Compute every subaperture in the square grid, including ones outside the pupil, and mask afterwards; this avoids a gather (fancy indexing), and the extra cost is small (400 vs. about 240–250 valid subapertures on the Keck I 20×20).
   - **Keck I wavefront sensor:** the 3.89 mm pupil on 0.2 mm lenslets (KAON 1304) gives 0.563 m of telescope pupil per lenslet. The pupil grid therefore spans the lenslet array, 20 × 0.563 m = 11.26 m, with 1280 samples (64 per lenslet). The 10.949 m pupil (KAON 1303, Table 6) is centred, so the outer lenslets are partly lit. This is close to the 11.25 m DM-controlled aperture with 0.5625 m actuator pitch in KAON 1303 (section 4.1.2, Fig. 2). The old 10.95 m grid clipped the pupil: `keck_primary` draws it about 10.93–10.97 m across.
2. **Field.** For each wavelength: precomputed amplitude (pupil × subaperture mask, normalized as in 1.4) × exp(i 2π OPD / λ).
3. **Focus.** One prysm MDFT executor per (wavelength, sampling), shared by all subapertures. prysm's `MDFT` applies `Ey @ U @ Ex.T`, which broadcasts over leading axes, so the whole `(n_src, n_sub, m, m)` stack goes through in one call. This was checked with prysm 0.22: the batched result matches a per-subaperture loop. The output window is (pixels per subaperture × oversampling) samples at (pixel scale / oversampling).
   - **Reducer.** The reducer relays the lenslet focal plane to the detector with magnification M (0.48, KAON 1304), so the effective lenslet focal length is M · f (1.152 mm for LA3). In lenslet-plane pupil coordinates (0.2 mm pitch), using M · f puts the focal plane directly in detector units (24 µm pixels, 4 per lenslet). In telescope pupil coordinates, multiply by D / d_lenslet (10.95 m / 3.89 mm), giving 3243 mm. Compute N_F from the physical lenslet, not the effective focal length: 28.3 at 589 nm for LA3.
   - Angle-unit convenience: with `efl = 206.265` mm, 1 µm in prysm's focal plane equals 1 arcsec on sky.
   - Light falling outside the window is dropped, not wrapped. That is the no-crosstalk approximation.
4. **Intensity.** Add w_j |E_j|² to the oversampled image, repeating steps 2–4 for each wavelength (1.4). Steps 5–7 run once, on the sum.
5. **LGS only:** convolve each subaperture's spot with its precomputed elongation kernel (2.2), as a batched FFT convolution on the oversampled grid.
6. **Field stop.** Multiply each subaperture's image by a circular mask of the field-stop diameter, centred on its window. Optional (2026-12-02, project owner): `field_stop` defaults to `None` (no stop) in `ShackHartmannConfig`, so omitting the TOML key gives none; the `ShackHartmann` record's `field_stop` may be `None` but has no default, like `beacon`. The default config keeps 6.0″. For LA3 this is 6.0″, just inside the 6.1″ 4-pixel window (4.36 mm at 0.727 mm/″; KAON 1304, section 6.2). It comes after step 5 because it clips the extended LGS image.
   - The real stop is at the WFS focal plane, before the lenslets. Applying it to each subaperture's image ignores the small blur it adds in the pupil (about λ / 6″ ≈ 2 cm, versus 0.56 m subapertures).
   - Because the stop is no wider than the window, almost no light can reach neighbouring windows, so the MDFT no-crosstalk assumption holds for this sensor.
   - Not modeled: the pixel-scale variation within a lenslet, up to 12% for the outermost pupil and lenslets at 1.5″/pixel (KAON 1304, section 6.5). A single LGS uses one of the four off-axis pupils.
7. **Detector:** bin the oversampled grid to pixels (reshape and sum) and add it to the frame. Noise is added at readout (1.4).

Cost is dominated by two batched matrix multiplies per step, which is small.

### 3.4 Fresnel method (crosstalk)

1. **Lenslet screen.** `prysm.x.shack_hartmann.shack_hartmann(pitch, n, efl, wavelength, x, y)` returns the complex screen exp(−i 2π r² / (2 f λ)) for each lenslet. Build it once per wavelength at setup; it loops over lenslets in Python, which is fine outside the hot loop. In pupil-referred coordinates use the pupil-referred pitch d and focal length f′ = f·(d/p)², which keeps N_F the same.
2. **Field.** E = amplitude × exp(i 2π OPD / λ) × screen over the full pupil, shape `(n_src, N, N)`.
3. **Propagate a distance f′** by angular spectrum, using a transfer function precomputed with `angular_spectrum_transfer_function`: `ifft2(fft2(E) · tf)`, batched over leading axes. Pad by a guard band of a few lenslets (not necessarily 2×) so light leaving the edge of the array does not wrap onto the opposite side.
4. **Intensity.** Add w_j |E_j|², repeating steps 2–4 for each wavelength with that wavelength's screen and transfer function (1.4). Steps 5 and 6 run once, on the sum.
5. **LGS only:** convolve with the uplink spot (see LGS elongation below).
6. **Detector.** Crop the guard band, resample to the detector pixel grid, and add the result to the frame. Noise is added at readout (1.4).
   - **The pupil grid and detector grid are independent (confirmed by project owner 2026-12-01):** the detector pitch need not divide the pupil sample spacing.
   - Fourier-resample to the pixel pitch / k, crop, then sum k × k samples per pixel. For example, with k = 2: 1280 samples at 6.25 µm → 1240 at 6.45 µm → 620 pixels at 12.9 µm. Include the half-sample shift that aligns bin edges with lenslet edges, and scale by 1/zoom² to conserve energy (`up_then_down` in `dev.ipynb`).
   - The resampled spacing must still sample the spot: pixel pitch / k ≤ λf / 2p at the shortest wavelength.

**Propagation sampling limits.** Angular spectrum keeps the sample spacing, so the field at the lenslet focus has the same spacing dx as the pupil, before step 6 resamples it. With q = p / dx samples per lenslet (physical units, propagation distance f):

- **Lenslet phase:** its highest local frequency, at the lenslet edge, is p / (2λf), which must not exceed 1 / (2 dx). This gives dx ≤ λf / p, i.e. **q ≥ N_F**. A local wavefront slope that moves a spot by Δ raises this to q ≥ N_F + 2pΔ / (λf). (prysm's docstring recommends at least 32, and 64–128 for strongly aberrated beams.)
- **Spot intensity:** its cutoff frequency is p / (λf), so dx ≤ λf / (2p), i.e. **q ≥ 2 N_F**. This also covers the lenslet-phase limit for spots that move as far as the window edge (Δ = p / 2).
- **Transfer function not aliased** (Voelz & Roggemann 2009): dx ≥ λf / L for padded grid width L, i.e. **q ≤ (L / p)·N_F**.

N_F ∝ 1/λ, so check the two lower limits at the shortest wavelength and the upper limit at the longest. Pixels per subaperture is **not** a propagation limit. Whole-number binning (q a multiple of the pixels per subaperture) is only needed if step 6 bins without resampling. These are Nyquist limits for an ideal quadratic lens. Sharp lenslet and pupil edges are not band-limited, so confirm accuracy with a convergence test.

**Acceptance check.** Before using a sampling, compare it with a grid at least 4× finer, both resampled to the detector, with turbulence and a guard band. Do this for the Keck I wavefront sensor once its design is known (open item 10).

**LGS elongation.** Elongation varies across subapertures, so it cannot be one convolution of the whole focal plane. Instead, model the sodium layer as N_L thin sub-layers (Brown et al. 2004). Each sub-layer j is a point source at range H_j, which adds a focus term ∝ (1/H_c − 1/H_j) to the LGS rows, relative to the sodium centroid range H_c (2.3), centred on the launch position (pure focus for centre launch; focus plus tilt for side launch). Propagate each sub-layer, then sum the intensities using the photon weights that define H_c (2.3). Elongation, and the crosstalk it causes, then come out of the physics. Finish with one convolution by the uplink spot, which is the same angular kernel for every subaperture.

- **The reference is the centroid, not the stage.** `step` already adds the stage mismatch, ∝ (1/H_stage − 1/H_c), through `focus_term`. The two terms add up to (1/H_stage − 1/H_j); measuring the sub-layers from the stage would count the mismatch twice. The sub-layer terms therefore do not change when the stage moves, and are rebuilt only when the sodium profile or viewing geometry changes.
- Enough sub-layers are needed that adjacent images at the pupil edge are offset by no more than about λ / 2d: N_L ≳ elongation / (λ / 2d). Rough Keck estimate: elongation ≈ (5 m × 10 km) / (90 km)² ≈ 1.3″ against λ / 2d ≈ 0.11″ (589 nm, 0.56 m subapertures), so about 12 sub-layers. Brown et al. found 3 adequate for their system.
- All (LGS, sub-layer) fields go through as one batched FFT stack, so cost scales with N_L.

**Cross-check.** Where crosstalk is negligible, the two methods must agree on spot images and centroids. This is the main validation test for both. The shared MDFT executor centres each window on its lenslet, whereas Fresnel resampling uses one continuous pixel grid. If a whole number of pixels does not exactly span the lenslet pitch, account for the offset before comparing.

### 3.5 Performance

- MDFT method: two batched matrix multiplies per sensor per step; negligible next to the atmosphere.
- Fresnel method example: 20 subapertures × 64 samples = 1280 samples across, padded to about 1400²; complex64 ≈ 16 MB per field. Four LGS × 12 sub-layers ≈ 0.75 GB, and 48 forward + inverse FFTs per step. Benchmark before committing.
- Detector resampling, 1280² → 620² (RTX 5090, 2026-12-01): `up_then_down` in `dev.ipynb` took 21.4 ms because its float64 `fftfreq` ramp promotes the calculation to float64. A float32 ramp took 0.79 ms (2e-6 difference, as defined in 3.4). Apart from the final clip at zero, the operation is linear and separable, so it can be precomputed as one real float32 matrix R of shape (620, 1280) and applied as R @ I @ Rᵀ: 0.10 ms, 3e-5 difference. R is the candidate for the hot loop (not yet implemented).
- Graph capture: prysm's `MDFT.__call__` and `angular_spectrum` allocate their outputs. Hot-path versions should use `matmul(..., out=)` and cuFFT plans writing into preallocated buffers, translated from prysm and citing it (open item 6). *Done for the tracker (2026-12-01, 1.4):* `tracker_expose` allocates nothing in its wavelength loop. *Done for the Shack-Hartmann (2026-12-02):* it uses the same in-place `mdft_intensity`. *Reverted the same day (project owner):* graph capture is set aside (1.5), so both sensors call prysm directly for readability (1.4); the measurements below describe the in-place version. Two sources of allocation remain, counted with a CuPy memory hook: the LGS elongation FFTs (3 per exposure, 80 MB; CuPy's FFT functions have no `out=`, so removing them needs cuFFT plans, i.e. CuPy-specific code), and CuPy's batched `matmul`, which builds small per-window pointer arrays (6 × up to 3.2 kB per product). The tracker's exposure allocates nothing.
- One `opd` grid shared by all instruments (1.4) may be coarser than the Fresnel method's q requires. Either sample the whole stack at the finest grid any instrument needs, or sample the atmosphere separately per sampling group (open item 9).

## 4. Atmosphere

### 4.1 One shared atmosphere for every source

All sources (LGS, NGS, science) sample the **same** set of frozen-flow layers. This is required for correctness: cone effect, anisoplanatism and tomography only emerge when sources share turbulence. It is also the cheapest option, since screens are generated once and each source costs only an interpolation per layer. MAOS, COMPASS, OOMAO and OOPAO all use this design.

### 4.2 Geometric line-of-sight sampling

For source *k* (direction θ_k, range H_k; H = ∞ for an NGS) and layer *l* (height h_l, wind v_l):

φ_k(x, t) = Σ_l φ_l( x·(1 − h_l/H_k) + h_l·θ_k − v_l·t )

- Scale h and H by 1/cos z for zenith angle z; scale r0 by (cos z)^(3/5).
- The (1 − h/H) factor is the cone effect.
- Coordinates depend only on fixed geometry, so they are **precomputed once**; each time step adds only the wind shift.
- **Separable (confirmed by project owner 2026-11-24).** Layers stay aligned with the pupil-grid axes, and the map is a scale plus a shift, so the coordinates are stored as one x vector and one y vector per (source, layer) (`atmosphere.los_coordinates`). Wind direction is arbitrary and enters only as the shift. This rules out per-source pupil rotation, which current scope does not need.
- Heights are given above the telescope at zenith; the zenith angle is applied inside `los_coordinates`.

### 4.3 Units

Store screens as **OPD in nm**, not radians. The same screens then serve 589 nm LGS, visible/IR NGS and science wavelengths, and match prysm's convention of phase in nm (`Wavefront.from_amp_and_phase`).

### 4.4 Validity

Geometric (thin-screen, no scintillation) propagation is valid when the Fresnel scale √(λh) is much smaller than a subaperture: about 8 cm at 589 nm and 10 km, versus about 50 cm subapertures on the current Keck 20x20 WFS. **Re-check for HAKA's finer sampling.** If scintillation is ever needed, keep the shared screens but replace the line-of-sight sum with per-source Fresnel propagation (prysm `angular_spectrum`), at much higher cost per source.

### 4.5 Screen providers (swappable)

Screen generation sits behind a small functional interface so the provider can be chosen per run.

1. **FFT screens (default, runs of a few seconds).** `atmosphere.fft_layers` / `von_karman_screen`. *Departure from the original plan (confirmed by project owner 2026-11-24):* the prysm functions are not used.
   - The local prysm `abc_psd` is a/(1+(ν/b)^c), not a/(1+(ν/b)²)^(c/2), so it cannot produce von Kármán turbulence.
   - `synthesize_surface_from_psd` scales correctly (it gives Σ√(PSD·Δf²)), but every Fourier mode has a fixed amplitude, so the statistics are wrong for turbulence. It also uses an unseeded global RNG.
   - The project generator uses complex-Gaussian coefficients with the exact von Kármán constant (0.0229), a seeded `np.random.default_rng` through `prysm.mathops`, and prysm `fftfreq`/`fftrange` (Johansson & Gavel 1994; Schmidt 2010 listing 9.2).
   - Periodic by default; wrap-around shifts are fine while the screen is larger than the meta-pupil.
   - FFT screens under-represent low spatial frequencies (including tip-tilt). Subharmonics (Lane et al. 1992; Schmidt 2010 listing 9.3, via aotools `ft_sh_phase_screen`) are **opt-in**, because they make the screen non-periodic. With subharmonics on, the footprint plus the full wind travel must stay on the screen; `atmosphere.check_coverage` enforces this.
   - Checked against theory (100 screens, 256², L0 = 25 m): the structure function is 0.97–0.99 of theory from 4 to 64 px with subharmonics, and 0.82 at 64 px without them. At 1 px it reads about 0.9 either way, because the FFT method cuts off power above Nyquist.
2. **Infinite screens (long runs).** `atmosphere.infinite_layers` / `extrude_layers`: Assémat & Wilson (2006) von Kármán extrusion, translated from aotools `PhaseScreenVonKarman` (stencil of 2 full lines). Confirmed by project owner 2026-11-24:
   - Extrudes along both x and y, as COMPASS does, so any wind direction works on an axis-aligned screen (keeping the sampling separable, 4.2). By isotropy, one (A, B) pair serves all four sides. A does not depend on r0; B is built for r0 = 1 m and scaled per layer, so all layers with a common L0 and dx share the operators.
   - Each layer is an n×n **ring buffer**: logical pixel u is stored at u mod n, so extruding a line overwrites the oldest line and nothing is copied. The sampler uses the same modulo addressing as for periodic FFT screens.
   - The window follows w = floor(−v t / dx). The number of lines to add each step is computed from host-side t (no device sync). Lines are added in rounds batched over layers. This runs outside a captured CUDA graph (1.5).
   - **Block size (`block`, default 2 since 2026-12-03, 1 before; added 2026-11-24 at project owner's request).** Each extrusion draws `block` lines jointly, conditioned on the stencil. B is (block·n)², so per-line work grows with block, while the number of rounds (about 20 small array operations plus Python each) falls as 1/block.
     - CPU is limited by memory bandwidth in the matrix multiplies. Apple M4, n = 1024, 7 layers: 0.38 ms per line at 1, 0.74 at 4, 3.0 at 16. *Ryzen 9 9950X3D, default config (2026-12-03):* extrusion per step at block = 1, 2, 3, 4, 8 took 0.74, 1.21, 1.59, 3.07, 9.4 ms at 9.5 m/s and 1.51, 1.35, 2.24, 4.63, 15.0 ms at 20 m/s, with setup 0.6, 1.2, 2.1, 3.5, 35 s. Block 1 or 2 is best; either is under 1% of the ~190 ms CPU sampling, so the GPU default of 2 is kept for the CPU too.
     - GPU: **block = 2 (project owner, 2026-12-03)** from a rerun on the idle RTX 5090 (tiny op + sync 7–8 µs), default config, 2000 steps: extrusion per step at block = 1–8 took 0.37, 0.34, 0.34, 0.35, 0.36, 0.38, 0.39, 0.41 ms at 9.5 m/s and 0.72, 0.42, 0.42, 0.45, 0.50, 0.54, 0.59, 0.63 ms at 20 m/s; sampling 2.61 ms in every case; setup 0.2 → 4.6 s and B 0.01 → 0.43 GB from block 1 to 8. The fewest rounds come when block is at least the pixels a layer moves per step (1.1 px at 9.5 m/s, 2.3 px at 20 m/s on the 8.8 mm grid), and past that the larger B costs more than it saves. Block 2 costs 2 extra screen samples (1284²), 0.1 s of setup and 0.02 GB; it ties block 3 at both speeds. The best values for CPU, idle GPU and busy GPU are summarized in the `atmosphere.infinite_layers` docstring.
     - *Earlier (2026-12-01), under contention:* block = 1 for now (project owner), from an RTX 5090 benchmark with the 1282² screens and 7 layers. Larger blocks gave no measurable gain: per step, extrusion took 2.09, 2.07, 2.13 and 2.21 ms for block = 1, 2, 4 and 8 at 9.5 m/s (2.26, 2.21 and 2.40 ms for 1, 4 and 8 at 20 m/s), while setup grew from 0.4 to 9.4 s and B from 0.01 to 0.43 GB. Adding new lines costs only about 0.1–0.5 ms per step, so the earlier assumption that per-round launch overhead dominates did not hold. Sampling took about 6.3 ms per step in every case; the fused kernel (4.6, open item 5) is the larger saving.
       - *Caveat:* another user's MAOS run held the GPU at about 90% utilization throughout. A trivial operation plus synchronization took a median 237 µs (p90 2.2 ms) instead of tens of µs, and extrusion still took 1.91 ms per step with no wind (nothing to add), so absolute times are inflated. Rerun on an idle GPU before relying on them with `benchmarks/bench_extrusion_block.py`, which checks for contention first; the block comparison was made under the same conditions.
     - The window stays within block − 1 lines of the wind shift, so the footprint needs that much extra margin; `check_coverage` enforces it.
   - Initial screens come from the FFT generator with subharmonics. Checked: the structure function is 1.01–1.03 of theory after extruding more than 2 screen widths on both axes. Frozen flow is exact through 400 steps (more than 3 screen widths).
   - Fried & Clark (2008) (aotools `PhaseScreenKolmogorov`) was not adopted because it has no outer scale.

Sizing example: at about 2 cm pupil sampling, a 20 m/s layer moves 1.2 km (about 60,000 pixels) in 60 s. A square FFT screen that size is impractical, which is why the infinite provider is needed for longer runs.

### 4.6 Performance guidelines

- One batched bilinear gather over (source, layer) on the GPU per time step.
  - **Implemented (`atmosphere.sample_atmosphere`; two separable passes since 2026-12-04, project owner).** The sample positions are separable (one vector per axis for every (source, layer)), so bilinear interpolation runs as two 1-D passes. (1) Along y: one `np.take(..., axis=0)` copies the two screen rows under every output row from the `(n_layer · n, n)` screen stack, and they are blended with the y weights. (2) Along x: the result is transposed so its columns are rows of an `(n_src · n_layer · n, ny)` stack, the same row `take` gathers the two neighbours, and one `np.einsum('csli,cslij->sij', ...)` blends them and sums over layers. The result is transposed back. The gathers are indexed by small `(2, n_src, n_layer, n_out)` arrays, so no per-sample index array is built. Same `prysm.mathops` code on CPU and GPU, no host syncs.
    - *Measured 2026-12-04 (idle RTX 5090, default config, `benchmarks/bench_atmosphere_sampler.py`):* **1.76 ms per sample** (flat take 2.60 ms, −32%); CPU **75 ms** (flat take 188 ms, 2.5× faster). It matches the flat take to 0.0007 nm (GPU) and 0.0024 nm (CPU) on about 1000–1600 nm RMS, and both differ from `scipy.ndimage.map_coordinates(order=1, mode="grid-wrap")` with float64 positions by the same ≤ 0.15 nm, from the float32 sample positions. Per part on the GPU: indices 0.14 ms, row take 0.25 ms, y blend 0.48 ms, transpose 0.22 ms, second take 0.34 ms, x blend and layer sum 0.36 ms (`einsum`; separate blend and sum 0.59 ms; `einsum` for the y blend is slower, 0.74 ms).
    - The y blend (`a + w · (b − a)`, three elementwise passes over 92 MB) is now the largest part. A fused kernel would remove most of the remaining elementwise traffic, but it would be the first CuPy-specific code. *Not now (project owner, 2026-12-04); kept as a possible future optimization (open item 15).*
    - *History.* Until 2026-12-04 the sampler took the four corners of every sample in one flat `np.take` over the flattened layer stack, indexed by a `(2, 2, n_src, n_layer, ny, nx)` array (370 MB for the default config), then weighted and summed them: about 40 passes of memory traffic over (n_src, n_layer, ny, nx). *2026-12-02:* an allocating version (four corner takes) was tried and reverted (GPU 4.85 → 5.4 ms). *2026-12-03 (project owner):* the sampler allocates (no `SampleBuffers`): 2.53 → 2.61 ms on the GPU, 201 → 188 ms on the CPU. Gathers indexed by several arrays, `screens[layer, iy, ix]` per corner (5.62 ms) or x along every screen row then `take_along_axis` along y (5.80 ms), are over 2× slower on CuPy; the 2026-12-04 two-pass sampler avoids both.
- float32 throughout unless a test shows otherwise.
- All array operations through prysm's backend shim (`prysm.mathops`), so `set_backend_to_cupy()` / `set_backend_to_defaults()` swap GPU and CPU.
  - *Default (2026-12-02):* importing `keck_prysm` selects CuPy if it imports and a CUDA device answers, otherwise NumPy; `KECK_PRYSM_BACKEND` (`auto`, `cupy`, `numpy`), set before the import, overrides it, and `keck_prysm.BACKEND` records the choice. The import also sets float32 (1.3).
- Memory: an 8192² float32 screen is about 256 MB; a 5–9 layer profile fits comfortably in the RTX 5090's 32 GB.

### 4.7 Configuration and build (2026-12-01)

- **`[atmosphere]` / `AtmosphereConfig`:** provider (`"infinite"` or `"fft"`), r0 at r0_wvl (total, at zenith), L0, and per-layer heights (above the telescope at zenith), Cn² fractions, wind speeds and directions, a seed and the extrusion `block`. The pointing's zenith angle is the top-level `zenith`.
- **Default (confirmed by project owner 2026-12-01):** the Maunakea Ridge median from KAON 1303 (from KAON 503): r0 = 0.16 m at 0.5 µm, L0 = 50 m (Table 1); 7 layers at 0, 0.5, 1, 2, 4, 8 and 16 km with fractions 0.517, 0.119, 0.063, 0.061, 0.105, 0.081, 0.054 (Table 2). KAON 1303 gives only a turbulence-weighted wind speed (9.5 m/s, Table 3), so every layer moves at 9.5 m/s, with directions spread evenly (every 51.4°) to decorrelate the layers; **winds are provisional**. Infinite screens, block = 2 (block = 1 until 2026-12-03, 4.5).
- **`atmosphere.build_atmosphere`:** screens use the pupil-grid sampling. `screen_samples` sizes them to the footprint of every source's line of sight (cone effect and direction), plus the extrusion margin; periodic FFT screens are rounded up to an even fast FFT size. `check_coverage` confirms the fit. An LGS line of sight ends at its sodium centroid height. The extrusion window and the random generator used during the run belong to the state, not the `Atmosphere` record.
- Screens are drawn with the backend generator (4.5), so CPU and GPU runs see different turbulence for the same seed (1.4). Even with identical draws they would diverge during extrusion: `assemat_operators` takes B from `eigh` on the backend, which returns a different but equally valid basis (B Bᵀ agrees to 1e-8) on CuPy and NumPy.
- *Checked (2026-12-01, RTX 5090):* 7 screens of 1282² for the 1280² grid; LGS scale 0.812 at 16 km (= 1 − 16/85.2); the ground layer moved 217 samples in 0.2 s at 9.5 m/s (expected 216). Extrusion plus sampling took 7.1 ms per step on the GPU (block = 1) and 264 ms on the CPU, a large share of the 60 ms budget of the time (10 ms since 2026-12-04, 1.1), so tune `block` (open item 7).

## 5. Open items

1. ~~Verify `synthesize_surface_from_psd` normalization and units.~~ Resolved 2026-11-24: the scaling is correct but the statistics are wrong (fixed amplitudes); replaced by the project's own generator (4.5).
2. *Default set (2026-12-01): KAON 1303 median, provisional winds (4.7).* Choose Mauna Kea Cn² profiles (e.g. those used in the KOLA MAOS study, which was validated against Keck I on-sky data). Project owner will provide KAON data (noted 2026-11-24). r0, L0 and the uplink spot FWHM come from config files; the code sets no defaults for them.
3. Confirm HAKA WFS order and re-check the Fresnel-scale validity.
4. ~~Decide the interpolation primitive.~~ Resolved 2026-11-24: separable bilinear gather (4.2, 4.6). Still to do: an RTX 5090 benchmark, and whether a fused kernel is needed.
5. ~~Set a wall-clock budget per step.~~ Resolved 2026-12-01: 60,000 steps in at most 1 hour, i.e. 60 ms per step on average. *Tightened 2026-12-04 (project owner): 10 ms per step on the RTX 5090, reach target 5 ms (1.1).*
6. Check whether prysm's propagation functions allocate new arrays internally (blocks in-place/graph capture); wrap or translate the hot-path ones if so. Confirmed for `MDFT.__call__` and `angular_spectrum` (3.5). *Tracker translated to in-place buffers 2026-12-01 (1.4); Shack-Hartmann MDFT 2026-12-02 (shared `PropMDFT`, 1.4). Closed 2026-12-02: graph capture is set aside (1.5) and the sensors call prysm directly again, so allocation inside prysm functions is accepted.*
7. ~~Benchmark CUDA-graph replay vs. eager execution of `step` on the RTX 5090.~~ Resolved 2026-12-02: at most 1.02–1.03× for the whole step, because the step is GPU-bound (1.5). Graph capture set aside (project owner, 2026-12-02); recheck on an idle GPU if it is revisited.
8. *Deferred with the LBWFS (1.1):* define the LBWFS lenslet sampling and readout rate, and the focus-stage law (gain, delay, stage units and range).
9. Decide how pupil sampling is shared when instruments need different grids (one finest grid vs. per-group atmosphere sampling), mainly driven by the Fresnel SH method (3.5).
10. **Finish the Keck I wavefront sensor config.** Optical design from KAON 1304; OCAM2K read noise (0.36 e⁻) and dark current (1.579 e⁻/pixel/s) from KAON 1337; LGS flux and uplink spot from KAON 1303 (all 2026-12-01). Still needed:
    - The real Keck I `min_illumination` (or its active-subaperture list). 0.5 is used for now (project owner, 2026-12-01), keeping 236 subapertures; 272 of the 400 receive light, and 0.25 or 0.75 would keep 252 or 205. The wavefront sensor's NCPA uses the same settings as the tracker (project owner, 2026-12-01). KAON 1316 (section 3.1) instead uses 85 nm RMS drawn from 100 Zernike modes with a (n+1)⁻² spectrum, which the current NCPA config cannot express.
    - A measured OCAM2K QE curve. The current file is read from the OCAM2 spec sheet plot (about 89% at 589 nm, ±3%).
    - Clock-induced charge (about 0.005 e⁻/pixel/frame, KAON 1337) is not modeled. EMCCD excess noise is (1.4).
    - Throughput (ignored for now), and the uplink spot FWHM (provisional, 2.1). LBWFS and HAKA later.
11. *Deferred with the Fresnel method (3.1):* choose the crosstalk metric and tolerance for `"auto"` (energy fraction outside the window vs. centroid bias) and the number of sodium sub-layers for the Fresnel method; validate both methods against each other where crosstalk is negligible.
12. Find the fewest wavelengths each broadband instrument needs, using PSF and centroid errors against a finely sampled reference (1.4). *Tracker resolved 2026-12-01: 7 wavelengths with oversample 17, worst centroid change 0.13 mas (1.4).* *Reopened 2026-12-04 for the notched 0.400–0.565 + 0.615–1.0965 µm tracker band: resolved the same day with 4 + 9 wavelengths and oversample 25, worst centroid change 0.11 mas (1.4).* Still open for broadband imagers.
13. Replace the simplified NGS photometry (1.4):
    - Use a wavelength-dependent stellar spectrum (or at least a color term) in place of the constant Vega I-band flux density.
    - Add atmospheric transmission (e.g. `transmittance_vis_nir.csv`) and the tracker's optics throughput when throughput is no longer ignored.
    - Add sky background. KAON 764 gives I and Z sky brightness (19.33 and 18.45 mag/arcsec², using its zero points), but nothing for 0.59–0.70 µm. Each pixel's share must be weighted by the fraction of the pupil feeding it (for a Shack-Hartmann, its own subaperture), or Shack-Hartmann sky is overestimated by more than 200× for a 20×20.
    - The constant flux matters more since the tracker band became 0.4–1.1 µm (2026-12-04, 1.4).
14. **Atmospheric dispersion** (added 2026-12-04, project owner). Not modeled: every wavelength sees the same pointing. Across the tracker band, differential refraction smears the NGS image along the elevation direction and shifts its centroid by an amount that depends on the star's color. At Maunakea pressure it is about 1.2″ × tan z between 0.4 and 1.0 µm (from the refractivity formula in Filippenko 1982), against 0.169″ tracker pixels. It does not matter at `zenith = 0`. To add it: a per-wavelength tilt in each sensor's band, from `cfg.zenith`, site pressure, temperature and humidity, applied in `expose` (or folded into the MDFT focal shift). First find out whether the tracker path has an ADC. The LGS (589 nm only) is affected only through its offset from the NGS.
15. **Possible future optimization: a fused GPU kernel for line-of-sight sampling** (noted 2026-12-04, project owner: not now). In the two-pass sampler (4.6), the y blend (0.48 ms) runs as three elementwise passes over 92 MB, and the x blend plus layer sum (0.36 ms) as an `einsum`. One kernel per pass that gathers, blends and (in pass 2) sums over layers would read only the screen rows it needs and write only its output. That would cut most of the remaining memory traffic, probably bringing sampling from 1.76 ms to well under 1 ms and the step under the 5 ms reach target (1.1, 1.2). It would be the first CuPy-specific code (a `cupy.ElementwiseKernel` or `RawKernel`), so it needs a NumPy fallback with the same results, which breaks the rule that all model math goes through `prysm.mathops`; decide that first. Recheck the gain on KAPA (5 sources), where sampling grows with the number of sources.

## 6. References

- Filippenko 1982, *The importance of atmospheric differential refraction in spectrophotometry*, PASP 94, 715. https://doi.org/10.1086/131052
- Bessell, Castelli & Plez 1998, *Model atmospheres broad-band colors, bolometric corrections and temperature calibrations for O–M stars*, A&A 333, 231 (Vega zero points).
- Robbins & Hadwen 2003, *The noise performance of electron multiplying charge-coupled devices*, IEEE Trans. Electron Devices 50, 1227. https://doi.org/10.1109/TED.2003.813462
- Basden, Haniff & Mackay 2003, *Photon counting strategies with low-light-level CCDs*, MNRAS 345, 985. https://doi.org/10.1046/j.1365-8711.2003.07020.x
- Correia & Wizinowich 2020, *KAPA Performance Modeling* (KAON 1303), W. M. Keck Observatory (LGS return flux and spot size, telescope and sodium parameters; not peer-reviewed).
- Correia & Wizinowich 2020, *KAPA Wavefront Sensor Slope Error Budget* (KAON 1316), W. M. Keck Observatory (not peer-reviewed).
- Surendran, Ragland, Correia & Cetre, *OCAM2K Operating Instructions and Performance Results* (KAON 1337), W. M. Keck Observatory (OCAM2K read noise and dark current; not peer-reviewed).
- First Light Imaging / Oxford Instruments, *OCAM² High Speed, Low Light EMCCDs* specification sheet (QE curve). https://qd-europe.com/fileadmin/Mediapool/products/andor-cameras/specifications/OCAM2_S-K.pdf
- Wizinowich et al. 2020, *KAPA Design Overview* (KAON 1304), W. M. Keck Observatory, section 6 (Keck I high-order wavefront sensor: lenslet arrays, reducer optics, OCAM2K; not peer-reviewed).
- Brown, Fedrigo & van der Werf 2004, *Simulations of AO with an LGS for SINFONI*, Proc. SPIE. https://arxiv.org/abs/astro-ph/0407445
- Conan & Correia 2014, *Object-oriented Matlab adaptive optics toolbox*, Proc. SPIE 9148, 91486C. https://github.com/cmcorreia/oomao
- OOPAO (Python port of OOMAO). https://github.com/cheritier/OOPAO
- COMPASS (GPU AO simulation), LGS initialization. https://lesia.obspm.fr/compass/latest/namespaceshesha_1_1init_1_1lgs__init.html
- MAOS (Wang & Ellerbroek). https://github.com/lianqiw/maos
- KOLA performance simulations with MAOS, validated on Keck I. https://arxiv.org/abs/2511.17488
- Assémat, Wilson & Gendron 2006, *Method for simulating infinitely long and non stationary phase screens with optimized memory storage*, Opt. Express 14, 988. https://doi.org/10.1364/OE.14.000988 · Fried & Clark 2008, extruding Kolmogorov screens. Implementations: https://aotools.readthedocs.io/en/latest/turbulence.html
- Schmidt 2010, *Numerical Simulation of Optical Wave Propagation with Examples in MATLAB*, SPIE Press (FFT screens with subharmonics, listings 9.2–9.3).
- Sasiela 1994, *Electromagnetic Wave Propagation in Turbulence*, Springer (von Kármán PSD and phase covariance).
- Pfrommer & Hickson 2014, *High resolution mesospheric sodium properties for adaptive optics applications*, A&A 565, A102. https://doi.org/10.1051/0004-6361/201423460
- Lane, Glindemann & Dainty 1992; Johansson & Gavel 1994 (FFT screen subharmonics).
- Tyler 1994 (cone-effect variance); Tallon & Foy 1990 (multiple LGS / tomography).
- Ellerbroek 2002, efficient tomographic reconstruction (sparse Laplacian prior).
- Ellerbroek 2014, *Strategies to cope with sodium layer profile variations*, Proc. SPIE 9148. https://core.ac.uk/download/216288144.pdf
- Herriot et al. 2006, *Focus errors from tracking sodium layer altitude variations*, Proc. SPIE 6272. https://circle.ubc.ca/handle/2429/37479
- Pfrommer & Hickson 2008–2014, sodium lidar studies. https://www.astro.ubc.ca/LMT/lzt/lidar/papers/pfrommer2008.pdf
- Davis, Hickson & Herriot, *Temporal variability of the telluric sodium layer*. https://arxiv.org/abs/astro-ph/0609307
- Adkins & McGrath 2010, *DAVINCI Background and Zero Point Estimates* (KAON 764), W. M. Keck Observatory (Vega flux densities, Table 8; its zero points and sky brightness may be useful later; not peer-reviewed).
- Clare, van Dam & Bouchez 2007, *Modeling LGS aberrations* (KAON 477). https://www.oir.caltech.edu/twiki_oir/pub/Keck/NGAO/NewKAONs/KAON477_Clare07.pdf
- van Dam et al. 2006, *Keck LGS AO: performance characterization*, PASP 118, 310. https://www2.keck.hawaii.edu/inst/ao/aodocs/MvDetal2006PASP118_310.pdf
- Gilles & Ellerbroek 2008, *Split atmospheric tomography*, JOSA A 25, 2427.
- Wang & Ellerbroek, *Optimizing LGS WFS pixel processing with evolving turbulence and sodium profile*. https://escholarship.org/content/qt8ft440wn/qt8ft440wn.pdf
- KAPA: on-sky performance https://arxiv.org/abs/2608.07769 · asterism generator https://par.nsf.gov/servlets/purl/10357849 · daytime calibration https://par.nsf.gov/servlets/purl/10357047
- Soummer, Pueyo, Sivaramakrishnan & Vanderbei 2007, *Fast computation of Lyot-style coronagraph propagation*, Opt. Express 15, 15935 (matrix Fourier transform). https://doi.org/10.1364/OE.15.015935
- Voelz & Roggemann 2009, *Digital simulation of scalar optical diffraction: revisiting chirp function sampling criteria and consequences*, Appl. Opt. 48, 6132 (angular-spectrum sampling). https://doi.org/10.1364/AO.48.006132
- HCIPy (Por et al. 2018, Proc. SPIE 10703), Shack-Hartmann modeled as a micro-lens array followed by Fresnel propagation. https://github.com/ehpor/hcipy
- prysm source: `prysm/x/shack_hartmann.py`, `prysm/propagation/dft.py`, `prysm/propagation/angular_spectrum.py`, `prysm/fttools.py`. https://github.com/brandondube/prysm
- prysm API. https://prysm.readthedocs.io/en/latest/api/index.html
- CuPy CUDA-graph capture (`cupy.cuda.Stream.begin_capture`). https://docs.cupy.dev/en/latest/reference/generated/cupy.cuda.Stream.html
- NVIDIA CUDA Programming Guide, CUDA Graphs / stream capture. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html

## 7. CLAUDE.md checklist

The repo's CLAUDE.md should cover at least:

- [ ] Ask before implementing any change.
- [ ] Use prysm first; if a feature is missing, check other packages and translate to prysm-compatible functions.
- [ ] Cite the original source of any translated code (file header or docstring).
- [ ] AI-use disclaimer naming the Claude model, in every generated file or function.
- [ ] Functional style; classes only when useful, no inheritance.
- [ ] Data in frozen, slotted dataclasses split into `config` / `system` / `state`; logic in pure functions.
- [ ] Propagation written as a readable sequence of wavefront transformations.
- [ ] Hot loop: no host↔device sync. (Allocation-free and graph-capturable is no longer required: graph capture set aside 2026-12-02, 1.5.)
- [ ] All array math through `prysm.mathops` so CPU/GPU backends swap; float32 default.
- [ ] Speed is a primary requirement; target 1 kHz × 60 s closed loop (60,000 steps) at 10 ms per step on the RTX 5090 (reach target 5 ms), i.e. 10 minutes (5 minutes); CPU: Ryzen 9 9950X3D / 32 GB RAM.
- [ ] Prefer peer-reviewed references for nontrivial methods.
- [ ] Code must support Keck I single LGS, KAPA four LGS and Keck II HAKA via configuration.
- [ ] Pointer to this design-notes document.
