# xela_umi_sim

Newton simulation of the lab's Trossen WidowX AI (WXAI) arm on a table, with a UMI-style fin-ray gripper that
carries one XELA uSPa44 tactile pad. The arm picks up a 300 g square peg and inserts it into a fixture until
the pad feels the peg land on the bottom. The tactile output has the real sensor's shape:
`(n_sensors, 16, 3)`, `float32`, newtons, sensor frame.

## Status

- **Phases 0-6 are implemented and pass on the CPU.** `python xela_umi_sim/run_demo.py` writes the video and the
  logs, and `pytest xela_umi_sim/tests` passes: 18 tests, covering T1-T10 plus seven extra checks.
- **Nothing has been run on a GPU.** The machine this was built on has no NVIDIA GPU, so everything ran on Warp's
  `cpu` device. The code picks CUDA automatically when it is available, but that path is unverified, including
  T9 (repeatability), which the Newton docs do not promise bit-for-bit on CUDA.
- **The video was rendered with Newton's ray-traced `SensorCamera`,** not `ViewerGL(headless=True)`. The node has
  no EGL. The `ViewerGL` route is implemented and tried first, but it has never produced a frame here. The
  camera sensor's shading is basic, so the picture is plain; see [Rendering route](#rendering-route).
- **Phase 7:** the sensor realism layer and `n_sensors = 2` are in. The two-sensor demo runs and inserts the
  peg, but no two-sensor video has been encoded. Hydroelastic contact and fin-ray compliance are not done.
- **One expected signal is missing:** at edge contact z does not become uneven across rows. The handover says to
  treat that as a bug; it is open. See the phase table.
- **One contact target is missed by a wide margin:** the pad indents 0.028 mm under the 5 N test box, against a
  target of about 0.5 mm. The reason is structural; see [Known limitations](#known-limitations).

## Run it

From the Newton repository root:

```bash
uv sync --extra examples                          # this work also had --extra dev installed; nothing here imports from it
uv pip install -r xela_umi_sim/requirements.txt   # adds pytest and a bundled ffmpeg
source .venv/bin/activate

python xela_umi_sim/run_demo.py       # outputs/demo.mp4, outputs/demo_log.npz, outputs/demo_meta.json
pytest xela_umi_sim/tests             # T1-T10
python xela_umi_sim/phase_checks.py   # checkpoints of phases 0-3, outputs/phase<N>.png
```

`uv sync` removes packages that are not in `uv.lock`, so repeat the `uv pip install` line after any later sync.

Useful options of `run_demo.py`:

| Option | Effect |
|---|---|
| `--device cpu` / `--device cuda:0` | Warp device (default: CUDA if available, else CPU) |
| `--n-sensors 2` | second pad on the other finger becomes sensor 1 |
| `--renderer gl` / `camera` | force one render route (default `auto`: GL, then camera) |
| `--no-video`, `--video-scale 0.5` | skip or shrink the video |
| `--part hex --hex-yaw-deg 30` | optional clip: grasp the hex prism across two corners (0 = two flats), lift and hold. Run with `--no-video` only so far |
| `--raw`, `--realism` | also log placeholder raw counts; enable the realism layer |

Test settings (environment variables): `XELA_SIM_DEVICE`, `XELA_SIM_RUNS` (demo runs for T10, default 5),
`XELA_SIM_VIDEO_SCALE` (default 1.0).

On the 2-core CPU node used here `run_demo.py` takes about 9 min: 1.7 min to simulate (13,590 steps at about
7.6 ms each) and the rest to render at 4 rays per pixel and encode. The full test suite took 18 min, measured
with a second job on the same two cores for half of that time.

## Versions

| | |
|---|---|
| Newton repo commit (`git rev-parse HEAD` before this work) | `f8419b295f128d2835a5d9e7bafb9f181ae74924` |
| newton | 1.9.0.dev0 (this checkout) |
| warp-lang | 1.20.0.dev20261117 |
| mujoco (`mujoco-core`) | 4.0.1 |
| mujoco_warp | 4.0.1 |
| Python | 3.12.15 |
| WXAI model | `TrossenRobotics/trossen_arm_mujoco` @ `77aba5d3`, BSD-3 (see `assets/trossen_wxai/SOURCE.md`) |

The pins are in `requirements.txt`; `outputs/demo_meta.json` records the versions of every run.

## Sensor output contract

Every tactile sample is `tactile_forces` with shape `(n_sensors, 16, 3)`, `float32`, newtons, in the sensor frame.
The shape and dtype are asserted in the readout (`XelaReadout.read`).

- `[..., 0]` is x shear, `[..., 1]` y shear, `[..., 2]` the normal force, positive when the skin is pressed.
- Sensor frame: origin at the centre of the skin surface, +z out of the skin toward the other finger, +y toward
  the cable (wrist), +x along a taxel row.
- Taxel order is `TAXEL_ORDER` in `config.py` (16 entries, sim cell `row * 4 + col` to driver index). The default
  is row-major from the cable-side-left corner as seen from the object side.
- `tactile_forces.reshape(n_sensors, 48)` is the policy view and equals walking the driver's `forces` list.
- Samples are taken every `1 / tactile_hz` of sim time (100 Hz default, 500 Hz maximum), never per render frame.
- z is clipped to `[0, 14.7]` N; clipped readings are counted, and any z below -1e-3 N before clipping is
  logged as a bug and counted.
- Optional, off by default: quantisation to 0.1 gf, and `tactile_raw` integer counts from
  `calib/xela_raw_calib.json` (placeholder baseline and gain, marked as such).

How it is computed: each taxel is its own 4.5 x 4.5 x 1 mm box on the fingertip body. `SensorContact` sums the
solver's contact force on each box (normal plus friction), and the readout rotates it into the sensor frame.

## What the tactile signal looked like in each phase

Sensor 0, default run on the CPU. Sums are over the 16 taxels, averaged over the last 30 % of the phase.
In the gripper-down pose sensor +y points up, so the peg's weight shows up as negative y shear.

| # | Phase | t [s] | sum z [N] | sum x [N] | sum y [N] | What it shows |
|---|---|---|---|---|---|---|
| 1 | home | 0-1 | 0 | 0 | 0 | exactly zero |
| 2 | pre-grasp | 1-2.5 | 0 | 0 | 0 | exactly zero |
| 3 | descend | 2.5-3.5 | 0 | 0 | 0 | exactly zero |
| 4 | close | 3.5-4 | 9.93 | 0.01 | 0.07 | z rises on the three rows on the peg (3.31 N each); the cable-side row stays at zero, a sharp edge at the peg's top. Peak 11.0 N when the ramp stops |
| 5 | settle | 4-4.5 | 10.12 | -0.03 | -0.11 | z steady, shear near zero |
| 6 | lift | 4.5-5.5 | 10.05 | -0.03 | -1.41 | y shear grows along gravity as the table lets go |
| 7 | static hold | 5.5-7 | 10.05 | -0.02 | -1.47 | shear constant at half the peg's weight (1.47 N) |
| 8 | transport | 7-9 | 10.07 | 0.05 | -1.41 | x shear wobbles by up to 0.7 N while the move speeds up and slows down |
| 9 | edge contact | 9-10 | 9.83 | -0.63 | +0.48 | y shear drops and reverses when the peg lands on the rim; a short spike in total shear at touch-down |
| 10 | insert | 10-12.09 | 10.02 | -0.02 | -1.23 | y shear stays at the hanging value (-1.52 N) all the way down; at touch-down (t = 11.78 s) it jumps to +2.18 N, is still at +0.28 N one sample later and the tactile stop fires (t = 11.79 s); held there it settles at -1.11 N |
| 11 | release | 12.09-12.59 | 0 | 0 | 0 | back to zero |
| 12 | retreat | 12.59-13.59 | 0 | 0 | 0 | zero |

The insert phase is a guarded move with no target depth (added after the handover, on request). The peg goes
down at 25 mm/s until the sensing pad's shear has swung upward by at least 1 N from its free-hanging value,
which is the peg's weight coming off the fingers as it lands on the bottom of the hole. Two consecutive samples
must exceed the threshold. In the default run the swing is 3.70 N on the touch-down sample and 1.81 N on the
next, so the stop fires 10 ms after touch-down, with the commanded position 0.25 mm past the bottom (31.25 mm
for a 31 mm hole). After the stop the tool holds its commanded position: the bottom then carries about a
quarter of the peg's weight and the fingers the rest. The panel's time series marks the stop; its shear trace is a magnitude, so the
change of direction shows in the taxel arrows, not in the trace.

Two things differ from the expected table in the handover:

- **Edge contact barely changes z across rows** (3.27, 3.25, 3.24 N on sensor 0), so this expected signal is
  missing. A two-sensor run shows where the rim's moment goes instead: the two pads carry different total normal
  force (9.76 N and 10.33 N), paired with the rim's sideways friction, and different upward shear (0.81 N and
  0.18 N). With an earlier, stiffer skin setting the rows did split (3.0, 3.3, 3.8 N).
- **Edge contact shows a swirl of large per-taxel shears** (up to 0.57 N) that mostly cancel in the sum. The
  panel clips arrows at one cell (0.2 N) and draws them darker.

Other runs, logs only:

- **Two sensors** (`--n-sensors 2`): in the static hold both pads read 10.05 N normal, and their y shears
  (-1.467 N and -1.476 N) add up to the peg's weight (2.943 N). Sensor 0 is identical to the one-sensor run.
- **Hex prism on two flats** (`--part hex`): all four columns of the three covered rows load (0.69-1.04 N per
  taxel). **Across two corners** (`--hex-yaw-deg 30`): only the two centre columns load (1.5-1.8 N per taxel).
  Shear is half the prism's weight in both (0.58-0.59 N of 0.589 N).

## Validation results

All on the CPU device. "Extra" rows are checks beyond the ten in the handover.

| Test | Result | Measured |
|---|---|---|
| T1 Shape | pass | `(1, 16, 3)` and `(2, 16, 3)`, `float32`; flat view `(n, 48)` |
| T2 Zero | pass | max 0 N over 3.5 s of arm motion with the gripper open |
| T3 Press | pass | sum z 5.0000 N; sum x, y below 1e-7 N; every taxel 0.3125 N |
| T4 Locate | pass | pressed taxel carries 100 % at the predicted index, all 16 |
| T5 Shear | pass | 2.000 N on the pushed axis, below 1e-6 N on the other |
| T6 Hold | pass | slide 0.097 mm in 3 s; shear along gravity 1.467 N (half weight 1.4715 N, -0.3 %); std over the last 2 s 0.008 % |
| T7 Edge | pass | cable-side row reads exactly 0; the three rows on the peg read 3.36 N each |
| T8 No pull | pass | minimum normal reading 0 N over the whole demo |
| T9 Repeat | pass | runs are bit-for-bit identical on the CPU (maximum difference 0 N) |
| T10 End to end | pass | MP4 (H.264, yuv420p, 1600 x 720, 30 fps) and NPZ written; peg inserted in 5 of 5 runs |
| Extra: static press chatter | pass | sum z std 2.5e-6 N |
| Extra: friction pair | pass | skin 1.0 on part 0.8 behaves as 1.0: holds 4.74 N on the 5 N box, slides at 5.5 N |
| Extra: only taxels touch | pass | 0 N on finger boxes and pad plates; skin indentation 0.19 mm per pad in the grasp |
| Extra: tactile stop | pass | insertion stops 10 ms after touch-down on an upward shear swing (3.70 N, then 1.81 N); no trigger on the way down; peg left standing on the bottom |
| Extra: optional outputs | pass | raw counts, 0.1 gf quantisation and the realism layer keep shape and dtype |
| Extra: default taxel order | pass | driver index 0 at the cable-side-left corner, row-major |
| Extra: no pulling force on the bench | pass | minimum normal reading 0 N over all bench presses and pushes |

Read T10 and T9 together: on the CPU the five runs are identical, so "5 of 5" is one result five times. It
becomes a real repeatability test only on a device that is not bit-for-bit deterministic.

## Config knobs

Every number lives in `config.py`; pass a modified `Config` or edit the defaults.

| Where | Field | Default | Meaning |
|---|---|---|---|
| top level | `TAXEL_ORDER` | row-major from cable-side-left | sim cell to driver index (Q2) |
| `sensor` | `n_sensors`, `sensing_finger` | 1, `"left"` | number of sensors and which finger carries sensor 0 |
| `sensor` | `tactile_hz` | 100 | sample rate, at most 500 |
| `sensor` | `sign_x`, `sign_y` | +1, +1 | shear sign flags (Q2) |
| `sensor` | `fz_max`, `quantise`, `emit_raw`, `realism` | 14.7 N, off, off, off | saturation and the optional outputs |
| `contact` | `dt`, `cone`, `impratio` | 1 ms, elliptic, 10 | solver settings |
| `contact` | `skin_solref`, `skin_solimp` | `(0.01, 2.6)`, `(0.5, 0.95, 0.001, 0.5, 2)` | skin softness (raw MuJoCo values) |
| `contact` | `mu_skin`, `mu_part` | 1.0, 0.8 | friction |
| `gripper` | `open_width`, `grip_force` | 50 mm, 10 N | approach opening and target pad force |
| `arm` | `gripper_kp`, `carriage_coupling_solref` | 4000 N/m, `(0.004, 1)` | gripper drive (see deviations) |
| `arm` | `velocity_feedforward`, `integral_gain` | on, 4 /s | tracking aids for the stock joint gains |
| `parts` | `peg_size`, `peg_mass`, `hole_size` | 20 x 20 x 60 mm, 300 g, 21 mm | parts (A6) |
| `parts` | `peg_xy`, `fixture_xy` | (0.26, -0.07), (0.26, 0.07) m | positions relative to the arm base |
| `demo` | `phase_durations` and the distances below it | 13.6 s in the default run | the script; the insert entry is a search limit |
| `demo` | `grasp_top_overlap` | 3 mm | where the peg's top edge crosses the pad |
| `demo` | `insert_speed`, `bottom_shear_rise` | 25 mm/s, 1.0 N | guarded insertion: descent speed and the upward shear swing that stops it |
| `demo` | `insert_max_depth` | 40 mm | depth at which the descent gives up if nothing is felt |
| `demo` | `part_pose_feedback` | on | alignment correction before insertion (see deviations) |
| `video` | sizes, camera, `normal_scale`, `shear_scale`, `renderer` | 1600 x 720, 3 N, 0.2 N, `auto` | video layout and fixed scales |

## Assumptions relied on

All defaults from the handover were used; none was confirmed.

| | Default used |
|---|---|
| A1, Q5 | one sensor, on the left finger; the right finger has a passive pad with identical geometry and friction |
| A2 | WXAI carriages, joints, actuator and coupling kept; only the stock fingers are replaced. Fingers are rigid boxes |
| A3 | pad on the inner face of the tip, normal toward the other finger, cable side toward the wrist |
| A4, Q1 | output in newtons; raw counts optional with placeholder calibration |
| A5 | table top 1.2 x 0.8 m at 0.75 m; base 0.15 m in from the long edge, centred |
| A6 | square peg 20 x 20 x 60 mm, 300 g; fixture with a 21 mm square hole from four boxes; optional hex prism from three boxes |
| A7 | MuJoCo Warp solver with MuJoCo's own contacts |
| Q2 | row-major from the cable-side-left corner, +x along rows, +y toward the cable, +z out of the skin; signs +1. **Needs the poke test on the real sensor**; then set `TAXEL_ORDER`, `sign_x`, `sign_y` and rerun T4 and T5 |
| Q3 | procedural finger (75 x 24 mm), pad centred 12 mm from the tip |
| Q4 | opening 0-80 mm commanded (the carriages allow 88 mm); 10 N pad force |

## Where this differs from the handover

The handover asked that nothing else change silently, so here is everything that did.

**Newton API (the plan's names are from an older release):**

- Contact forces come from solver observables: `solver.observables(kinds=sensor.solver_observable_kinds,
  contacts=contacts)`, passed to `solver.step(..., observables=...)` and `sensor.update(...)`.
  `solver.update_contacts()` force export is deprecated in this Newton.
- `update_data_interval` is deprecated; the solver pushes state every step.
- Joint targets are `control.joint_target_q`. The camera sensor is `SensorCamera` (`SensorTiledCamera` is gone).
  Custom attributes use the `mujoco:` prefix.

**Robot and task:**

- **Parts sit 0.26 m in front of the base, and no waypoint is higher than 0.16 m above it.** With the gripper
  pointing straight down the WXAI's wrist pitch joint reaches its -90 deg limit at about 0.17 m. The 100 mm lift
  fits with 4.5 deg to spare.
- **Gripper gain raised from 1000 to 4000 N/m.** The stock gain cannot reach a 10 N pad force on a 20 mm part
  inside the actuator's 0-44 mm control range: by calculation it tops out near 4.9 N per pad (not simulated).
- **Carriage coupling stiffened** (equality `solref` 0.02 to 0.004 s). With the default the following finger
  lagged the driven one by 2.0 mm under the 10 N grip; it is 0.18 mm now.
- **Arm gains are the MJCF's.** Two things are added on top of the position targets: a velocity feedforward
  shift, because the stock actuators damp absolute velocity and lag a moving target by 50-100 ms, and a slow
  integral term for the sag under the peg's weight. Phase 1 numbers: hold drift 0.000 mm over 5 s, overshoot
  0.82 mm on 1 s moves.
- **Alignment before insertion uses the simulator's true peg pose** (`demo.part_pose_feedback`). Joint friction
  (0.1 N m) leaves the stock-gain arm a few tenths of a millimetre off target, and the peg ends up about 0.5 mm
  off-centre in the hand by the end of the transport, against a 0.5 mm clearance. The one full run made without
  the correction jammed on the rim, but that was before the tracking fixes; the final configuration has not
  been tried without it. On the real robot this needs perception or a compliant search.
- **The insertion stops on the tactile signal, not at 30 mm.** See the phase table. The peg ends on the bottom
  of the 31 mm hole, and the demo is 13.6 s long instead of 13 s. The stop fires on the short transient at
  touch-down; only the default 25 mm/s was run, so slower or faster descents are untested.
- **The peg's top edge sits inside the third taxel row, not in the gap between rows.** MuJoCo box contacts are
  points, so a taxel that overlaps the peg by a sliver carries a full share; aiming for the 0.2 mm gap would need
  0.1 mm positioning. Three rows still load and the fourth stays at zero.

**Tests and video:**

- T3 and T5 place the box with a 0.05 rad yaw, to avoid a contact-generation tie
  (`notes/boxbox_symmetric_tie.md`).
- T4 uses sixteen 1 kg probes on vertical slides, pressed with 1 N one at a time.
- Shear arrows are clipped at one cell (0.2 N) and drawn darker beyond that.
- The time series is two stacked plots, not one plot with two y scales.

**Files added to the planned layout:** `sim.py` (solver, contacts, tactile sampling), `render.py` (GL and camera
routes), `video.py` (frame assembly and encoding), `phase_checks.py`.

**Commits:** not strictly one per phase. Phases 1 and 2 share a commit (`scene.py` builds the arm and the
fingers), the arm tests of phase 4 landed with phase 6 because they need the demo loop, and the documentation
and later fixes are separate commits.

## Known limitations

- **CPU only so far.** See Status. Run the tests on the lab's GPU machine before relying on any number here.
- **Skin softness is 18 times stiffer than the target** (0.028 mm vs about 0.5 mm at 5 N). MuJoCo's contact
  softness scales with the masses behind the contact and with the load per contact point, and shares its
  regulariser with friction creep. Tuning T3 to 0.5 mm would sink the peg several millimetres into the pads in
  the grasp and fail the hold test. Details and the trade-off chosen are in `notes/contact_params.md`.
- **Forces are "sim newtons".** Totals are exact (weight, grip force), but the per-taxel split and anything that
  depends on skin stiffness are not calibrated against the real sensor.
- **No elastic shear and no crosstalk.** Shear is the solver's friction force, so it is present in a static
  hold, but there is no shear deflection before slip. Taxels are independent unless the realism layer is on,
  and that layer's magnitudes are placeholders.
- **The peg moves about 0.2 mm in the hand at lift-off and again during transport** (along sensor x, with
  almost no x shear). The lift-off part matches the arm sagging sideways while the peg still touches the table.
  The transport part is unexplained. The alignment correction hides it.
- **Rigid fingers, placeholder geometry** (Q3). No fin-ray compliance.
- **Taxel order and shear signs are unconfirmed** (Q2).
- **Edge contact does not show uneven z across rows** (open bug, see the phase table).
- **Hydroelastic contact (Phase 7) was not attempted.** Newton's primitive SDFs need CUDA.

## Rendering route

`render.py` tries `ViewerGL(headless=True)` + `get_frame()` first (it sets `pyglet.options["headless"] = True`,
which that viewer needs on a machine without a display) and falls back to `newton.sensors.SensorCamera`.
**This work used the camera route for every image**, because the node has no EGL library. The close-up inset and
the sensor-axis overlay are drawn the same way on both routes.

`SensorCamera` is Newton's camera *sensor*: a Warp ray tracer built to produce observations for policies, not
presentation renders. It has diffuse shading, one directional light with hard-edged shadows and a two-colour
ambient term. It has no specular highlights, soft shadows or ambient occlusion, so the picture stays flat
compared with the GL viewer whatever the settings.

Within that, `config.py` (`video.*`, `arm.color`, `arm.smooth_shading_angle_deg`) sets what can be set:

| Setting | Value | Why |
|---|---|---|
| `anti_aliasing`, `samples` | `"msaa"`, 4 rays per pixel | one ray per pixel gives jagged edges; `"ssaa"` is cleaner still and about 1.6 times slower |
| `light_direction` | from in front of the arm | keeps the arm's shadow off the peg and fixture |
| `ambient_sky`, `ambient_ground` | 0.5, 0.2 | the renderer's default (0.2, 0.05) leaves unlit sides nearly black |
| arm colour | light grey, not the MJCF's near-black | a black arm renders as a silhouette with no visible form; light grey shows the links' shape |
| camera | front quarter view, pulled back | the whole arm stays in frame in every phase; the close-up inset shows the fingertips |
| table, floor, background | light, low-contrast | the red peg, blue fixture and orange fingers stand out |
| arm mesh normals | smoothed below 35 deg | the STL meshes have no normals, so every triangle was shaded flat |
| `checker_floor` | off | a plain light floor reads cleaner; the checkerboard added clutter behind the arm |

These are display-only: the physics log is byte-for-byte the same with and without them. The first version of
the video had none of them (one ray per pixel, default lighting, flat-shaded dark arm).

**RTX route (unverified).** `--renderer rtx` (`video.renderer = "rtx"`) renders with `newton.viewer.ViewerRTX`,
NVIDIA's OVRTX path tracer, which is the same renderer family Isaac Sim uses. It needs an RTX-capable GPU
and `uv sync --extra rtx` (NVIDIA's proprietary `ovrtx` package); headless, it opens no window and needs no OpenGL. `"auto"` never picks it. The code path is written against the
viewer's API but **has not produced a frame yet**; it could not run on the CPU node this was built on. Two
things differ from the other routes: the viewer's field of view is fixed when it starts, so the close-up is
cropped out of a full frame, and the path tracer accumulates over time, so the video renders all close-ups
first and then the main view (`video.rtx_*` settings).

## Progress log

| Phase | What works | What doesn't | Screenshot |
|---|---|---|---|
| 0 Setup | install from `uv.lock`; Newton's `ik_cube_stacking` example runs headless on the CPU | `ViewerGL` (no EGL); frame taken with `SensorCamera` | `outputs/phase0.png` |
| 1 Table and arm | MJCF import keeps gains, force ranges, gravity compensation, armature, friction loss and the carriage equality; hold drift 0.000 mm; overshoot 0.82 mm; model dump `outputs/phase1_model.xml` | dump not inspected in the MuJoCo viewer (no display) | `outputs/phase1.png` |
| 2 Fingers and pad | stock finger shapes off; rigid fin-ray fingers and 16-taxel pads on both carriages; opens to 80 mm and closes to 0.5 mm without contact, jitter 3 um | fingers are placeholders (Q3) | `outputs/phase2.png` |
| 3 Readout | `(n, 16, 3)` float32 at 100 Hz; exactly 0 N for 2 s without contact | - | `outputs/phase3.png` |
| 4 Validation | T1-T7 and the bench extras pass | softness target missed | - |
| 5 Demo task | all 12 phases pass their checks; insertion runs to the bottom of the hole (31.0 mm) and stops on the tactile signal | needs true peg pose for alignment | - |
| 6 Video and logs | `demo.mp4` 1600 x 720 at 30 fps, synced panel; `demo_log.npz`, `demo_meta.json`; T8-T10 pass | GL route unverified | `outputs/demo.mp4` |
| 7 Stretch | realism layer; `n_sensors = 2` demo run inserts the peg; hex prism clips (logs only) | hydroelastic, fin-ray compliance not done | - |

`outputs/` is git-ignored; `phase_checks.py` and `run_demo.py` regenerate everything in it.

## Files

| File | Role |
|---|---|
| `config.py` | every number |
| `scene.py` | table, arm, fingers, parts, fixture; the bare-fingertip bench |
| `xela_pad.py` | taxel shapes and the `(n_sensors, 16, 3)` readout |
| `sensor_model.py` | optional realism layer (crosstalk, gain, offset, noise) |
| `sim.py` | solver, contact buffer, tactile sampling on a fixed time grid |
| `controller.py` | IK waypoints and the gripper state machine |
| `run_demo.py` | demo loop, logging, entry point |
| `tactile_viz.py`, `video.py`, `render.py` | tactile panel, video assembly, scene rendering |
| `phase_checks.py` | phase 0-3 checkpoints |
| `tests/` | T1-T10 |
| `notes/` | contact-parameter findings; a MuJoCo Warp contact tie with a repro script |
| `calib/xela_raw_calib.json` | placeholder raw-count calibration |
| `assets/trossen_wxai/` | unmodified WXAI MJCF and meshes, licence, source commit |
