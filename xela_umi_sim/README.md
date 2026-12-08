# xela_umi_sim

Newton simulation of the lab's Trossen WidowX AI (WXAI) arm on a table, with a UMI-style fin-ray gripper that
carries one XELA uSPa44 tactile pad. The arm picks up a 300 g square peg and inserts it into a fixture until
the pad feels the peg land on the bottom. The tactile output has the real sensor's shape:
`(n_sensors, 16, 3)`, `float32`, newtons, sensor frame.

## Status

- **Phases 0-6 are implemented and pass on the CPU and on CUDA.** `python xela_umi_sim/run_demo.py` writes the
  video and the logs, and `pytest xela_umi_sim/tests` passes on both devices: 18 tests for the peg demo and the
  pad (T1-T10 plus seven extra checks), and 6 for the nut task below, of which 4 need CUDA and are skipped
  without it.
- **A second task threads an M16 nut onto a bolt with real thread geometry** and stops by touch; see
  [Nut-threading task](#nut-threading-task). It needs CUDA and a contact model other than the validated default.
- **A third task closes a cap whose fastening is hidden** (a thread either way, a twist-lock either way, or a
  snap; all look alike) by deciding each move from touch. It runs on the CPU. The strategy that reads the touch
  reports closes all five classes; no fixed script closes more than three. See [Cap task](#cap-task). Its 17
  tests pass on the CPU (21 min).
- **CUDA was run on one machine** (NVIDIA L40S, driver 610.43.02). On 2026-12-05 the 6 nut-task tests passed there
  with the final code, and the 18 peg and pad tests with the commit before the last nut-controller change (which
  they do not use). On the CPU: 20 pass and the 4 that need CUDA are skipped. The demo inserts
  the peg and the tactile stop fires at 11.79 s, as on the CPU. CUDA runs are not bit-for-bit repeatable, so
  T9 uses a statistical check there; see [Validation results](#validation-results).
- **Three render routes work.** The CPU node this was built on has no GPU and no EGL, so `outputs/demo.mp4` there
  comes from Newton's ray-traced `SensorCamera`, which is plain. On the GPU node both `ViewerGL(headless=True)`
  and the path-traced `ViewerRTX` rendered the full video; `--renderer rtx` gives by far the best picture. See
  [Rendering route](#rendering-route).
- **Phase 7:** the sensor realism layer and `n_sensors = 2` are in, and the two-sensor demo has a video (RTX
  route). Hydroelastic contact was tried on a bench and not adopted (`notes/contact_models.md`); fin-ray
  compliance is not done.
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

For the path-traced video, on a machine with an RTX-capable NVIDIA GPU:

```bash
uv sync --extra examples --extra rtx              # adds NVIDIA's ovrtx and ovstage
uv pip install -r xela_umi_sim/requirements.txt
python xela_umi_sim/run_demo.py --renderer rtx
```

`ovrtx` is proprietary (NVIDIA Software License Agreement; using it means accepting it) and sends NVIDIA one
start-up report with its name and version unless `NVIDIA_OMNIVERSE_PRODUCT_TELEMETRY_DISABLED=1` is set.

Useful options of `run_demo.py`:

| Option | Effect |
|---|---|
| `--device cpu` / `--device cuda:0` | Warp device (default: CUDA if available, else CPU) |
| `--n-sensors 2` | second pad on the other finger becomes sensor 1 |
| `--renderer gl` / `camera` / `rtx` | force one render route (default `auto`: GL, then camera; never RTX) |
| `--no-video`, `--video-scale 0.5` | skip or shrink the video |
| `--part hex --hex-yaw-deg 30` | optional clip: grasp the hex prism across two corners (0 = two flats), lift and hold. Run with `--no-video` only so far |
| `--raw`, `--realism` | also log placeholder raw counts; enable the realism layer |

Test settings (environment variables): `XELA_SIM_DEVICE`, `XELA_SIM_RUNS` (demo runs for T10, default 5),
`XELA_SIM_VIDEO_SCALE` (default 1.0).

On the 2-core CPU node used here `run_demo.py` takes about 9 min: 1.7 min to simulate (13,590 steps at about
7.6 ms each) and the rest to render at 4 rays per pixel and encode. The full test suite took 18 min, measured
with a second job on the same two cores for half of that time.

On the L40S node (8 CPU cores) the simulation takes about 93 s on CUDA, the same 7 ms per step as on the CPU:
one world gains nothing from the GPU. The RTX video takes about 80 s more, the full test suite 9 min, and the
first CUDA run about 3 min extra to compile kernels. The first RTX frame on a machine takes about 3 min while
the renderer compiles its shaders.

## Nut-threading task

A second task, added after the peg demo: thread an M16 nut onto a fixed bolt. It is scripted like the peg demo,
but every decision that depends on contact is taken from the pad.

```bash
uv sync --extra examples --extra rtx              # rtx only for the path-traced video
uv pip install -r xela_umi_sim/requirements.txt
python xela_umi_sim/run_nut_demo.py --renderer rtx                           # real threads: needs CUDA
python xela_umi_sim/run_nut_demo.py --thread none --device cpu --no-video    # stand-in nut, any machine
```

It writes `outputs/nut_demo.mp4`, `outputs/nut_demo_log.npz` and `outputs/nut_demo_meta.json`.

**The sequence.** Pick the nut from a stand, carry it over the bolt, lower it until it lands, then turn it
300 deg per grasp: turn, let go, turn back, grasp again (the wrist turns +-180 deg, and 300 deg is a multiple of
60 deg, so the flats line up again). When the nut is tight, ease off and let go, turn back, grasp again, and
torque it: squeeze to 35 N, turn on until the shear across the finger reaches 15 N, hold that for 1 s, ease the
shear off, relax the grip. Then let go and retreat.

**Where the pad decides** (sensing pad only, `nut_task.py`):

| Decision | Signal | Rule |
|---|---|---|
| The nut has landed on the bolt | axial force: shear along gravity, relative to its value while the nut hangs free | at least 0.4 N for two samples |
| How fast to follow the nut down the thread | the same axial force | the tool moves along the bolt to keep it at 0.5 N |
| The nut is tight | shear across the finger | at least 4 N for two samples |
| How far to turn while torquing | the same shear | the tool turns on until it reads 15 N, and holds it there for 1 s |
| Which way tightening shows on the pad | the pad's position about the bolt | computed, not learned from the reading |

With the pads on two opposite flats, a torque about the bolt axis is carried by the shear across the finger:
measured on the CPU with a known torque on a hex part, that shear accounts for 94 % of the torque and the
normal force does not change until the grip slips, at about 0.25 N m with a 10 N grip.

**Result with real threads** (NVIDIA L40S; the run in the video, `outputs/nut_demo.mp4`):

- The landing is felt after 5.7 mm of lowering.
- Once it has engaged in the first stroke, the nut runs down at about 1.9 mm per turn (the M16 pitch is 2 mm; the
  probe without the robot gives 2.0).
- The tight signal fires in the third stroke, after 803 deg of tool rotation, at -6.3 N of shear across the
  finger, against -0.4 to -0.8 N while the nut is running.
- Torque: after a fresh grasp the shear is brought up to the target and held for 1.0 s at a mean of 15.3 N
  (13.6 to 17.5 N), with a 28 N grip. The nut turns another 10 deg during the hold, with the tool (no slip).
- The nut ends 0.14 mm below the nominal seat (pressed into the soft washer), upright, and neither turns nor
  moves after it is released.
- 31 s of simulated time take about 4.5 min with the video; no contact was dropped by the solver.

Development runs with the same friction switch but earlier versions of the torque phase: four held 14.2, 14.9,
15.0 and 17.0 N on average; two ran out of wrist travel and averaged 8.4 and 10.6 N (which led to the fresh
grasp); one stopped on a false tight signal with the fingertips on the old square collar and averaged 3.6 N
(which led to the round washer).

**Touch against a fixed turn count** (round washer; the torque phase does not change anything before the tight
signal). The washer under the nut sets where it goes tight. The count of 800 deg is what the touch-stopped run
needs at 35 mm. Only the stop differs: the fixed-count runs still use touch for the landing and for following
the thread.

| Seat height | Stopped by touch | Stopped after 800 deg |
|---|---|---|
| 33 mm | seated, after 1163 deg; shear at the stop 4.9 N | **loose: 1.75 mm above the seat**; peak shear 0.7 N |
| 35 mm | seated, after 803 deg; 6.3 N | seated; peak shear 4.0 N |
| 37 mm | seated, after 437 deg; 4.8 N | seated, then **driven on: peak shear 22 N**, the tool turning about 440 deg further than the nut |

**Torquing the nut.** The tight signal only says the nut has met resistance. To show a sustained reading, the task then torques the nut:

- **Fresh grasp.** It eases the shear off, lets go, turns back and grasps again, so the whole 300 deg stroke is
  available. After the tight signal the seated nut can still turn 10 to 60 deg before the shear reaches the
  target, because the thread contacts are soft; one run ran out of wrist travel when it torqued straight away.
- **Squeeze first.** The grip rises to 35 N while the shear is held at zero, so the pads cannot slip when it
  rises. The gripper's position gain is doubled for this task; with the default it cannot squeeze past about
  22 N.
- **Servo on the pad.** The tool turns at a rate set by the shear error (proportional plus integral), up to
  0.3 rad/s, until three samples read at least 13.5 N, then holds 15 N for 1 s.
- **Ease off in two steps.** Shear to zero at full grip, then the grip back to 10 N. Lowering both together let
  the pads slip with torque stored in the wrist, and the shear swung by 14 N.
- **Stiffer friction while torquing.** MuJoCo's `impratio` is raised from 10 to 100 for this phase only
  (`Sim.set_impratio`, which uses a private SolverMuJoCo method). At 10 the soft friction model lets the pads
  creep about 2 deg/s on the flats under a 0.3 N m twist, and the sensing pad's shear stops rising near 4.5 N;
  at 100 the creep is about 0.3 deg/s. Using 100 for the whole task made the arm-held nut jam near the seat.

The arm's velocity feedforward is smoothed in this phase: when the tool stopped turning it dropped to zero at
once and snapped the wrist back by about a degree, which reversed the shear.

**How the thread is simulated.** Thread geometry is NVIDIA's Factory M16 nut and bolt (IsaacGymEnvs, BSD
3-Clause), downloaded at run time as Newton's `nut_bolt_sdf` example does, not copied into this repository.
Contact between them uses mesh distance fields, which need CUDA, and Newton's own contact detection, so the
task runs with `contact.model = "newton"` and not with the validated default. The nut is one body with two
sets of collision shapes: a solid hexagonal prism for the pads and the stand, and the thread mesh for the bolt
and the washer. A shape-pair filter keeps the two apart (`nut_scene.py`).

Thread probes without the robot, the nut held upright and turned at 1 turn per second:

- Friction 0.05, 0.1 and 0.2: the nut engages within the first half turn, then advances 2.0 mm per turn, stops
  at the seat and stays there when let go (these probes used an earlier square collar).
- Friction 0.01, as in Newton's example: the nut runs down on its own. The task uses 0.15.
- Placed 0.5 mm or 1 mm off the axis, or tilted by 2 deg: it still threads on.
- A bare torque on a free nut does not work: it flings the 33 g nut off the bolt. It has to be guided.

**What is not real.**

- **No perception.** The stand and the bolt are where the configuration says. The controller does not read the
  simulator's nut pose, but it does not have to find anything either.
- **Scripted, not learned.**
- **Contact model.** `"newton"` with skin gains chosen for this task (`nut_config()`): the pad indents about 0.2 mm in
  the 10 N grasp. Rigid gains had to be lowered for the 33 g nut, which jittered on its stand with the defaults.
  The gripper's position gain is doubled, and `impratio` is switched to 100 while torquing (see above): both are
  numerical choices made to get a large, steady reading, not measured properties of the hardware.
- **Soft seat.** The thread and washer contacts are MuJoCo soft contacts limited by the 1 ms step, so a seated
  nut keeps turning about 10 deg/s under 0.4 N m. A real nut would stop within a few degrees.
- **Thread.** Loose-fit meshes, friction 0.15, no preload model beyond contact stiffness: "tight" is the nut
  meeting the washer, and 15 N of shear (about 0.4 N m) is a display target, not a torque specification.
- **Evidence.** One GPU. The comparison is one run per cell. The final torque phase was run once with real threads
  (the video); the earlier versions are listed above.
- **Stand-in.** `--thread none` replaces the bolt by a plain post and the seat by a spring. It exists to develop
  and test the motion on a CPU; it says nothing about threads, and nothing holds that nut on its post after the
  final release.
- **Flagged readings.** With the stand-in on the CPU, the readout's check for pulling forces fires for one
  sample (-5.5 N) at the moment the fingers open after the first stroke. The CUDA test run logged two such
  messages (-0.003 N and -1.0 N) that were not traced to a test; that run also covered the peg tests and the
  stand-in. The output clips these to zero, as the contract says. The cause is not understood.

## Cap task

A third task, added after the nut: close a cap whose fastening is hidden. Here the next move depends on what
the robot feels, which is not true of the peg or the nut. Each cap is one of five classes, and all of them look
the same:

| Class | How it closes |
|---|---|
| `thread-cw`, `thread-ccw` | right- or left-hand thread, 2 mm pitch, 1.5 turns down to the seat |
| `twist-cw`, `twist-ccw` | three lugs drop into L-shaped slots, then turn 30 deg under a rim to an end stop |
| `snap` | push past a latch: the force rises to a peak of 5 to 8 N, then gives way with a click |

```bash
python xela_umi_sim/run_cap_demo.py --cap twist-ccw                         # expert strategy, with video
python xela_umi_sim/run_cap_demo.py --cap thread-cw --strategy push+turn-ccw --no-video
python xela_umi_sim/run_cap_demo.py --table --device cpu                    # every strategy x every class
python xela_umi_sim/cap_bench.py                                            # the fastenings without the arm
```

Every cap has the same hexagonal grip (the nut's, 24 mm across flats), skirt, mass (40 g) and landing height
(3 mm above the seat). Every base has the same visible neck. The slot angle and the snap force are drawn from
a seed.

**What is geometry and what is a force law.** The grip, the seat and the twist-lock's slots are contact
geometry. The lugs and the slot ring are invisible collision shapes with their own stiff material; a shape-pair
filter lets the lugs touch only the slot ring. Everything else is a force law on the cap, evaluated from its
pose at the start of every physics step (`cap_mechanism.py`, through `Sim.step_hooks`). Thread geometry needs the
mesh distance fields of the nut task, and those need CUDA. The laws:

- **Centring, every kind.** A cap within 2 mm of the base axis whose skirt reaches over the neck (its bottom
  less than the 3 mm skirt depth above the landing height) is drawn onto the axis by a radial spring (2e4 N/m)
  and held upright by a tilt spring (1 N m/rad). They stand in for the skirt riding on the neck; both are drawn
  only, because a solid neck would block the lugs. Without the radial spring the arm put the twist-lock cap
  1.5 mm off the axis, and its lugs caught on the slot ring's core; without the tilt spring a loose thread cap
  let go on the neck tipped over by 12 to 14 deg.
- **The neck's top, thread and snap.** A cap over the neck but more than 2 mm off the axis rests at the landing
  height (a twist-lock's lugs rest on the slot ring). Without it, a loose cap the fingers knocked aside when
  letting go fell through the drawn neck onto the seat.

- **Thread.** The cap rests on the thread's start. Turned the closing way it engages after 20 deg; from then on
  a stiff axial spring (2e4 N/m) holds it on the helix both ways, and a running torque of 0.006 N m opens it.
  At the seat a torsional spring (10 N m/rad, at most 1 N m) stands in for the clamp load. As in the nut task's
  CPU stand-in, that spring and the running torque act only while the pad feels more than 1 N. A cap that
  nobody holds is kept from turning by damping, the stand-in for thread friction. Turned the wrong way, the cap
  only rides on the start.
- **Snap.** Pushed down, the cap meets a ramp whose force rises from 1 N to the peak over 2.2 mm. Past that it
  clicks, a 0.5 N force draws it onto the seat, and the latch holds against pulls of up to 30 N.
- The pad never reads these forces. It reads the solver's contacts between the fingers and the cap, which carry
  them.

**Robot skills** (`cap_skills.py`). Each skill runs until its own stop condition and reports what it felt.
They read only the joint state (and from it the tool pose), the pad, their own commands and the calibrated
fixture positions (pick stand, base axis, seat height). They never read the cap's pose or its class. A test
parses `cap_skills.py` and the strategy functions in `cap_task.py` to check this.

| Skill | Stops when | Reports |
|---|---|---|
| `pick`, `carry_to_base` | the move ends | tool error |
| `LowerUntilContact` | the axial force reaches 0.4 N | travel; estimated height of the cap above the seat |
| `Push` | the force gives way (click), or after a ramp to 10 N | click or not, peak force, descent |
| `Twist(direction, max_deg)` | hard stop (4 N of shear in the turning direction), drop, angle or wrist limit | angle turned, descent, peak shear |
| `Regrasp(direction)` | grip settled | let go, turn back by a multiple of 60 deg, grip again |
| `PullTest` | the pull reaches 3 N for 1.5 s, or the tool has risen 2 mm; then back down | lift, peak pull, held |
| `EaseOff`, `Release`, `retreat` | - | - |

The axial force is the pad's shear along gravity relative to a zero: the cap hanging free after the pick, or
resting on the base after a fresh grasp. The push and the pull test squeeze to 20 N; at 10 N the cap slips
through the fingers. Even at 20 N it slips about 0.3 mm in a 10 N push, and the zero is then off by about 1 N, so
the push test ends by easing the force off, letting go and grasping again. The push test, the regrasp and the
pull test ease the force off before the fingers open: otherwise the arm's stored push drops the tool about
1.4 mm and shoves the cap aside. They ease to the pad's zero, which can itself be off, so the tool can still
jump a millimetre or two when the fingers open; the centring keeps the cap in place.

The zero can still be off by a newton or two after a regrasp (a free 40 g cap once read a 2.3 N pull), so no
decision rests on the absolute reading. The pull test raises the tool at 4 mm/s and measures the pull from the
reading at its own start, after the squeeze has settled. It stops raising at 3 N or after 2 mm, then lowers
the tool back to where it started, so a loose cap rests on its support again before anything else. Asked for
3 N, fastened caps let the tool rise 0.26 to 0.56 mm at a measured 2.8 to 3.6 N; a thread turned the wrong way
came up the full 2 mm. A cap on its thread holds even before it is tight, so the test tells loose from caught,
not tight from loose.
While twisting, a drop is judged against the reading's own level over the last half second: an absolute
threshold made a 2 N zero error pause the turn every cycle.

A click is the tool surging down faster than its feed can move it (0.4 mm in 40 ms). A drop while twisting:
the support goes, or the tool sinks faster than a thread could draw it (0.15 mm in 0.1 s). The turn then
pauses, because a slot is only about 10 deg wider than a lug; if the tool sinks 0.5 mm the cap has dropped,
otherwise the turn goes on after 0.5 s. Without the pause the probe rode over the first slot it met.

**Expert strategy** (`cap_task.expert_strategy`), a decision tree over the reports:

1. Pick the cap, carry it over the base and lower it until it lands. If it lands at the seat, its lugs went
   straight into the slots: a twist-lock.
2. Push up to 10 N. A click means a snap, and the snap is closed.
3. Otherwise twist clockwise up to 150 deg, pressing with 1 N:
   - the cap drops: a twist-lock. Turn on to the stop. A stop within 20 deg means the wrong way, so turn the
     other way to the stop.
   - the cap advances (at least 0.3 mm): a thread. Regrasp and run it down until it goes tight.
   - nothing: do the same counter-clockwise, up to 300 deg.
4. Pull with 3 N, let go, retreat.

**Scoring** (`cap_hidden.verify`, from the true state, after the robot has let go). The cap must be on the axis
within 1 mm, upright within 3 deg, within 0.4 mm of the seat, and fastened. Fastened means: a thread tightened
to at least 0.08 N m at the seat and not backed off by more than 5 deg since; a twist-lock at least 18 deg
past its slot; a snap clicked.

**Does the task need touch?** Every strategy on every class (`run_cap_demo.py --table`, seed 2, CPU). The
fixed scripts run the same pick, carry and landing, then their steps blind, then the pull test; the expert
decides each step from the reports.

| strategy | thread-cw | thread-ccw | twist-cw | twist-ccw | snap | closed |
|---|---|---|---|---|---|---|
| expert | yes | yes | yes | yes | yes | 5/5 |
| push | no | no | no | no | yes | 1/5 |
| turn-cw | yes | no | yes | no | no | 2/5 |
| turn-ccw | no | yes | no | yes | no | 2/5 |
| push+turn-cw | yes | no | yes | no | yes | 3/5 |
| push+turn-ccw | no | yes | no | yes | yes | 3/5 |
| push+turn-cw+turn-ccw | no | yes | no | yes | yes | 3/5 |
| push+turn-ccw+turn-cw | yes | no | yes | no | yes | 3/5 |

A fixed script closes at most three of the five: the classes of its last turning direction, and the snap if
it pushes. Turning both ways does not help, because the second pass undoes the first: it unscrews a thread
tightened the other way, and turns a locked twist-lock back out from under its rim. Only the strategy that
reads the touch reports closes all five. An expert episode takes 16 to 31 s of simulated time and 1 to 2.5 min on the CPU;
the two-pass scripts take up to 52 s and 5.5 min.

## Versions

| | |
|---|---|
| Newton repo commit (`git rev-parse HEAD` before this work) | `f8419b295f128d2835a5d9e7bafb9f181ae74924` |
| newton | 1.9.0.dev0 (this checkout) |
| warp-lang | 1.20.0.dev20261117 |
| mujoco (`mujoco-core`) | 4.0.1 |
| mujoco_warp | 4.0.1 |
| Python | 3.12.15 |
| ovrtx, ovstage (RTX route only) | 0.7.0.1794596436, 0.4.0.1794520352 |
| GPU used for the CUDA and RTX results | NVIDIA L40S, driver 610.43.02 |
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

The numbers in the table are from the CPU device; all 18 tests also pass on CUDA (see below the table).
"Extra" rows are checks beyond the ten in the handover.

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
| T9 Repeat | pass | runs are bit-for-bit identical on the CPU (maximum difference 0 N); on CUDA they are not, and the check is statistical (below) |
| T10 End to end | pass | MP4 (H.264, yuv420p, 1600 x 720, 30 fps) and NPZ written; peg inserted in 5 of 5 runs |
| Extra: static press chatter | pass | sum z std 2.5e-6 N |
| Extra: friction pair | pass | skin 1.0 on part 0.8 behaves as 1.0: holds 4.74 N on the 5 N box, slides at 5.5 N |
| Extra: only taxels touch | pass | 0 N on finger boxes and pad plates; skin indentation 0.19 mm per pad in the grasp |
| Extra: tactile stop | pass | insertion stops 10 ms after touch-down on an upward shear swing (3.70 N, then 1.81 N); no trigger on the way down; peg left standing on the bottom |
| Extra: optional outputs | pass | raw counts, 0.1 gf quantisation and the realism layer keep shape and dtype |
| Extra: default taxel order | pass | driver index 0 at the cable-side-left corner, row-major |
| Extra: no pulling force on the bench | pass | minimum normal reading 0 N over all bench presses and pushes |

Read T10 and T9 together: on the CPU the five runs are identical, so "5 of 5" is one result five times. On
CUDA the runs differ, and the peg was still inserted in 5 of 5.

**CUDA (L40S).** 18 of 18 pass, with two tests changed because they assumed bit-for-bit repeatable simulations:

- **T9.** The handover's criterion (two same-seed runs within 1e-4 N) holds on the CPU and fails on CUDA. Five
  same-seed CUDA runs (ten pairs) agreed within 0.005 N everywhere except at the impact when the peg touches
  the fixture rim: one or two samples at t = 9.77 s, where single taxels differed by up to 0.46 N and the summed
  force by up to 1.29 N. The outcome was the same in all five: tactile stop at 11.79 s, final peg position
  within 0.003 mm. A CUDA run differs from the CPU run by the same amount at the same sample (0.16 N). On CUDA
  the test therefore checks that 99.9 % of all readings agree within 0.02 N, that the tactile stop is within
  one tactile sample, and that the final peg position is within 0.1 mm. On the CPU it still checks 1e-4 N.
  Margin of the CUDA check: over the ten pairs the 99.9 % quantile was at most 0.0034 N, and at most 20 of the
  65,232 readings exceeded 0.02 N, where the quantile allows 65. Those ten pairs were checked from saved logs;
  the test itself ran once under pytest on the GPU, on two further runs, and passed.
- **Extra: optional outputs.** The realism-layer seed check compared two simulations exactly; on CUDA they differ
  by about 1e-7 N. It now compares within 1e-5 N, far below the 4 mN noise it checks.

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

**Added tasks.** The nut and cap tasks are not in the handover. In the cap task the thread, the snap and the
skirt over the neck (centring, upright, rest on the neck's top) are force laws on the cap, not geometry; the
twist-lock's slots are contacts. The verifier reads the true state, which no skill does. Details and numbers
are under [Cap task](#cap-task).

**Tests and video:**

- T3 and T5 place the box with a 0.05 rad yaw, to avoid a contact-generation tie
  (`notes/boxbox_symmetric_tie.md`).
- T4 uses sixteen 1 kg probes on vertical slides, pressed with 1 N one at a time.
- Shear arrows are clipped at one cell (0.2 N) and drawn darker beyond that.
- The time series is two stacked plots, not one plot with two y scales.
- T9 keeps the handover's 1e-4 N criterion on the CPU only. On CUDA it is a statistical check, because CUDA runs
  are not bit-for-bit repeatable; the measurements are under [Validation results](#validation-results).
- The video's look is not the handover's: light grey arm (the real one is black), light table and backdrop, and
  a camera pulled back to keep the whole arm in frame. Display only; the physics log is identical.

**Files added to the planned layout:** `sim.py` (solver, contacts, tactile sampling), `render.py` (GL, camera
and RTX routes), `video.py` (frame assembly and encoding), `phase_checks.py`.

**Commits:** not strictly one per phase. Phases 1 and 2 share a commit (`scene.py` builds the arm and the
fingers), the arm tests of phase 4 landed with phase 6 because they need the demo loop, and the documentation
and later fixes are separate commits.

## Known limitations

- **CUDA results come from one machine and one day** (L40S, driver 610.43.02). Run the tests on the lab's GPU
  machine before relying on them; the T9 thresholds on CUDA were set from five runs there.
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
- **The cap task's thread, snap and skirt are force laws, not geometry** (only the twist-lock's slots are
  contacts); see [Cap task](#cap-task). Their stiffnesses are chosen, not measured. On the robot side, the
  axial zero can be a newton or two off after a slip in the grip, the estimated height above the seat drifts
  after slips and regrasps, the pad reads less than the true snap peak (4.9 N of 5.9 N at seed 2), and the
  axial reading is noisy while the cap slides on the slot ring. The skills work around the first and report the
  rest as they are.
- **Rigid fingers, placeholder geometry** (Q3). No fin-ray compliance.
- **Taxel order and shear signs are unconfirmed** (Q2).
- **Edge contact does not show uneven z across rows** (open bug, see the phase table).
- **Hydroelastic contact (Phase 7) was tried and not adopted.** `contact.model` now switches between the
  validated MuJoCo contacts (default), Newton contacts with gains in force units, and hydroelastic contact
  (CUDA only). The result is mixed: hydroelastic gave readings that follow the covered area and a skin about 6
  times softer, but with shear noise, short of the softness target, and slow when made softer; Newton contacts
  reach the softness target on the bench but failed two checks in the grasp. Numbers, and which runs were not
  valid, are in `notes/contact_models.md`. The demo and the tests use the default only.

## Rendering route

`render.py` has three routes (`video.renderer`, `--renderer`):

| Route | What it is | Needs | Status |
|---|---|---|---|
| `camera` | `newton.sensors.SensorCamera`, Newton's Warp ray tracer | nothing extra; runs on the CPU | used for every image on the CPU node |
| `gl` | `newton.viewer.ViewerGL(headless=True)` + `get_frame()` | offscreen OpenGL (EGL) | failed on the CPU node (no EGL); rendered the full video on the L40S node |
| `rtx` | `newton.viewer.ViewerRTX(headless=True)` + `get_frame()`, NVIDIA's OVRTX path tracer (the renderer family Isaac Sim uses) | RTX-capable GPU, `uv sync --extra rtx` | rendered the full video on the L40S node |

`"auto"` tries `gl` and falls back to `camera`. It never picks `rtx`, which needs a proprietary package. The
close-up inset and the sensor-axis overlay are drawn the same way on every route.

**RTX route.** This gives the picture closest to Isaac Sim: soft shadows, ambient occlusion and bounce light.
What it needed:

- **Linear colours.** The configured colours are display (sRGB) values. The path tracer reads them as linear
  albedo, which washed every colour out, so the route converts them while it renders (`video.rtx_linear_colors`).
- **Fixed field of view.** The viewer writes its field of view into the USD camera on the first frame, so the
  close-up is cropped out of a full frame instead of using its own lens.
- **No camera switching.** The path tracer accumulates over time. The video renders all close-ups first, then
  the main view, with warm-up renders after each cut (`video.rtx_warmup_frames`, `rtx_subframes`).
- **Lighting preset.** `video.rtx_environment = "default"` (dome plus one distant light). `"studio"` over-exposes
  this light scene.
- Headless, the viewer opens no window, so it needs no OpenGL.

**GL route.** It works, but with the light palette its picture is pale: light surfaces clip to near-white, and
the viewer draws its own checkered ground. Nothing was tuned for it.

**Camera route.** `SensorCamera` is Newton's camera *sensor*: a Warp ray tracer built to produce observations for policies, not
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

These are display-only: the physics log is byte-for-byte the same with and without them (checked again on the
CPU after the palette and camera change). The first version of the video had none of them (one ray per pixel,
default lighting, flat-shaded dark arm).

## Progress log

| Phase | What works | What doesn't | Screenshot |
|---|---|---|---|
| 0 Setup | install from `uv.lock`; Newton's `ik_cube_stacking` example runs headless on the CPU | `ViewerGL` (no EGL); frame taken with `SensorCamera` | `outputs/phase0.png` |
| 1 Table and arm | MJCF import keeps gains, force ranges, gravity compensation, armature, friction loss and the carriage equality; hold drift 0.000 mm; overshoot 0.82 mm; model dump `outputs/phase1_model.xml` | dump not inspected in the MuJoCo viewer (no display) | `outputs/phase1.png` |
| 2 Fingers and pad | stock finger shapes off; rigid fin-ray fingers and 16-taxel pads on both carriages; opens to 80 mm and closes to 0.5 mm without contact, jitter 3 um | fingers are placeholders (Q3) | `outputs/phase2.png` |
| 3 Readout | `(n, 16, 3)` float32 at 100 Hz; exactly 0 N for 2 s without contact | - | `outputs/phase3.png` |
| 4 Validation | T1-T7 and the bench extras pass | softness target missed | - |
| 5 Demo task | all 12 phases pass their checks; insertion runs to the bottom of the hole (31.0 mm) and stops on the tactile signal | needs true peg pose for alignment | - |
| 6 Video and logs | `demo.mp4` 1600 x 720 at 30 fps, synced panel; `demo_log.npz`, `demo_meta.json`; T8-T10 pass on the CPU and on CUDA; GL and RTX routes render the video on an L40S | GL picture is pale | `outputs/demo.mp4` |
| 7 Stretch | realism layer; `n_sensors = 2` demo run inserts the peg; two-sensor video (RTX route); hex prism clips (logs only) | hydroelastic tried on the bench, not adopted (`notes/contact_models.md`); fin-ray compliance not done | - |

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
| `contact_study.py` | bench scorecard for the three contact models (`notes/contact_models.md`) |
| `nut_scene.py`, `nut_task.py`, `run_nut_demo.py` | nut-threading task: scene, controller, entry point |
| `cap_hidden.py`, `cap_scene.py`, `cap_mechanism.py` | cap task, hidden side: the classes and the verifier, the scene, the coded fastenings |
| `cap_skills.py`, `cap_task.py`, `run_cap_demo.py` | cap task, robot side: touch skills, strategies, entry point and table |
| `cap_bench.py` | the cap fastenings on a bench, without the arm |
| `tests/` | T1-T10, the nut task, the cap task |
| `notes/` | contact-parameter findings; a MuJoCo Warp contact tie with a repro script |
| `calib/xela_raw_calib.json` | placeholder raw-count calibration |
| `assets/trossen_wxai/` | unmodified WXAI MJCF and meshes, licence, source commit |
