# Contact parameters on the MuJoCo path

How Newton shape materials reach MuJoCo, which values this package sets, and what they achieve.
Checked against Newton 1.9.0.dev0 @ `f8419b29` and MuJoCo Warp 4.0.1 by reading the source and by dumping the
generated model with `SolverMuJoCo(..., save_to_mjcf=...)`. Everything below is for
`use_mujoco_contacts=True` (MuJoCo's own collision detection, assumption A7).

## How `SolverMuJoCo` maps a Newton shape to a MuJoCo geom

| MuJoCo geom field | Comes from | Notes |
|---|---|---|
| `friction` | `ShapeConfig.mu`, `mu_torsional`, `mu_rolling` | Torsional and rolling terms only act with `condim` 4 or 6. |
| `solref` | `ShapeConfig.ke`, `kd`, converted as `timeconst = 2 / kd`, `dampratio = kd / 2 * sqrt(1 / ke)` | The defaults (`ke=2500`, `kd=100`) give MuJoCo's default `(0.02, 1)`. |
| `solref` (raw) | custom attributes `mujoco:solref` **and** `mujoco:solref_mode = 1` | Mode 1 (`SOLREF_MODE_RAW`) makes the solver use `mujoco:solref` verbatim. Without the mode the raw value is ignored. |
| `solimp` | custom attribute `mujoco:geom_solimp` | Default `(0.9, 0.95, 0.001, 0.5, 2)`. |
| `condim` | custom attribute `mujoco:condim` | Default 3. |
| `priority`, `solmix`, `group` | `mujoco:geom_priority`, `mujoco:geom_solmix`, `mujoco:geom_group` | Defaults 0, 1, 0. |
| `margin` | `ShapeConfig.margin` | Outward offset of the surface; 0 here. |
| `gap` | `ShapeConfig.gap`, or `builder.rigid_gap` when `None` | Extra *detection* distance. See below. |

The custom-attribute namespace is `mujoco:` (the handover's `mjc:` is only the USD spelling). Call
`SolverMuJoCo.register_custom_attributes(builder)` before adding shapes, then pass
`custom_attributes={"mujoco:solref": ..., "mujoco:solref_mode": 1, ...}` to `add_shape_*`. This package does that
in `xela_pad.material_attributes()`, so the values in `config.py` are the literal MuJoCo values.

Not used on this path: `ShapeConfig.kf`, `mu_static`, `restitution`, `ka`. Newton's force-space conversion of
`ke`/`kd` (which would make `ke` a physical stiffness in N/m) is only applied with Newton contacts
(`use_mujoco_contacts=False`); with MuJoCo contacts the solver warns that it is skipped.

### Two defaults that bite

- **`builder.rigid_gap` defaults to 0.1 m** and is passed straight through as `geom_gap`. Every pair within 0.2 m
  then becomes a contact candidate, which overflowed the default constraint buffer in the first pad test
  (`nefc overflow - please increase njmax`) and silently left taxels unloaded. This package sets
  `builder.rigid_gap = contact_gap` (1 mm) and sizes `nconmax = 600`, `njmax = 2400` explicitly.
  Contacts only carry force once the surfaces touch; the gap is detection distance, not standoff.
- **MJCF-imported bodies have locked inertia.** Shapes added to them later do not add mass unless
  `builder.body_lock_inertia[body]` is cleared first (`scene._add_gripper` does this for the fingers and pads).

## How a pair combines its two geoms

With equal priority (the default, used here):

- **Friction: the larger value.** Skin 1.0 against part 0.8 gives 1.0. Verified by
  `test_friction_pair_uses_the_larger_coefficient`: a 5 N box holds a 4.74 N in-plane push and slides at 5.5 N.
  (Push in the contact plane. A force at the box's centre of mass tips the box over the 18.6 mm pad at
  about 4.6 N, which looks like early slip.)
- **solref and solimp: the mean** of the two geoms (equal `solmix`). A skin-on-part contact therefore uses
  `solref = (0.01, 1.8)` and `solimp = (0.7, 0.95, 0.001, 0.5, 2)` with the values below.

## Values in `config.py` and what they give

| Parameter | Value |
|---|---|
| timestep | 1 ms |
| cone / impratio | elliptic / 10 (never raised) |
| solver / integrator | Newton, 100 iterations / implicitfast |
| skin `solref`, `solimp` | `(0.01, 2.6)`, `(0.5, 0.95, 0.001, 0.5, 2)` |
| part and rigid `solref`, `solimp` | `(0.01, 1.0)`, `(0.9, 0.95, 0.001, 0.5, 2)` |
| friction | skin 1.0, parts 0.8, fingers and table 0.6 |
| `condim` | 3 |
| carriage coupling (equality) `solref` | `(0.004, 1)` |

Measured on the CPU device:

| Quantity | Target | Achieved |
|---|---|---|
| Indentation, 5 N flat box on the pad (T3 scene) | about 0.5 mm | **0.028 mm** |
| Indentation per pad in the 10 N grasp | under the 1 mm taxel height | 0.19 mm |
| Force chatter in a static press | none | sum z std below 1e-4 N |
| Shear creep, 2 N on the 5 N box | small | 0.028 mm/s |
| Peg creep in the 3 s hold (T6) | under 0.5 mm | about 0.1 mm |
| Plate or finger shapes loaded in the grasp | none | none |

## Why the 0.5 mm softness target is not met

MuJoCo's soft constraints are not springs with a stiffness in N/m. In static equilibrium a contact's
indentation is

    r = f * A * (1 - d) / (d * k),      k = 1 / (dmax * timeconst * dampratio)^2

where `d` is the impedance from `solimp` and `A` is the inverse effective mass seen by that contact. Two
consequences follow.

1. **Softness scales with the bodies' masses and with the load per contact.** The same parameters give about
   seven times more indentation in the grasp (light peg, light fingers, 10 N on 48 contacts per pad) than in the
   T3 scene (5 N box on 64 contacts). Tuning T3 to 0.5 mm would put the grasp at several millimetres, far past
   the 1 mm the taxels stand proud of the plate.
2. **Softness and friction creep come from the same regulariser.** A held part creeps at
   `v = f_t * A * (1 - d) / (d * b * impratio)` with `b = 2 / (dmax * timeconst)`. Lowering `d` softens the skin and
   speeds the creep by the same factor. The handover says not to buy this back with `impratio`.

The one lever that softens without adding creep is `dampratio > 1` (it lowers `k` and leaves `b` alone), at the
cost of a slower approach to the final indentation: time constant `2 * dmax * timeconst * dampratio^2`, about 60 ms
for the pair values used. The chosen values split the budget: 0.19 mm in the grasp, about 0.1 mm of creep
in the 3 s hold.

Softness matters beyond realism. With a first, stiffer setting (skin `solref = (0.01, 1)` and the default
`solimp`) the grasp indentation was about 15 um, and a
0.1 deg misalignment between gripper and peg was enough to move the whole load to one edge of the pad and lock
in several newtons of shear.

Treat the force scale as "sim newtons" until it is fitted to real XELA logs. A physically stiff skin (N/m)
needs either Newton contacts (Phase 7, `use_mujoco_contacts=False`) or taxels on compliant joints.

## Things MuJoCo Warp does not give you

- **No `noslip` solver.** Creep in a held grasp is limited by elliptic cones and `impratio` only.
- **No tangential stiffness.** Shear in the reading is the solver's friction force. It is there in a static hold
  (the reason this design was chosen), but there is no elastic shear deflection before slip.
- **Point contacts.** A box-box pair has at most four points, so a taxel that overlaps the part by a sliver
  carries as much as a fully covered one. The demo therefore puts the peg's top edge inside a taxel row, not
  in the 0.2 mm gap between rows (see `grasp_top_overlap` in `config.py`).
