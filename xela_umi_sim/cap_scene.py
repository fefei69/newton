# SPDX-License-Identifier: Apache-2.0
"""Scene of the cap task: arm, gripper, a pick stand, a base with a neck, and a cap.

Every cap has the same hexagonal grip, the same skirt (drawn only) and the same mass, and every base the same
visible neck. What differs is hidden:

* a twist-lock cap carries three lugs inside its skirt, and its base has L-shaped slots: a slot to drop the lug
  in, a groove under a rim to turn it along, and an end stop. These are contact shapes, drawn invisible.
* a threaded or snap cap has no extra shapes: the thread and the snap are force laws on the cap
  (:mod:`xela_umi_sim.cap_mechanism`). Their base offers only the seat.

The grip touches only plain part material, and the lugs touch only the slot shapes, which have their own stiff
material; the shape-pair filter below enforces that split.
"""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, field

import warp as wp

import newton

from .cap_hidden import CapSpec
from .config import Config
from .scene import Scene, _add_arm, _add_gripper, _add_table, _index, _shape_cfg, new_builder, resolve_device
from .xela_pad import contact_attributes

Z_AXIS = wp.vec3(0.0, 0.0, 1.0)


@dataclass
class CapScene(Scene):
    """Scene of the cap task. ``cap_body`` and the shape lists are for the episode runner, the mechanism and the
    verifier; the skills get only the calibrated fixture positions (:attr:`fixture`)."""

    cap_body: int = -1
    cap_q: int = -1
    """``joint_q`` index of the cap's free joint (position, then quaternion)."""
    grip_shapes: list[int] = field(default_factory=list)
    lug_shapes: list[int] = field(default_factory=list)
    lock_shapes: list[int] = field(default_factory=list)
    """Slot, groove and stop shapes of a twist-lock base."""
    cap_start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World position of the cap's centre on the stand."""
    base_axis: tuple[float, float] = (0.0, 0.0)
    seat_z: float = 0.0
    """World height of the seat: where a closed cap's grip face rests."""
    land_z: float = 0.0
    """World height at which a cap's grip face first rests on the base."""
    with_robot: bool = True

    @property
    def fixture(self) -> dict:
        """Calibrated positions a robot may use: pick stand, base axis and seat height."""
        return {
            "cap_start": self.cap_start,
            "base_axis": self.base_axis,
            "seat_z": self.seat_z,
            "grip_height": self.cfg.cap.grip_height,
        }


def _visual(shape_cfg: newton.ModelBuilder.ShapeConfig) -> newton.ModelBuilder.ShapeConfig:
    out = copy(shape_cfg)
    out.has_shape_collision = False
    out.has_particle_collision = False
    return out


def _hidden(shape_cfg: newton.ModelBuilder.ShapeConfig) -> newton.ModelBuilder.ShapeConfig:
    out = copy(shape_cfg)
    out.is_visible = False
    return out


def _lock_cfg(cfg: Config) -> newton.ModelBuilder.ShapeConfig:
    """Material of the lugs and the slots: stiff, like the nut task's thread surfaces."""
    cc = cfg.cap
    return newton.ModelBuilder.ShapeConfig(
        margin=0.0,
        mu=cc.lock_mu,
        ke=cc.lock_ke,
        kd=cc.lock_kd,
        gap=cfg.contact.contact_gap,
        density=0.0,
        mu_torsional=0.0,
        mu_rolling=0.0,
        is_visible=False,
    )


def _arc_boxes(
    builder, cfg: Config, centre_xy, angles: tuple[float, float], z_range, label: str, extend=(False, False)
) -> list[int]:
    """Boxes along an arc of the slot ring between two world angles [rad] (counter-clockwise from the first).

    Neighbouring boxes overlap by ``seam_overlap``, so that a lug sliding over the top never meets the edge of
    the next box. ``extend`` says whether the first and the last box also reach past the arc's ends; the ends
    that form a slot's edge or an end stop must not.
    """
    cc = cfg.cap
    a0, a1 = angles
    span = a1 - a0
    if span <= 1e-6:
        return []
    n = max(1, math.ceil(math.degrees(span) / cc.tooth_segment_deg))
    r_in, r_out = cc.core_radius, cc.teeth_outer_radius
    r_mid = 0.5 * (r_in + r_out)
    over = cc.seam_overlap / r_mid
    z0, z1 = z_range
    shapes = []
    for i in range(n):
        lo = a0 + i * span / n - (over if (i > 0 or extend[0]) else 0.0)
        hi = a0 + (i + 1) * span / n + (over if (i < n - 1 or extend[1]) else 0.0)
        c = 0.5 * (lo + hi)
        shapes.append(
            builder.add_shape_box(
                -1,
                xform=wp.transform(
                    (centre_xy[0] + r_mid * math.cos(c), centre_xy[1] + r_mid * math.sin(c), 0.5 * (z0 + z1)),
                    wp.quat_from_axis_angle(Z_AXIS, c),
                ),
                hx=0.5 * (r_out - r_in),
                hy=r_mid * math.tan(0.5 * (hi - lo)),
                hz=0.5 * (z1 - z0),
                cfg=_lock_cfg(cfg),
                label=f"{label}_{i}",
            )
        )
    return shapes


def _add_lock_ring(builder, cfg: Config, spec: CapSpec, centre_xy, seat_z: float) -> list[int]:
    """Slots, grooves and stops of a twist-lock base, as boxes between the core and the neck's outer radius.

    Going from a slot's centre in the closing direction: the slot (open), the groove (only the rim above it),
    then solid teeth up to the next slot. Going the other way from a slot: solid teeth at once.
    """
    cc = cfg.cap
    r_mid = 0.5 * (cc.core_radius + cc.teeth_outer_radius)
    period = 2.0 * math.pi / cc.lugs
    slot_half = 0.5 * cc.slot_width / r_mid
    stop = math.radians(cc.lock_deg) + 0.5 * cc.lug_width / r_mid
    rim = (seat_z - cc.rim_thickness, seat_z)
    full = (seat_z - cc.teeth_depth, seat_z)
    s = spec.direction
    shapes = []
    for k in range(cc.lugs):
        a = math.radians(spec.slot_deg) + k * period
        # (start, end) in the closing direction from the slot centre, and the height range they fill
        # the rim may reach into the teeth beyond the stop (same top face); nothing may reach into a slot or groove
        pieces = [
            ((slot_half, stop), rim, "rim", (False, True)),
            ((stop, period - slot_half), full, "tooth", (False, False)),
        ]
        for (u0, u1), z_range, name, (ext0, ext1) in pieces:
            w0, w1 = a + s * u0, a + s * u1
            ext = (ext0, ext1)
            if w1 < w0:
                w0, w1, ext = w1, w0, (ext1, ext0)
            shapes += _arc_boxes(builder, cfg, centre_xy, (w0, w1), z_range, f"base/{name}_{k}", ext)
    # the core inside the ring keeps the lugs from swinging inward
    shapes.append(
        builder.add_shape_cylinder(
            -1,
            xform=wp.transform(
                (centre_xy[0], centre_xy[1], seat_z - 0.5 * cc.teeth_depth - 0.5e-3), wp.quat_identity()
            ),
            radius=cc.core_radius,
            half_height=0.5 * cc.teeth_depth,
            cfg=_lock_cfg(cfg),
            label="base/core",
        )
    )
    return shapes


def build_cap_scene(cfg: Config, spec: CapSpec, with_robot: bool = True, cap_inertia_scale: float = 1.0) -> CapScene:
    """Build the work cell of the cap task.

    Args:
        cfg: Package configuration. ``cfg.contact.model`` must be ``"newton"``.
        spec: The cap's hidden fastening; a twist-lock's base geometry depends on it.
        with_robot: False leaves out the arm and the gripper (the mechanism bench).
        cap_inertia_scale: Factor on the cap's rotational inertia. The bench, which turns a free cap with forces
            applied once per step, gives it the inertia it has when the arm holds it.
    """
    cfg.validate()
    if cfg.contact.model != "newton":
        raise ValueError('the cap task needs contact.model = "newton"')
    cc = cfg.cap
    builder = new_builder(cfg)
    _add_table(builder, cfg)
    pads, tcp_x, finger_shapes = [], 0.0, []
    if with_robot:
        _add_arm(builder, cfg)
        pads, tcp_x, finger_shapes = _add_gripper(builder, cfg)

    base = cfg.base_position
    table_z = cfg.table.height
    part = _shape_cfg(cfg, cc.grip_mu, kind="part")
    part_attrs = contact_attributes(cfg, "part")

    # pick stand: a block with a post the cap's grip face rests on
    sx, sy, sz = cc.stand_size
    stand_xy = (base[0] + cc.stand_xy[0], base[1] + cc.stand_xy[1])
    builder.add_shape_box(
        -1,
        xform=wp.transform((stand_xy[0], stand_xy[1], table_z + 0.5 * sz), wp.quat_identity()),
        hx=0.5 * sx,
        hy=0.5 * sy,
        hz=0.5 * sz,
        cfg=part,
        color=cc.stand_color,
        label="stand",
        custom_attributes=part_attrs,
    )
    post_half = cc.stand_post_radius / math.sqrt(2.0)
    post_top = table_z + sz + cc.stand_post_height
    builder.add_shape_box(
        -1,
        xform=wp.transform((stand_xy[0], stand_xy[1], post_top - 0.5 * cc.stand_post_height), wp.quat_identity()),
        hx=post_half,
        hy=post_half,
        hz=0.5 * cc.stand_post_height,
        cfg=part,
        color=cc.stand_color,
        label="stand/post",
        custom_attributes=part_attrs,
    )

    # base: a block, a neck that looks the same for every type, and the type's hidden shapes
    base_xy = (base[0] + cc.base_xy[0], base[1] + cc.base_xy[1])
    seat_z = table_z + cc.seat_height
    block_top = seat_z - cc.block_below_seat
    builder.add_shape_cylinder(
        -1,
        xform=wp.transform((base_xy[0], base_xy[1], table_z + 0.5 * (block_top - table_z)), wp.quat_identity()),
        radius=cc.block_radius,
        half_height=0.5 * (block_top - table_z),
        cfg=part,
        color=cc.base_color,
        label="base/block",
        custom_attributes=part_attrs,
    )
    builder.add_shape_cylinder(
        -1,
        xform=wp.transform((base_xy[0], base_xy[1], 0.5 * (block_top + seat_z)), wp.quat_identity()),
        radius=cc.neck_radius,
        half_height=0.5 * (seat_z - block_top),
        cfg=_visual(part),
        color=cc.base_color,
        label="base/neck",
    )
    # the seat every closed cap rests on (inside the slot ring of a twist-lock base)
    seat_half = (cc.core_radius - 0.0008) / math.sqrt(2.0)
    seat_shape = builder.add_shape_box(
        -1,
        xform=wp.transform((base_xy[0], base_xy[1], seat_z - 0.5 * (seat_z - block_top)), wp.quat_identity()),
        hx=seat_half,
        hy=seat_half,
        hz=0.5 * (seat_z - block_top),
        cfg=_hidden(part),
        label="base/seat",
        custom_attributes=part_attrs,
    )
    lock_shapes = _add_lock_ring(builder, cfg, spec, base_xy, seat_z) if spec.kind == "twist" else []

    # cap: on the stand, turned so that two flats face the fingers (the gripper closes along world y)
    r_flat = 0.5 * cc.grip_across_flats
    h = cc.grip_height
    mass = cc.mass
    izz = 0.5 * mass * r_flat**2 * cap_inertia_scale
    ixx = mass * (3.0 * r_flat**2 + h**2) / 12.0 * cap_inertia_scale
    cap_start = (stand_xy[0], stand_xy[1], post_top + 0.5 * h)
    cap_body = builder.add_body(
        xform=wp.transform(cap_start, wp.quat_from_axis_angle(Z_AXIS, 0.5 * math.pi)),
        mass=mass,
        inertia=wp.mat33(ixx, 0.0, 0.0, 0.0, ixx, 0.0, 0.0, 0.0, izz),
        lock_inertia=True,
        label="cap",
    )
    side = 2.0 * r_flat / math.sqrt(3.0)
    grip_shapes = [
        builder.add_shape_box(
            cap_body,
            xform=wp.transform((0.0, 0.0, 0.0), wp.quat_from_axis_angle(Z_AXIS, i * math.pi / 3.0)),
            hx=r_flat,
            hy=0.5 * side,
            hz=0.5 * h,
            cfg=part,
            color=cc.color,
            label=f"cap/grip_{i}",
            custom_attributes=part_attrs,
        )
        for i in range(3)
    ]
    builder.add_shape_cylinder(
        cap_body,
        xform=wp.transform((0.0, 0.0, -0.5 * h - 0.5 * cc.skirt_depth), wp.quat_identity()),
        radius=cc.skirt_radius,
        half_height=0.5 * cc.skirt_depth,
        cfg=_visual(part),
        color=cc.color,
        label="cap/skirt",
    )
    lug_shapes: list[int] = []
    if spec.kind == "twist":
        r_lug = 0.5 * (cc.lug_inner_radius + cc.lug_outer_radius)
        z_lug = -0.5 * h - cc.land_height + 0.5 * cc.lug_height
        for k in range(cc.lugs):
            a = 0.5 * math.pi + k * 2.0 * math.pi / cc.lugs  # the first lug at 90 deg in the cap frame
            lug_shapes.append(
                builder.add_shape_box(
                    cap_body,
                    xform=wp.transform(
                        (r_lug * math.cos(a), r_lug * math.sin(a), z_lug), wp.quat_from_axis_angle(Z_AXIS, a)
                    ),
                    hx=0.5 * (cc.lug_outer_radius - cc.lug_inner_radius),
                    hy=0.5 * cc.lug_width,
                    hz=0.5 * cc.lug_height,
                    cfg=_lock_cfg(cfg),
                    label=f"cap/lug_{k}",
                )
            )
    builder.add_ground_plane(cfg=_shape_cfg(cfg, cfg.table.mu), color=cfg.table.floor_color, label="floor")

    # lugs touch only the slot ring; the grip and the seat never touch the slot ring
    for lug in lug_shapes:
        for other in range(builder.shape_count):
            if other not in lock_shapes and builder.shape_body[other] != cap_body:
                builder.add_shape_collision_filter_pair(lug, other)
    for shape in [*grip_shapes, seat_shape]:
        for other in lock_shapes:
            builder.add_shape_collision_filter_pair(shape, other)

    scene = CapScene(
        cfg=cfg,
        model=None,
        kind="cap",
        pads=pads,
        finger_shapes=finger_shapes,
        tcp_offset=(tcp_x, 0.0, 0.0),
        part_body=cap_body,
        part_width=cc.grip_across_flats,
        part_height=h,
        peg_start=cap_start,
        cap_body=cap_body,
        grip_shapes=grip_shapes,
        lug_shapes=lug_shapes,
        lock_shapes=lock_shapes,
        cap_start=cap_start,
        base_axis=base_xy,
        seat_z=seat_z,
        land_z=seat_z + cc.land_height,
        with_robot=with_robot,
    )
    cap_joint = next(j for j in range(builder.joint_count) if builder.joint_child[j] == cap_body)
    scene.cap_q = builder.joint_q_start[cap_joint]
    if with_robot:
        ac = cfg.arm
        arm_joints = [_index(builder.joint_label, n) for n in ac.arm_joint_names]
        left_joint = _index(builder.joint_label, ac.left_carriage_joint)
        right_joint = _index(builder.joint_label, ac.right_carriage_joint)
        scene.arm_q = [builder.joint_q_start[j] for j in arm_joints]
        scene.arm_qd = [builder.joint_qd_start[j] for j in arm_joints]
        scene.left_q = builder.joint_q_start[left_joint]
        scene.right_q = builder.joint_q_start[right_joint]
        scene.ee_body = _index(builder.body_label, ac.ee_body)
        scene.left_body = _index(builder.body_label, ac.left_carriage_body)
        scene.right_body = _index(builder.body_label, ac.right_carriage_body)
        for q_index, value in zip(scene.arm_q, ac.seed_q, strict=True):
            builder.joint_q[q_index] = float(value)
        builder.joint_q[scene.left_q] = builder.joint_q[scene.right_q] = scene.opening_to_q(cfg.gripper.open_width)
    scene.model = builder.finalize(device=resolve_device(cfg))
    return scene


def cap_config() -> Config:
    """Default configuration of the cap task: the nut task's contact and gripper settings (the cap's grip is the
    nut's hexagon)."""
    from .nut_task import nut_config  # noqa: PLC0415

    return nut_config()
