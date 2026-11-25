# SPDX-License-Identifier: Apache-2.0
"""Scene construction: table, WXAI arm, UMI fin-ray fingers, XELA pads, parts and fixture.

Two scenes are built from the same parts:

* :func:`build_scene` -- the full work cell used by the demo and by tests T2, T6-T10.
* :func:`build_bench` -- a bare fingertip fixed in the world with the pad facing up,
  used by tests T3-T5 so that the arm stays out of the physics.

Frames used below:

* finger frame ``F``: origin at the finger root on its inner face, +x along the finger
  toward the tip, +y toward the opposite finger, +z = x cross y.
* sensor frame ``S``: see :mod:`xela_umi_sim.xela_pad`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

from .config import Config
from .xela_pad import PadHandle, add_pad, material_attributes, quat_to_matrix


@dataclass
class Scene:
    """A finalized model plus the indices the rest of the package needs."""

    cfg: Config
    model: newton.Model
    kind: str
    """``"full"`` or ``"bench"``."""
    pads: list[PadHandle] = field(default_factory=list)
    finger_shapes: list[int] = field(default_factory=list)
    """Every gripper shape that is not a taxel: finger boxes and pad plates. Nothing should load these in a grasp."""

    # --- full scene ---
    arm_q: list[int] = field(default_factory=list)
    """``joint_q`` coordinate index of each arm joint."""
    arm_qd: list[int] = field(default_factory=list)
    left_q: int = -1
    right_q: int = -1
    ee_body: int = -1
    left_body: int = -1
    right_body: int = -1
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Tool centre point (between the pad centres) in the ``ee_body`` frame."""
    peg_body: int = -1
    hex_body: int = -1
    hole_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World position of the hole centre at the fixture's top surface."""
    peg_start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World position of the peg centre at the start."""
    part_body: int = -1
    """Body the demo grasps (peg or hex prism)."""
    part_width: float = 0.0
    """Width of that part along the gripper's closing axis [m]."""
    part_height: float = 0.0
    """Height of that part [m]."""

    # --- bench scene ---
    probe_body: int = -1
    probe_shape: int = -1
    probe_joint_qd: list[int] = field(default_factory=list)
    """DOF index of each poke probe (bench with ``probe="spheres"``)."""
    probe_weight: float = 0.0
    """Weight of one poke probe [N]; a slide force of this size holds it in balance."""
    pad_centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World position of the bench pad's skin centre."""

    def opening_to_q(self, opening: float) -> float:
        """Carriage joint value [m] for a given distance between the two skin surfaces [m]."""
        return 0.5 * (opening - self.cfg.finger.min_opening)

    def q_to_opening(self, q: float) -> float:
        """Distance between the two skin surfaces [m] for a carriage joint value [m]."""
        return 2.0 * q + self.cfg.finger.min_opening


def _index(labels: list[str], name: str) -> int:
    """Index of the unique label equal to ``name`` or ending in ``/name``."""
    hits = [i for i, label in enumerate(labels) if label == name or label.endswith("/" + name)]
    if len(hits) != 1:
        raise KeyError(f"expected exactly one label matching {name!r}, found {len(hits)}")
    return hits[0]


def _shape_cfg(cfg: Config, mu: float, density: float = 0.0, visible: bool = True) -> newton.ModelBuilder.ShapeConfig:
    con = cfg.contact
    return newton.ModelBuilder.ShapeConfig(
        density=density,
        mu=mu,
        mu_torsional=con.mu_torsional,
        mu_rolling=con.mu_rolling,
        gap=con.contact_gap,
        is_visible=visible,
    )


def _box_inertia(mass: float, hx: float, hy: float, hz: float) -> wp.mat33:
    return wp.mat33(
        mass / 3.0 * (hy * hy + hz * hz), 0.0, 0.0,
        0.0, mass / 3.0 * (hx * hx + hz * hz), 0.0,
        0.0, 0.0, mass / 3.0 * (hx * hx + hy * hy),
    )  # fmt: skip


SENSOR_IN_FINGER_ROT = wp.quat_from_matrix(wp.mat33(0.0, -1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0))
"""Rotation of the sensor frame in the finger frame: x_S = -z_F, y_S = -x_F (toward the wrist), z_S = +y_F."""


def pad_in_finger(cfg: Config) -> wp.transform:
    """Sensor frame expressed in the finger frame (A3, Q3)."""
    return wp.transform(
        (cfg.finger.length - cfg.pad.centre_from_tip, cfg.pad.skin_height, 0.0),
        SENSOR_IN_FINGER_ROT,
    )


def add_finger(builder: newton.ModelBuilder, body: int, xform: wp.transform, cfg: Config, name: str) -> list[int]:
    """Add the rigid fin-ray outline (convex boxes) to ``body``.

    Args:
        builder: Model builder.
        body: Carrying body, or -1 for the static world.
        xform: Finger frame in the body frame.
        cfg: Package configuration.
        name: Label prefix.

    Returns:
        Shape indices of the finger boxes.
    """
    fc = cfg.finger
    shape_cfg = _shape_cfg(cfg, fc.mu, density=fc.density)
    attrs = material_attributes(cfg.contact.rigid_solref, cfg.contact.rigid_solimp, cfg.contact.condim)
    hw = 0.5 * fc.width
    t = fc.beam_thickness
    shapes = []

    def box(label, centre, half, angle=0.0):
        local = wp.transform(centre, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), angle))
        shapes.append(
            builder.add_shape_box(
                body,
                xform=wp.transform_multiply(xform, local),
                hx=half[0],
                hy=half[1],
                hz=half[2],
                cfg=shape_cfg,
                color=fc.color,
                label=f"{name}/{label}",
                custom_attributes=attrs,
            )
        )

    # flat inner beam that carries the pad
    box("front_beam", (0.5 * fc.length, -0.5 * t, 0.0), (0.5 * fc.length, 0.5 * t, hw))
    # inclined outer beam: from the root at depth base_depth to the tip at depth tip_depth
    rise = fc.base_depth - fc.tip_depth
    angle = math.atan2(rise, fc.length)
    box(
        "back_beam",
        (0.5 * fc.length, -0.5 * (fc.base_depth + fc.tip_depth) + 0.5 * t, 0.0),
        (0.5 * math.hypot(fc.length, rise), 0.5 * t, hw),
        angle,
    )
    box(
        "base",
        (0.5 * fc.base_block_length, -0.5 * fc.base_depth, 0.0),
        (0.5 * fc.base_block_length, 0.5 * fc.base_depth, hw),
    )
    for i, frac in enumerate(fc.rib_fractions):
        depth = fc.base_depth + (fc.tip_depth - fc.base_depth) * frac
        if depth - 2.0 * t > 1.0e-4:
            box(
                f"rib_{i}", (frac * fc.length, -0.5 * depth, 0.0), (0.5 * fc.rib_thickness, 0.5 * (depth - 2.0 * t), hw)
            )
    return shapes


def _add_table(builder: newton.ModelBuilder, cfg: Config) -> None:
    tc = cfg.table
    shape_cfg = _shape_cfg(cfg, tc.mu)
    attrs = material_attributes(cfg.contact.rigid_solref, cfg.contact.rigid_solimp, cfg.contact.condim)
    builder.add_shape_box(
        -1,
        xform=wp.transform((0.0, 0.0, tc.height - 0.5 * tc.top_thickness), wp.quat_identity()),
        hx=0.5 * tc.top_size_x,
        hy=0.5 * tc.top_size_y,
        hz=0.5 * tc.top_thickness,
        cfg=shape_cfg,
        color=tc.color,
        label="table/top",
        custom_attributes=attrs,
    )
    leg_h = tc.height - tc.top_thickness
    for ix, sx in enumerate((-1.0, 1.0)):
        for iy, sy in enumerate((-1.0, 1.0)):
            builder.add_shape_box(
                -1,
                xform=wp.transform(
                    (sx * (0.5 * tc.top_size_x - tc.leg_inset), sy * (0.5 * tc.top_size_y - tc.leg_inset), 0.5 * leg_h),
                    wp.quat_identity(),
                ),
                hx=0.5 * tc.leg_size,
                hy=0.5 * tc.leg_size,
                hz=0.5 * leg_h,
                cfg=shape_cfg,
                color=tc.leg_color,
                label=f"table/leg_{ix}{iy}",
                custom_attributes=attrs,
            )


def _smooth_shaded(mesh: newton.Mesh, angle_deg: float) -> newton.Mesh:
    """Copy of a display mesh with per-vertex normals: smooth across shallow edges, crisp across sharp ones.

    The solver never sees these meshes (they are visual only), so this changes rendering and nothing else.
    """
    try:
        import trimesh
    except ImportError:
        return mesh
    welded = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.indices).reshape(-1, 3), process=True)
    smooth = trimesh.graph.smooth_shade(welded, angle=math.radians(angle_deg))
    return newton.Mesh(
        np.asarray(smooth.vertices, dtype=np.float32),
        np.asarray(smooth.faces, dtype=np.int32).flatten(),
        normals=np.asarray(smooth.vertex_normals, dtype=np.float32),
    )


def _add_arm(builder: newton.ModelBuilder, cfg: Config) -> None:
    """Import the WXAI MJCF with its base fixed on the table top and apply the gain overrides."""
    ac = cfg.arm
    base = wp.transform(cfg.base_position, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), ac.base_yaw))
    first_shape = builder.shape_count
    builder.add_mjcf(str(ac.mjcf), xform=base, floating=False)
    for shape in range(first_shape, builder.shape_count):
        visual = builder.shape_flags[shape] & newton.ShapeFlags.VISIBLE
        collides = builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES
        if not visual or collides:
            continue
        if ac.color is not None:
            builder.shape_color[shape] = tuple(ac.color)
        if ac.smooth_shading_angle_deg is not None and isinstance(builder.shape_source[shape], newton.Mesh):
            builder.shape_source[shape] = _smooth_shaded(builder.shape_source[shape], ac.smooth_shading_angle_deg)

    for i, name in enumerate(ac.arm_joint_names):
        dof = builder.joint_qd_start[_index(builder.joint_label, name)]
        if ac.arm_kp is not None:
            builder.joint_target_ke[dof] = float(ac.arm_kp[i])
        if ac.arm_kd is not None:
            builder.joint_target_kd[dof] = float(ac.arm_kd[i])
    dof = builder.joint_qd_start[_index(builder.joint_label, ac.left_carriage_joint)]
    builder.joint_target_ke[dof] = float(ac.gripper_kp)
    builder.joint_target_kd[dof] = float(ac.gripper_kd)

    eq_solref = builder.custom_attributes["mujoco:eq_solref"].values
    if len(eq_solref) != 1:
        raise RuntimeError(f"expected the MJCF's single carriage equality, found {len(eq_solref)} equality constraints")
    eq_solref[0] = wp.vec2(*ac.carriage_coupling_solref)


def _carriage_geometry(builder: newton.ModelBuilder, cfg: Config, side: str) -> tuple[int, float, float]:
    """Return ``(body, carriage_x, inward_sign)`` of a carriage.

    ``carriage_x`` is the carriage origin along the ee x axis; ``inward_sign`` is +1 when the
    opposite finger lies along the carriage's +y axis.
    """
    ac = cfg.arm
    joint = _index(builder.joint_label, ac.left_carriage_joint if side == "left" else ac.right_carriage_joint)
    x_p = builder.joint_X_p[joint]
    body = builder.joint_child[joint]
    return body, float(x_p[0]), -math.copysign(1.0, float(x_p[1]))


def _add_gripper(builder: newton.ModelBuilder, cfg: Config) -> tuple[list[PadHandle], float, list[int]]:
    """Replace the stock fingers by UMI fingers and add the pads.

    Returns the pads, the TCP x offset and the indices of all non-taxel gripper shapes.
    """
    fc, ac = cfg.finger, cfg.arm
    pads: list[PadHandle] = []
    finger_shapes: list[int] = []
    tcp_x = 0.0
    sensing_sides = [cfg.sensor.sensing_finger]
    if cfg.sensor.n_sensors == 2:
        sensing_sides.append("right" if cfg.sensor.sensing_finger == "left" else "left")

    for side in ("left", "right"):
        joint = _index(builder.joint_label, ac.left_carriage_joint if side == "left" else ac.right_carriage_joint)
        body, carriage_x, inward = _carriage_geometry(builder, cfg, side)
        centre_offset = abs(float(builder.joint_X_p[joint][1]))

        if fc.remove_stock_fingers:
            visuals = []
            for shape in range(builder.shape_count):
                if builder.shape_body[shape] != body:
                    continue
                if builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES:
                    # stock finger collision boxes: keep the carriage body and joint, drop the shapes
                    builder.shape_flags[shape] &= ~(
                        newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
                    )
                elif builder.shape_flags[shape] & newton.ShapeFlags.VISIBLE:
                    visuals.append(shape)
            if len(visuals) != 2:
                raise RuntimeError(
                    f"expected carriage + finger visual meshes on the {side} carriage, found {len(visuals)}"
                )
            # the MJCF lists the carriage mesh first and the stock finger mesh second
            builder.shape_flags[visuals[1]] &= ~newton.ShapeFlags.VISIBLE

        skin_y = centre_offset - 0.5 * fc.min_opening  # distance of the skin plane from the carriage origin
        rot = wp.quat_identity() if inward > 0.0 else wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi)
        finger_xform = wp.transform((fc.root_x, inward * (skin_y - cfg.pad.skin_height), 0.0), rot)

        # MJCF bodies with an <inertial> are locked; unlock so the finger and pad add their mass.
        locked = builder.body_lock_inertia[body]
        builder.body_lock_inertia[body] = False
        finger_shapes += add_finger(builder, body, finger_xform, cfg, f"umi_{side}")
        sensing = side in sensing_sides
        name = f"xela{sensing_sides.index(side)}" if sensing else "passive_pad"
        pads.append(
            add_pad(builder, body, wp.transform_multiply(finger_xform, pad_in_finger(cfg)), cfg, name, sensing=sensing)
        )
        builder.body_lock_inertia[body] = locked
        tcp_x = carriage_x + fc.root_x + fc.length - cfg.pad.centre_from_tip

    # sensor 0 first
    pads.sort(key=lambda p: (not p.sensing, p.name))
    finger_shapes += [pad.plate_shape for pad in pads]
    return pads, tcp_x, finger_shapes


def _add_peg(builder: newton.ModelBuilder, cfg: Config, position: tuple[float, float, float]) -> int:
    pc = cfg.parts
    hx, hy, hz = (0.5 * s for s in pc.peg_size)
    body = builder.add_body(
        xform=wp.transform(position, wp.quat_identity()),
        mass=pc.peg_mass,
        inertia=_box_inertia(pc.peg_mass, hx, hy, hz),
        lock_inertia=True,
        label="peg",
    )
    builder.add_shape_box(
        body,
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=_shape_cfg(cfg, cfg.contact.mu_part),
        color=pc.peg_color,
        label="peg/box",
        custom_attributes=material_attributes(cfg.contact.part_solref, cfg.contact.part_solimp, cfg.contact.condim),
    )
    return body


def _add_hex(builder: newton.ModelBuilder, cfg: Config, position: tuple[float, float, float], yaw: float = 0.0) -> int:
    """Hexagonal prism as the union of three boxes rotated by 60 degrees (A6, optional part)."""
    pc = cfg.parts
    flat = pc.hex_across_flats
    side = flat / math.sqrt(3.0)
    hz = 0.5 * pc.hex_height
    # inertia of a regular hexagonal prism about its axis and about a transverse axis
    i_axis = pc.hex_mass * 5.0 / 12.0 * side * side
    i_trans = pc.hex_mass * (5.0 / 24.0 * side * side + pc.hex_height * pc.hex_height / 12.0)
    body = builder.add_body(
        xform=wp.transform(position, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)),
        mass=pc.hex_mass,
        inertia=wp.mat33(i_trans, 0.0, 0.0, 0.0, i_trans, 0.0, 0.0, 0.0, i_axis),
        lock_inertia=True,
        label="hex",
    )
    for i in range(3):
        builder.add_shape_box(
            body,
            xform=wp.transform((0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), i * math.pi / 3.0)),
            hx=0.5 * side,
            hy=0.5 * flat,
            hz=hz,
            cfg=_shape_cfg(cfg, cfg.contact.mu_part),
            color=pc.hex_color,
            label=f"hex/box_{i}",
            custom_attributes=material_attributes(cfg.contact.part_solref, cfg.contact.part_solimp, cfg.contact.condim),
        )
    return body


def _add_fixture(
    builder: newton.ModelBuilder, cfg: Config, centre_xy: tuple[float, float]
) -> tuple[float, float, float]:
    """Static fixture with a square hole made of four boxes; returns the hole centre at the top surface."""
    pc = cfg.parts
    hole, outer, height = pc.hole_size, pc.fixture_outer, pc.fixture_height
    wall = 0.5 * (outer - hole)
    z = cfg.table.height + 0.5 * height
    shape_cfg = _shape_cfg(cfg, cfg.contact.mu_part)
    attrs = material_attributes(cfg.contact.part_solref, cfg.contact.part_solimp, cfg.contact.condim)
    walls = {
        "xp": ((0.5 * (hole + wall), 0.0), (0.5 * wall, 0.5 * outer)),
        "xn": ((-0.5 * (hole + wall), 0.0), (0.5 * wall, 0.5 * outer)),
        "yp": ((0.0, 0.5 * (hole + wall)), (0.5 * hole, 0.5 * wall)),
        "yn": ((0.0, -0.5 * (hole + wall)), (0.5 * hole, 0.5 * wall)),
    }
    for name, (offset, half) in walls.items():
        builder.add_shape_box(
            -1,
            xform=wp.transform((centre_xy[0] + offset[0], centre_xy[1] + offset[1], z), wp.quat_identity()),
            hx=half[0],
            hy=half[1],
            hz=0.5 * height,
            cfg=shape_cfg,
            color=pc.fixture_color,
            label=f"fixture/{name}",
            custom_attributes=attrs,
        )
    return (centre_xy[0], centre_xy[1], cfg.table.height + height)


def new_builder(cfg: Config) -> newton.ModelBuilder:
    """Builder with the MuJoCo custom attributes registered and a small contact gap."""
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.rigid_gap = cfg.contact.contact_gap
    return builder


def resolve_device(cfg: Config) -> wp.context.Device:
    """Warp device of the configuration (CUDA when available unless ``cfg.device`` says otherwise)."""
    return wp.get_device(cfg.device) if cfg.device else wp.get_preferred_device()


def build_scene(cfg: Config, part: str = "peg", with_fixture: bool = True, hex_yaw: float = 0.0) -> Scene:
    """Build the full work cell.

    Args:
        cfg: Package configuration.
        part: ``"peg"``, ``"hex"`` or ``"none"``: the part placed at the pick position.
        with_fixture: Whether to add the fixture.
        hex_yaw: Yaw of the hex prism [rad] (0 presents two flats to the fingers, pi/6 two corners).
    """
    cfg.validate()
    builder = new_builder(cfg)
    _add_table(builder, cfg)
    _add_arm(builder, cfg)
    pads, tcp_x, finger_shapes = _add_gripper(builder, cfg)

    base = cfg.base_position
    pc = cfg.parts
    peg_body = hex_body = -1
    part_width = part_height = 0.0
    start = (base[0] + pc.peg_xy[0], base[1] + pc.peg_xy[1], cfg.table.height + 0.5 * pc.peg_size[2])
    if part == "peg":
        peg_body = _add_peg(builder, cfg, start)
        part_width, part_height = pc.peg_size[1], pc.peg_size[2]
    elif part == "hex":
        start = (start[0], start[1], cfg.table.height + 0.5 * pc.hex_height)
        hex_body = _add_hex(builder, cfg, start, hex_yaw)
        # extent of the yawed hexagon along the closing axis (world y): its vertices sit at yaw + k * 60 deg
        radius = pc.hex_across_flats / math.sqrt(3.0)
        part_width = 2.0 * radius * max(abs(math.sin(hex_yaw + k * math.pi / 3.0)) for k in range(3))
        part_height = pc.hex_height
    elif part != "none":
        raise ValueError(f"unknown part {part!r}")
    hole_centre = (0.0, 0.0, 0.0)
    if with_fixture:
        hole_centre = _add_fixture(builder, cfg, (base[0] + pc.fixture_xy[0], base[1] + pc.fixture_xy[1]))
    builder.add_ground_plane(cfg=_shape_cfg(cfg, cfg.table.mu), color=cfg.table.floor_color, label="floor")

    ac = cfg.arm
    arm_joints = [_index(builder.joint_label, n) for n in ac.arm_joint_names]
    left_joint = _index(builder.joint_label, ac.left_carriage_joint)
    right_joint = _index(builder.joint_label, ac.right_carriage_joint)
    scene = Scene(
        cfg=cfg,
        model=None,
        kind="full",
        pads=pads,
        finger_shapes=finger_shapes,
        arm_q=[builder.joint_q_start[j] for j in arm_joints],
        arm_qd=[builder.joint_qd_start[j] for j in arm_joints],
        left_q=builder.joint_q_start[left_joint],
        right_q=builder.joint_q_start[right_joint],
        ee_body=_index(builder.body_label, ac.ee_body),
        left_body=_index(builder.body_label, ac.left_carriage_body),
        right_body=_index(builder.body_label, ac.right_carriage_body),
        tcp_offset=(tcp_x, 0.0, 0.0),
        peg_body=peg_body,
        hex_body=hex_body,
        part_body=peg_body if part == "peg" else hex_body,
        part_width=part_width,
        part_height=part_height,
        hole_centre=hole_centre,
        peg_start=start,
    )
    # start pose: IK seed, gripper open
    for q_index, value in zip(scene.arm_q, ac.seed_q, strict=True):
        builder.joint_q[q_index] = float(value)
    builder.joint_q[scene.left_q] = builder.joint_q[scene.right_q] = scene.opening_to_q(cfg.gripper.open_width)

    scene.model = builder.finalize(device=resolve_device(cfg))
    return scene


def build_ik_model(cfg: Config) -> tuple[newton.Model, int, list[int]]:
    """Arm-only model for inverse kinematics. Returns ``(model, ee_body, arm_q)``."""
    builder = new_builder(cfg)
    _add_arm(builder, cfg)
    arm_q = [builder.joint_q_start[_index(builder.joint_label, n)] for n in cfg.arm.arm_joint_names]
    ee_body = _index(builder.body_label, cfg.arm.ee_body)
    return builder.finalize(device=resolve_device(cfg)), ee_body, arm_q


BENCH_HEIGHT = 0.10
"""Height of the bench pad's skin surface above the world origin [m]."""

FINGER_UP_ROT = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * math.pi)
"""Finger frame orientation on the bench: finger along world +x, inner face (+y_F) up."""


def bench_sensor_rotation(cfg: Config) -> np.ndarray:
    """``R_ws`` of the bench pad: columns are the sensor axes in world coordinates."""
    q = wp.transform_multiply(wp.transform((0.0, 0.0, 0.0), FINGER_UP_ROT), pad_in_finger(cfg))
    return quat_to_matrix(np.array(q)[3:7])


def build_bench(
    cfg: Config,
    probe: str = "box",
    box_half: tuple[float, float, float] = (0.015, 0.015, 0.010),
    box_weight: float = 5.0,
    box_yaw: float = 0.05,
    sphere_radius: float = 0.0015,
    sphere_travel: float = 0.001,
    sphere_mass: float = 1.0,
) -> Scene:
    """Build the bare-fingertip bench: one finger fixed in the world, pad facing up.

    Args:
        cfg: Package configuration (``n_sensors`` is forced to 1 for the bench).
        probe: ``"box"`` -- a free flat box resting on the pad (T3, T5);
            ``"spheres"`` -- one small sphere on a vertical slide above every taxel centre (T4);
            ``"none"`` -- pad only.
        box_half: Half extents of the box [m].
        box_weight: Weight of the box [N].
        box_yaw: Yaw of the box about the pad normal [rad]. A small non-zero value avoids the
            exactly symmetric placement for which MuJoCo Warp's box-box routine returns a single
            contact on some taxels (see ``notes/boxbox_symmetric_tie.md``).
        sphere_radius: Radius of the poke spheres [m] (a 3 mm sphere).
        sphere_travel: Upward travel of each poke sphere above the skin [m].
        sphere_mass: Mass of each poke probe [kg]. MuJoCo's contact softness scales with the inverse
            mass behind a contact, so a feather-light probe would sink through the 1 mm taxel; 1 kg
            stands for the finger or fixture that presses a real probe.
    """
    cfg.validate()
    if cfg.sensor.n_sensors != 1:
        raise ValueError("the bench scene has a single pad; use n_sensors = 1")
    builder = new_builder(cfg)
    gravity = abs(float(builder.gravity[2])) if hasattr(builder.gravity, "__len__") else abs(float(builder.gravity))

    # finger frame placed so that the pad centre sits at (0, 0, BENCH_HEIGHT) with the skin facing +z
    pad_f = pad_in_finger(cfg)
    origin = wp.transform_point(wp.transform((0.0, 0.0, 0.0), FINGER_UP_ROT), wp.vec3(*[float(v) for v in pad_f.p]))
    finger_xform = wp.transform((-origin[0], -origin[1], BENCH_HEIGHT - origin[2]), FINGER_UP_ROT)
    add_finger(builder, -1, finger_xform, cfg, "umi_bench")
    pad = add_pad(builder, -1, wp.transform_multiply(finger_xform, pad_f), cfg, "xela0", sensing=True)

    scene = Scene(cfg=cfg, model=None, kind="bench", pads=[pad], pad_centre=(0.0, 0.0, BENCH_HEIGHT))
    part_attrs = material_attributes(cfg.contact.part_solref, cfg.contact.part_solimp, cfg.contact.condim)
    if probe == "box":
        mass = box_weight / gravity
        scene.probe_body = builder.add_body(
            xform=wp.transform(
                (0.0, 0.0, BENCH_HEIGHT + box_half[2] + 1.0e-4),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), box_yaw),
            ),
            mass=mass,
            inertia=_box_inertia(mass, *box_half),
            lock_inertia=True,
            label="press_box",
        )
        scene.probe_shape = builder.add_shape_box(
            scene.probe_body,
            hx=box_half[0],
            hy=box_half[1],
            hz=box_half[2],
            cfg=_shape_cfg(cfg, cfg.contact.mu_part),
            color=cfg.parts.peg_color,
            label="press_box/box",
            custom_attributes=part_attrs,
        )
    elif probe == "spheres":
        r_ws = bench_sensor_rotation(cfg)
        centres = cfg.pad.taxel_centres
        for row in range(4):
            for col in range(4):
                p = r_ws @ np.array([centres[col], centres[row], 0.0])
                link = builder.add_link(
                    mass=sphere_mass,
                    inertia=wp.mat33(np.eye(3) * 1.0e-5),
                    lock_inertia=True,
                    label=f"probe_{row}_{col}",
                )
                joint = builder.add_joint_prismatic(
                    -1,
                    link,
                    parent_xform=wp.transform(
                        (float(p[0]), float(p[1]), BENCH_HEIGHT + sphere_radius), wp.quat_identity()
                    ),
                    axis=newton.Axis.Z,
                    limit_lower=-0.5 * sphere_radius,
                    limit_upper=sphere_travel,
                    actuator_mode=newton.JointTargetMode.NONE,
                    label=f"probe_{row}_{col}/slide",
                )
                builder.add_articulation([joint], label=f"probe_{row}_{col}")
                builder.add_shape_sphere(
                    link,
                    radius=sphere_radius,
                    cfg=_shape_cfg(cfg, cfg.contact.mu_part),
                    color=cfg.parts.peg_color,
                    label=f"probe_{row}_{col}/sphere",
                    custom_attributes=part_attrs,
                )
                dof = builder.joint_qd_start[joint]
                builder.joint_q[builder.joint_q_start[joint]] = sphere_travel
                scene.probe_joint_qd.append(dof)
        scene.probe_weight = sphere_mass * gravity
    elif probe != "none":
        raise ValueError(f"unknown probe {probe!r}")

    scene.model = builder.finalize(device=resolve_device(cfg))
    return scene
