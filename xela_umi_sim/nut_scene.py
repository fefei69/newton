# SPDX-License-Identifier: Apache-2.0
"""Scene of the nut-threading task: arm, gripper, a pick stand, a fixed bolt with a collar, and the nut.

The nut is one body with two kinds of collision shapes:

* three boxes forming a solid hexagonal prism, which is what the pads grip and what rests on the stand;
* the thread mesh (a hollow nut with its internal thread), which touches only the bolt and the collar.

The shape-pair filter below enforces that split. Without it the solid prism would collide with the bolt
that passes through it, and the pads would touch the nut twice with two different materials.

Thread geometry comes from NVIDIA's Factory nut/bolt meshes (IsaacGymEnvs, BSD 3-Clause), downloaded at
run time like Newton's ``nut_bolt_sdf`` example. Mesh distance fields need CUDA; ``cfg.nut.thread = "none"``
builds a solid nut on a plain post instead, for developing the motion on the CPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp

import newton

from .config import Config
from .scene import (
    Scene,
    _add_arm,
    _add_gripper,
    _add_table,
    _index,
    _shape_cfg,
    new_builder,
    resolve_device,
)
from .xela_pad import contact_attributes

FACTORY_REPO = "https://github.com/isaac-sim/IsaacGymEnvs.git"
FACTORY_FOLDER = "assets/factory/mesh/factory_nut_bolt"


@dataclass
class NutScene(Scene):
    """Scene of the nut task: the :class:`Scene` fields plus where the stand, bolt and seat are."""

    nut_body: int = -1
    thread_shape: int = -1
    flat_shapes: list[int] = field(default_factory=list)
    bolt_shapes: list[int] = field(default_factory=list)
    """Bolt and collar shapes: the only shapes the thread mesh may touch."""
    nut_start: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """World position of the nut's centre on the stand."""
    bolt_axis: tuple[float, float] = (0.0, 0.0)
    bolt_top_z: float = 0.0
    """World height of the bolt's upper end."""
    seat_z: float = 0.0
    """World height of the collar's top face, where the nut goes tight."""


def _asset_dir(cfg: Config) -> Path:
    if cfg.nut.asset_dir:
        return Path(cfg.nut.asset_dir)
    import newton.examples  # noqa: PLC0415

    return Path(newton.examples.download_external_git_folder(FACTORY_REPO, FACTORY_FOLDER))


def _load_thread_mesh(cfg: Config, name: str) -> tuple[newton.Mesh, np.ndarray]:
    """Load a Factory mesh and build its distance field. Returns the mesh and its vertices [m]."""
    import trimesh

    nc = cfg.nut
    data = trimesh.load(str(_asset_dir(cfg) / name), force="mesh")
    vertices = np.array(data.vertices, dtype=np.float32)
    mesh = newton.Mesh(vertices, np.array(data.faces.flatten(), dtype=np.int32))
    mesh.build_sdf(
        max_resolution=nc.sdf_resolution,
        narrow_band_range=(-nc.sdf_band, nc.sdf_band),
        margin=nc.thread_gap,
        cache_dir=nc.sdf_cache_dir,
    )
    return mesh, vertices


def _thread_cfg(cfg: Config) -> newton.ModelBuilder.ShapeConfig:
    """Material of the thread surfaces: stiff, with the thread's own friction (as in Newton's example)."""
    nc = cfg.nut
    return newton.ModelBuilder.ShapeConfig(
        margin=0.0,
        mu=nc.thread_mu,
        ke=nc.thread_ke,
        kd=nc.thread_kd,
        gap=nc.thread_gap,
        density=0.0,
        mu_torsional=0.0,
        mu_rolling=0.0,
    )


def build_nut_scene(cfg: Config) -> NutScene:
    """Build the work cell of the nut-threading task.

    Args:
        cfg: Package configuration. ``cfg.contact.model`` must be ``"newton"``.
    """
    cfg.validate()
    nc = cfg.nut
    if cfg.contact.model != "newton":
        raise ValueError('the nut task needs contact.model = "newton" (threads use Newton\'s collision pipeline)')
    if nc.thread not in ("mesh", "none"):
        raise ValueError(f"unknown thread mode {nc.thread!r}")
    builder = new_builder(cfg)
    _add_table(builder, cfg)
    _add_arm(builder, cfg)
    pads, tcp_x, finger_shapes = _add_gripper(builder, cfg)
    gripper_and_world_shapes = builder.shape_count  # everything added so far

    base = cfg.base_position
    table_z = cfg.table.height
    rigid = _shape_cfg(cfg, cfg.contact.mu_part, kind="part")
    rigid_attrs = contact_attributes(cfg, "part")

    # pick stand
    sx, sy, sz = nc.stand_size
    stand_xy = (base[0] + nc.stand_xy[0], base[1] + nc.stand_xy[1])
    builder.add_shape_box(
        -1,
        xform=wp.transform((stand_xy[0], stand_xy[1], table_z + 0.5 * sz), wp.quat_identity()),
        hx=0.5 * sx,
        hy=0.5 * sy,
        hz=0.5 * sz,
        cfg=rigid,
        color=cfg.table.leg_color,
        label="stand",
        custom_attributes=rigid_attrs,
    )

    # bolt and collar
    bolt_xy = (base[0] + nc.bolt_xy[0], base[1] + nc.bolt_xy[1])
    bolt_shapes: list[int] = []
    thread_cfg = _thread_cfg(cfg)
    nut_mesh = None
    mesh_centre_z = 0.0
    if nc.thread == "mesh":
        bolt_mesh, _ = _load_thread_mesh(cfg, f"factory_bolt_{nc.size}.obj")
        nut_mesh, nut_vertices = _load_thread_mesh(cfg, f"factory_nut_{nc.size}_subdiv_3x.obj")
        mesh_centre_z = 0.5 * float(nut_vertices[:, 2].min() + nut_vertices[:, 2].max())
        bolt_shapes.append(
            builder.add_shape_mesh(
                -1,
                xform=wp.transform((bolt_xy[0], bolt_xy[1], table_z), wp.quat_identity()),
                mesh=bolt_mesh,
                cfg=thread_cfg,
                color=nc.bolt_color,
                label="bolt",
            )
        )
        collar_top = nc.seat_height
    else:
        # plain post: the solid stand-in nut simply rests on its top face at the seat height
        bolt_shapes.append(
            builder.add_shape_box(
                -1,
                xform=wp.transform((bolt_xy[0], bolt_xy[1], table_z + 0.5 * nc.seat_height), wp.quat_identity()),
                hx=nc.bolt_radius,
                hy=nc.bolt_radius,
                hz=0.5 * nc.seat_height,
                cfg=rigid,
                color=nc.bolt_color,
                label="bolt",
                custom_attributes=rigid_attrs,
            )
        )
        collar_top = nc.seat_height - 0.004  # below the post's top, so it is only there to be seen
    inner, wall = nc.collar_inner, nc.collar_wall
    centre = inner + 0.5 * wall
    zc = table_z + 0.5 * (nc.bolt_head + collar_top)
    hz = 0.5 * (collar_top - nc.bolt_head)
    for i, (ox, oy, hx, hy) in enumerate(
        ((centre, 0.0, 0.5 * wall, inner + wall), (-centre, 0.0, 0.5 * wall, inner + wall),
         (0.0, centre, inner, 0.5 * wall), (0.0, -centre, inner, 0.5 * wall))
    ):  # fmt: skip
        bolt_shapes.append(
            builder.add_shape_box(
                -1,
                xform=wp.transform((bolt_xy[0] + ox, bolt_xy[1] + oy, zc), wp.quat_identity()),
                hx=hx,
                hy=hy,
                hz=hz,
                cfg=thread_cfg if nc.thread == "mesh" else rigid,
                color=nc.collar_color,
                label=f"collar_{i}",
                custom_attributes=None if nc.thread == "mesh" else rigid_attrs,
            )
        )

    # nut: on the stand, turned so that two flats face the fingers (the gripper closes along world y)
    r_flat = 0.5 * nc.nut_across_flats
    r_in = nc.bolt_radius
    h = nc.nut_height
    mass = nc.nut_mass
    izz = 0.5 * mass * (r_flat**2 + r_in**2)
    ixx = mass * (3.0 * (r_flat**2 + r_in**2) + h**2) / 12.0
    nut_start = (stand_xy[0], stand_xy[1], table_z + sz + 0.5 * h)
    nut_body = builder.add_body(
        xform=wp.transform(nut_start, wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.5 * math.pi)),
        mass=mass,
        inertia=wp.mat33(ixx, 0.0, 0.0, 0.0, ixx, 0.0, 0.0, 0.0, izz),
        lock_inertia=True,
        label="nut",
    )
    side = 2.0 * r_flat / math.sqrt(3.0)
    # the thread mesh is the nut that is drawn; the solid prism is drawn only when there is no mesh
    flat_cfg = replace_visibility(rigid, nut_mesh is None)
    flat_shapes = [
        builder.add_shape_box(
            nut_body,
            xform=wp.transform((0.0, 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), i * math.pi / 3.0)),
            hx=r_flat,
            hy=0.5 * side,
            hz=0.5 * h,
            cfg=flat_cfg,
            color=nc.nut_color,
            label=f"nut/flat_{i}",
            custom_attributes=rigid_attrs,
        )
        for i in range(3)
    ]
    thread_shape = -1
    if nut_mesh is not None:
        thread_shape = builder.add_shape_mesh(
            nut_body,
            xform=wp.transform((0.0, 0.0, -mesh_centre_z), wp.quat_identity()),
            mesh=nut_mesh,
            cfg=thread_cfg,
            color=nc.nut_color,
            label="nut/thread",
        )
        # the thread mesh touches the bolt and the collar and nothing else
        for other in range(builder.shape_count):
            if other != thread_shape and other not in bolt_shapes and builder.shape_body[other] != nut_body:
                builder.add_shape_collision_filter_pair(thread_shape, other)
        # the solid prism must not touch the bolt that passes through it, nor the collar
        for flat in flat_shapes:
            for other in bolt_shapes:
                builder.add_shape_collision_filter_pair(flat, other)
    assert gripper_and_world_shapes <= builder.shape_count

    builder.add_ground_plane(cfg=_shape_cfg(cfg, cfg.table.mu), color=cfg.table.floor_color, label="floor")
    if thread_shape >= 0:
        builder.add_shape_collision_filter_pair(thread_shape, builder.shape_count - 1)

    ac = cfg.arm
    arm_joints = [_index(builder.joint_label, n) for n in ac.arm_joint_names]
    left_joint = _index(builder.joint_label, ac.left_carriage_joint)
    right_joint = _index(builder.joint_label, ac.right_carriage_joint)
    scene = NutScene(
        cfg=cfg,
        model=None,
        kind="nut",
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
        part_body=nut_body,
        part_width=nc.nut_across_flats,
        part_height=h,
        peg_start=nut_start,
        nut_body=nut_body,
        thread_shape=thread_shape,
        flat_shapes=flat_shapes,
        bolt_shapes=bolt_shapes,
        nut_start=nut_start,
        bolt_axis=bolt_xy,
        bolt_top_z=table_z + (nc.bolt_top if nc.thread == "mesh" else nc.seat_height),
        seat_z=table_z + nc.seat_height,
    )
    for q_index, value in zip(scene.arm_q, ac.seed_q, strict=True):
        builder.joint_q[q_index] = float(value)
    builder.joint_q[scene.left_q] = builder.joint_q[scene.right_q] = scene.opening_to_q(cfg.gripper.open_width)
    scene.model = builder.finalize(device=resolve_device(cfg))
    return scene


def replace_visibility(shape_cfg: newton.ModelBuilder.ShapeConfig, visible: bool) -> newton.ModelBuilder.ShapeConfig:
    """Copy of a shape configuration with another visibility."""
    from copy import copy  # noqa: PLC0415

    out = copy(shape_cfg)
    out.is_visible = visible
    return out
