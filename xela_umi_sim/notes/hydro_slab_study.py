# SPDX-License-Identifier: Apache-2.0
"""Hydroelastic pad as one continuous skin slab, read out by binning contact forces into the 4 x 4 cells.

Part of the contact study in ``contact_models.md``. Needs CUDA. Run from the repository root:

    python xela_umi_sim/notes/hydro_slab_study.py reduce=False ncon=6000 res=32 torque=0.01 push=2.0
    python xela_umi_sim/notes/hydro_slab_study.py reduce=False ncon=6000 res=32 half_x=0.00705

``reduce=False`` keeps every triangle of the contact surface as a contact, which is what makes the
binned readings follow the covered area. ``half_x=0.00705`` puts the box edges through the middle
of the two outer cell columns.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import newton
from newton.geometry import HydroelasticSDF
from xela_umi_sim.config import default_config
from xela_umi_sim.scene import new_builder
from xela_umi_sim.xela_pad import contact_attributes, contact_shape_cfg

HEIGHT = 0.10
WEIGHT = 5.0
GRAVITY = 9.81


def main(argv: list[str]) -> int:
    p = {
        "kh": 1.0e8,  # skin pressure per metre of depth [N/m^3]
        "imp": 0.5,  # MuJoCo impedance
        "thick": 0.003,  # slab thickness [m]
        "res": 64,  # distance-field cells along the longest edge
        "half_x": 0.015,  # box half width along x [m]
        "torque": 0.0,  # torque about y applied after the press [N*m]
        "push": 0.0,  # push along x applied last [N]
        "load": 1.0,  # time over which the box's weight is released [s]
        "hold": 1.5,  # settling time after that [s]
        "reduce": True,  # reduce the patch to representative contacts
        "ncon": 1500,  # contact buffer size
        "tag": "slab",
    }
    for item in argv:
        key, value = item.split("=", 1)
        p[key] = value if key == "tag" else ast.literal_eval(value)

    wp.config.quiet = True
    cfg = default_config()
    cfg.device = "cuda:0"
    con = cfg.contact
    con.model = "hydroelastic"
    con.skin_kh, con.force_impedance, con.sdf_max_resolution = p["kh"], p["imp"], p["res"]
    pitch = cfg.pad.taxel_pitch
    half = (p["half_x"], 0.015, 0.010)

    builder = new_builder(cfg)
    slab = builder.add_shape_box(
        -1,
        xform=wp.transform((0.0, 0.0, HEIGHT - 0.5 * p["thick"]), wp.quat_identity()),
        hx=2 * pitch,
        hy=2 * pitch,
        hz=0.5 * p["thick"],
        cfg=contact_shape_cfg(cfg, "skin", con.mu_skin),
        custom_attributes=contact_attributes(cfg, "skin"),
        label="slab",
    )
    mass = WEIGHT / GRAVITY
    inertia = np.diag(
        [
            mass / 3 * (half[1] ** 2 + half[2] ** 2),
            mass / 3 * (half[0] ** 2 + half[2] ** 2),
            mass / 3 * (half[0] ** 2 + half[1] ** 2),
        ]
    )
    body = builder.add_body(
        xform=wp.transform((0.0, 0.0, HEIGHT + half[2] + 1.0e-4), wp.quat_identity()),
        mass=mass,
        inertia=wp.mat33(*inertia.flatten().tolist()),
        lock_inertia=True,
        label="box",
    )
    builder.add_shape_box(
        body,
        hx=half[0],
        hy=half[1],
        hz=half[2],
        cfg=contact_shape_cfg(cfg, "part", con.mu_part),
        custom_attributes=contact_attributes(cfg, "part"),
        label="box/box",
    )
    model = builder.finalize(device=cfg.device)
    pipeline = newton.CollisionPipeline(
        model,
        soft_contact_max=0,
        reduce_contacts=True,
        broad_phase="explicit",
        rigid_contact_max=int(p["ncon"]),
        sdf_hydroelastic_config=HydroelasticSDF.Config(
            reduce_contacts=bool(p["reduce"]), anchor_contact=bool(p["reduce"])
        ),
    )
    solver = newton.solvers.SolverMuJoCo(
        model,
        solver=con.solver,
        integrator=con.integrator,
        cone=con.cone,
        impratio=con.impratio,
        iterations=con.iterations,
        ls_iterations=con.ls_iterations,
        njmax=4 * int(p["ncon"]),
        nconmax=int(p["ncon"]),
        use_mujoco_contacts=False,
    )
    contacts = pipeline.contacts()
    observables = solver.observables(
        kinds=frozenset({newton.solvers.SolverBase.ObservableKind.CONTACT_F}), contacts=contacts
    )
    states = [model.state(), model.state()]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    control = model.control()
    body_f = np.zeros((model.body_count, 6), dtype=np.float32)

    def step(force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0)) -> None:
        states[0].clear_forces()
        body_f[body, :3], body_f[body, 3:] = force, torque
        states[0].body_f.assign(body_f)
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], control, contacts, con.dt, observables=observables)
        states.reverse()

    def read() -> tuple[int, np.ndarray]:
        """Contact count and the force on the slab per cell, ``(4, 4, 3)`` [N], world frame."""
        n = int(contacts.rigid_contact_count.numpy()[0])
        first = (contacts.rigid_contact_shape0.numpy()[:n] == slab)[:, None]
        force = observables.contact_f.numpy()[:n, :3].astype(np.float64)
        on_slab = np.where(first, force, -force)
        point = np.where(first, contacts.rigid_contact_point0.numpy()[:n], contacts.rigid_contact_point1.numpy()[:n])
        cells = np.zeros((4, 4, 3))
        ix = np.clip(np.floor(point[:, 0] / pitch + 2).astype(int), 0, 3)
        iy = np.clip(np.floor(point[:, 1] / pitch + 2).astype(int), 0, 3)
        np.add.at(cells, (iy, ix), on_slab)
        return n, cells

    dt = con.dt
    steps = round(p["load"] / dt)
    for i in range(steps):  # lower the box gently: carry its weight at first, then release it
        step(force=(0.0, 0.0, WEIGHT * (1.0 - (i + 1) / steps)))
    for _ in range(round(p["hold"] / dt)):
        step()
    trace = []
    for _ in range(200):
        step()
        trace.append(-read()[1][:, :, 2].sum())
    n, cells = read()
    z = -cells[:, :, 2]
    q = states[0].body_q.numpy()[body]
    sink = 1e3 * (HEIGHT - (q[2] - half[2]))
    columns = z.mean(axis=0)
    ratio = 0.5 * (columns[0] + columns[3]) / max(0.5 * (columns[1] + columns[2]), 1e-9)
    print(
        f"[{p['tag']}] kh={p['kh']:.1e} imp={p['imp']} half_x={1e3 * p['half_x']:.2f} mm | sum z {z.sum():.4f} "
        f"std {np.std(trace):.1e} sink {sink:.3f} mm contacts {n} | cell z {z.min():.3f}..{z.max():.3f} | "
        f"column means {np.round(columns, 3).tolist()} outer/inner {ratio:.3f}"
    )
    if p["torque"]:
        steps = round(0.3 / dt)
        for i in range(steps):
            step(torque=(0.0, p["torque"] * (i + 1) / steps, 0.0))
        for _ in range(round(0.7 / dt)):
            step(torque=(0.0, p["torque"], 0.0))
        z = -read()[1][:, :, 2]
        x = (np.arange(4) - 1.5) * pitch
        slope = np.polyfit(np.tile(x, 4), z.flatten(), 1)[0]
        expected = p["torque"] / (4 * (x**2).sum())
        print(
            f"[{p['tag']}] tilt: sum z {z.sum():.4f} column means {np.round(z.mean(axis=0), 3).tolist()} "
            f"slope / linear-pressure slope {slope / expected:.3f}"
        )
    if p["push"]:
        lever = states[0].body_q.numpy()[body][2] - HEIGHT
        steps = round(0.3 / dt)
        for i in range(steps):
            s = (i + 1) / steps
            step(force=(p["push"] * s, 0.0, 0.0), torque=(0.0, -lever * p["push"] * s, 0.0))
        start = states[0].body_q.numpy()[body][:3].copy()
        for _ in range(round(1.0 / dt)):
            step(force=(p["push"], 0.0, 0.0), torque=(0.0, -lever * p["push"], 0.0))
        cells = read()[1]
        creep = 1e3 * np.linalg.norm(states[0].body_q.numpy()[body][:3] - start)
        print(
            f"[{p['tag']}] push {p['push']} N: shear {-cells[:, :, 0].sum():+.4f} cross {abs(cells[:, :, 1].sum()):.4f} "
            f"sum z {-cells[:, :, 2].sum():.4f} creep {creep:.4f} mm/s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
