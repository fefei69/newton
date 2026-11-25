# SPDX-License-Identifier: Apache-2.0
"""Minimal repro: box-box contacts drop to one point when two boxes are placed exactly symmetrically.

Scene: a 4 x 4 grid of small static boxes ("taxels", 4.5 mm faces, 4.7 mm pitch) and one
free 30 x 30 x 20 mm box of 5 N resting on them, MuJoCo contacts (SolverMuJoCo default).

Expected: every taxel-box pair gets 4 contact points and carries 5 N / 16 = 0.3125 N.

Observed with the box centred exactly over the grid and exactly axis-aligned
(newton 1.9.0.dev0 @ f8419b29, mujoco-warp 4.0.1, warp-lang 1.20.0.dev20261117, CPU):
the taxels whose centre offset from the box centre has |dx| == |dy| get a single contact
point that carries no force; the other eight taxels carry 0.625 N each.
A 1 um offset or a 1 mrad yaw of the box restores 4 contacts on every taxel.

Run:  python xela_umi_sim/notes/repro_boxbox_symmetric_tie.py
"""

import numpy as np
import warp as wp

import newton
from newton.sensors import SensorContact

wp.config.quiet = True
PITCH, HALF_FACE, HALF_THICK, TOP = 4.7e-3, 2.25e-3, 0.5e-3, 0.10


def run(title: str, offset=(0.0, 0.0), yaw: float = 0.0) -> None:
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.rigid_gap = 1.0e-3
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0)
    centres = [(i - 1.5) * PITCH for i in range(4)]
    for row, y in enumerate(centres):
        for col, x in enumerate(centres):
            builder.add_shape_box(
                -1,
                xform=wp.transform((x, y, TOP - HALF_THICK), wp.quat_identity()),
                hx=HALF_FACE,
                hy=HALF_FACE,
                hz=HALF_THICK,
                cfg=cfg,
                label=f"taxel_{row}_{col}",
            )
    mass, half = 5.0 / 9.81, (0.015, 0.015, 0.010)
    inertia = wp.mat33(
        np.diag(
            [
                mass / 3 * (half[1] ** 2 + half[2] ** 2),
                mass / 3 * (half[0] ** 2 + half[2] ** 2),
                mass / 3 * (half[0] ** 2 + half[1] ** 2),
            ]
        )
    )
    body = builder.add_body(
        xform=wp.transform(
            (offset[0], offset[1], TOP + half[2] + 1.0e-4), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
        ),
        mass=mass,
        inertia=inertia,
        lock_inertia=True,
    )
    builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=cfg, label="box")
    model = builder.finalize()

    solver = newton.solvers.SolverMuJoCo(model, cone="elliptic", njmax=1500, nconmax=500)
    sensor = SensorContact(model, sensing_shapes="taxel_*")
    contacts = newton.CollisionPipeline(
        model, rigid_contact_max=solver.get_max_contact_count(), soft_contact_max=0
    ).contacts()
    observables = solver.observables(kinds=sensor.solver_observable_kinds, contacts=contacts)
    state_0, state_1, control = model.state(), model.state(), model.control()
    for _ in range(1000):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, 1.0e-3, observables=observables)
        state_0, state_1 = state_1, state_0
    sensor.update(state_0, contacts, observables=observables)

    n = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:n]
    shape1 = contacts.rigid_contact_shape1.numpy()[:n]
    count = np.zeros(16, dtype=int)
    for a, b in zip(shape0, shape1, strict=True):
        taxel = min(a, b)
        if taxel < 16:
            count[taxel] += 1
    print(f"--- {title}")
    print("contacts per taxel:\n", count.reshape(4, 4))
    print("normal force per taxel [N]:\n", np.round(-sensor.total_force.numpy()[:, 2].reshape(4, 4), 4))


if __name__ == "__main__":
    run("box exactly centred and aligned (degenerate)")
    run("box offset by 1 um", offset=(1.0e-6, 0.0))
    run("box yawed by 1 mrad", yaw=1.0e-3)
