# SPDX-License-Identifier: Apache-2.0
"""Simulation harness shared by the demo and the tests: solver, contacts, tactile sampling.

Structure follows the Newton examples (builder -> model -> solver -> loop). Contact forces
come from the solver-observables API (``CONTACT_F``); ``solver.update_contacts()`` force
export is deprecated in this Newton version.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import warp as wp

import newton

from .scene import Scene
from .xela_pad import XelaReadout


class Sim:
    """One world stepped at ``cfg.contact.dt`` with tactile samples on a fixed sim-time grid.

    Args:
        scene: Scene from :func:`xela_umi_sim.scene.build_scene` or ``build_bench``.
        save_to_mjcf: Optional path; the MuJoCo model that SolverMuJoCo builds is dumped there.
    """

    def __init__(self, scene: Scene, save_to_mjcf: str | None = None):
        self.scene = scene
        self.cfg = cfg = scene.cfg
        self.model = model = scene.model
        con = cfg.contact
        self.dt = con.dt

        self.solver = newton.solvers.SolverMuJoCo(
            model,
            solver=con.solver,
            integrator=con.integrator,
            cone=con.cone,
            impratio=con.impratio,
            iterations=con.iterations,
            ls_iterations=con.ls_iterations,
            njmax=con.njmax,
            nconmax=con.nconmax,
            use_mujoco_contacts=con.use_mujoco_contacts,
            save_to_mjcf=save_to_mjcf,
        )
        # a scene without pads (the cap task's mechanism bench) has no readout; its tactile sample stays zero
        self.readout = XelaReadout(model, scene.pads, cfg) if scene.pads else None

        if con.use_mujoco_contacts:
            # MuJoCo detects contacts; the buffer only has to hold what the solver exports.
            self.pipeline = newton.CollisionPipeline(
                model, rigid_contact_max=self.solver.get_max_contact_count(), soft_contact_max=0
            )
        elif con.model == "hydroelastic":
            from newton.geometry import HydroelasticSDF  # noqa: PLC0415

            self.pipeline = newton.CollisionPipeline(
                model,
                soft_contact_max=0,
                reduce_contacts=True,
                broad_phase="explicit",
                sdf_hydroelastic_config=HydroelasticSDF.Config(
                    reduce_contacts=con.hydro_reduce_contacts,
                    anchor_contact=con.hydro_anchor_contact and con.hydro_reduce_contacts,
                    normal_matching=con.hydro_normal_matching,
                ),
            )
        else:
            self.pipeline = newton.CollisionPipeline(model, soft_contact_max=0, rigid_contact_max=con.nconmax)
        self.contacts = self.pipeline.contacts()
        kinds = (
            self.readout.solver_observable_kinds
            if self.readout is not None
            else frozenset({newton.solvers.SolverBase.ObservableKind.CONTACT_F})
        )
        self.observables = self.solver.observables(kinds=kinds, contacts=self.contacts)

        self.state_0 = model.state()
        self.state_1 = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        self.control = model.control()
        # poses at the start of the last step: the configuration the contact forces belong to
        self.contact_state = newton.State()
        self.contact_state.body_q = wp.clone(self.state_0.body_q)

        self._target_q = self.control.joint_target_q.numpy().copy()
        self._joint_f = self.control.joint_f.numpy().copy()
        self._body_f = np.zeros((model.body_count, 6), dtype=np.float32)
        self._body_f_active = False

        self.step_count = 0
        self.tactile_every = cfg.tactile_every
        self.tactile = np.zeros((cfg.sensor.n_sensors, 16, 3), dtype=np.float32)
        """Latest tactile sample."""
        self.tactile_time = 0.0
        self.tactile_samples = 0
        self.step_hooks: list[Callable[[Sim], None]] = []
        """Called at the start of every step, before the forces are applied (the cap task's coded mechanisms)."""

    @property
    def time(self) -> float:
        """Simulated time [s]."""
        return self.step_count * self.dt

    # ------------------------------------------------------------------ inputs
    def set_joint_target(self, q_index: int | list[int], value) -> None:
        """Set position targets by ``joint_q`` coordinate index."""
        self._target_q[q_index] = value
        self.control.joint_target_q.assign(self._target_q)

    def joint_target(self) -> np.ndarray:
        """Current position targets (a copy)."""
        return self._target_q.copy()

    def set_joint_force(self, qd_index: int | list[int], value) -> None:
        """Set generalized forces by DOF index."""
        self._joint_f[qd_index] = value
        self.control.joint_f.assign(self._joint_f)

    def set_impratio(self, value: float) -> None:
        """Change MuJoCo's friction-to-normal impedance ratio during the run.

        SolverMuJoCo reads ``impratio`` once when it is built. This writes the per-world value MuJoCo Warp reads
        every step and forces the solver to rebuild its cached per-contact friction parameters, which depend on
        it. Uses a private method of SolverMuJoCo; there is no public setter in this Newton version.
        """
        self.solver.mjw_model.opt.impratio_invsqrt.fill_(1.0 / math.sqrt(value))
        self.solver._invalidate_contact_fast_path()

    def set_body_force(self, body: int, force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0)) -> None:
        """Apply a constant world-frame force [N] at a body's centre of mass and a torque [N*m] until changed."""
        self._body_f[body, :3] = force
        self._body_f[body, 3:] = torque
        self._body_f_active = bool(np.any(self._body_f))

    def add_body_force(self, body: int, force=(0.0, 0.0, 0.0), torque=(0.0, 0.0, 0.0)) -> None:
        """Add to the world-frame force [N] and torque [N*m] set by :meth:`set_body_force`."""
        self._body_f[body, :3] += force
        self._body_f[body, 3:] += torque
        self._body_f_active = bool(np.any(self._body_f))

    def set_configuration(self, q: dict[int, float]) -> None:
        """Teleport joints (by ``joint_q`` index) to new values at rest and point their targets there."""
        joint_q = self.state_0.joint_q.numpy()
        for index, value in q.items():
            joint_q[index] = value
            self._target_q[index] = value
        self.state_0.joint_q.assign(joint_q)
        self.state_0.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.control.joint_target_q.assign(self._target_q)

    # ------------------------------------------------------------------ stepping
    def step(self) -> bool:
        """Advance one physics step. Returns True when a new tactile sample was taken."""
        for hook in self.step_hooks:
            hook(self)
        self.state_0.clear_forces()
        if self._body_f_active:
            self.state_0.body_f.assign(self._body_f)
        wp.copy(self.contact_state.body_q, self.state_0.body_q)
        if not self.cfg.contact.use_mujoco_contacts:
            self.pipeline.collide(self.state_0, self.contacts)
        self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.dt, observables=self.observables)
        self.state_0, self.state_1 = self.state_1, self.state_0
        self.step_count += 1
        if self.step_count % self.tactile_every == 0:
            self.sample_tactile()
            return True
        return False

    def run(self, duration: float) -> None:
        """Advance by ``duration`` seconds."""
        for _ in range(round(duration / self.dt)):
            self.step()

    def sample_tactile(self) -> np.ndarray:
        """Read the sensor(s) for the last step: ``(n_sensors, 16, 3)`` float32 [N]."""
        if self.readout is None:
            return self.tactile
        self.tactile = self.readout.read(self.contact_state, self.contacts, self.observables)
        self.tactile_time = self.time
        self.tactile_samples += 1
        return self.tactile

    # ------------------------------------------------------------------ outputs
    @property
    def state(self) -> newton.State:
        """Current state."""
        return self.state_0

    def joint_q(self) -> np.ndarray:
        """Joint coordinates of the current state."""
        return self.state_0.joint_q.numpy()

    def joint_qd(self) -> np.ndarray:
        """Joint velocities of the current state."""
        return self.state_0.joint_qd.numpy()

    def body_q(self) -> np.ndarray:
        """Body transforms ``(body_count, 7)``: position + ``(x, y, z, w)`` quaternion."""
        return self.state_0.body_q.numpy()

    def contact_count(self) -> int:
        """Number of contacts the last step exported."""
        return int(self.contacts.rigid_contact_count.numpy()[0])

    def force_on_shapes(self, shapes: list[int]) -> np.ndarray:
        """Total world-frame contact force [N] on each given shape in the last step (diagnostics)."""
        n = self.contact_count()
        if n == 0:
            return np.zeros((len(shapes), 3))
        shape0 = self.contacts.rigid_contact_shape0.numpy()[:n]
        shape1 = self.contacts.rigid_contact_shape1.numpy()[:n]
        force = self.observables.contact_f.numpy()[:n, :3]
        out = np.zeros((len(shapes), 3))
        for i, shape in enumerate(shapes):
            out[i] = force[shape0 == shape].sum(axis=0) - force[shape1 == shape].sum(axis=0)
        return out
