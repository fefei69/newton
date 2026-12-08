# SPDX-License-Identifier: Apache-2.0
"""Coded parts of the cap task: the thread, the snap and the centring, as forces on the cap applied every step.

A twist-lock's slots are contact geometry (``cap_scene.py``). The thread and the snap would need fine geometry
that the CPU contact pipeline cannot resolve, so they are force laws on the cap, evaluated from its pose at the
start of every physics step (a :attr:`xela_umi_sim.sim.Sim.step_hooks` entry):

* **centring**, every kind: a cap within 2 mm of the base axis whose skirt reaches over the neck (its bottom
  less than the skirt's depth above the landing height) is drawn onto the axis by a stiff radial spring and held
  upright by a tilt spring, the stand-in for the skirt riding on the neck (both are drawn only);
* **the neck's top**, thread and snap: a cap over the neck but too far off the axis to engage rests on the
  landing height instead of passing through the drawn neck (a twist-lock's lugs rest on its slot ring);

* **thread**: the cap first rests on the thread's start at the landing height. Turned in the closing direction
  it engages and is then held on a helix of the configured pitch, both ways, by a stiff axial spring. A running
  torque opposes turning. After 1.5 turns its grip face reaches the seat (a real contact); turning further
  meets a torsional spring, the stand-in for the clamp load, as in the nut task's CPU stand-in. Turned the other
  way before it engages, it just rides on the start.
* **snap**: pushing the cap down meets a ramp whose force rises to ``snap_peak`` over ``click_depth``; past that
  the latch clicks over the lip, the force drops, and a small force pulls the cap onto the seat. A snapped cap
  resists being pulled off up to ``snap_release_force``.

Stiff torques applied once per step would make a free 40 g cap oscillate, so the seat spring and the running
torque act only while the gripper holds the cap (sensing-pad force above 1 N, as in the nut stand-in); a thread
cap nobody holds is kept from turning by damping instead, standing in for the thread's friction.
The pad never reads these forces directly: it reads the solver's contacts between the fingers and the cap.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .cap_hidden import CapSpec


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class CapMechanism:
    """Force law of a cap: centring for every kind, plus the thread or the snap.

    Args:
        scene: :class:`xela_umi_sim.cap_scene.CapScene`.
        spec: The cap's hidden fastening.
        held: Returns whether the gripper holds the cap; defaults to the sensing pad's normal force above 1 N.
    """

    def __init__(self, scene, spec: CapSpec, held: Callable[[object], bool] | None = None):
        self.scene = scene
        self.spec = spec
        self.cc = cc = scene.cfg.cap
        self.body = scene.cap_body
        self.held = held or (lambda sim: float(sim.tactile[0, :, 2].sum()) > 1.0 if sim.readout else False)
        r = 0.5 * cc.grip_across_flats
        self.izz = 0.5 * cc.mass * r * r
        self.dt = scene.cfg.contact.dt
        self.phi_seat = 2.0 * math.pi * cc.land_height / cc.pitch
        """Closing turn [rad] at which a thread cap's grip face reaches the seat."""
        self.tight_torque = 0.08
        """Seat torque [N m] that counts as tightened (the verifier's threshold)."""
        self.yaw_prev: float | None = None
        self.phi = 0.0
        """Thread: closing turn since the cap landed on the start [rad]."""
        self.phi_max = 0.0
        self.engaged = False
        self.snapped = False
        self.max_seat_torque = 0.0
        self.max_ramp_force = 0.0
        self.events: list[tuple[float, str]] = []
        """Ground-truth events (engaged, seated, clicked, torn off) for the log; never shown to the robot."""
        self.force = np.zeros(3)
        self.torque = 0.0

    @property
    def max_turns(self) -> float:
        """Thread: largest closing turn reached [turns]."""
        return self.phi_max / (2.0 * math.pi)

    def __call__(self, sim) -> None:
        cc, sc = self.cc, self.scene
        q = sim.body_q()[self.body]
        qd = sim.state.body_qd.numpy()[self.body]
        yaw = math.atan2(2.0 * (q[6] * q[5] + q[3] * q[4]), 1.0 - 2.0 * (q[4] ** 2 + q[5] ** 2))
        dyaw = 0.0 if self.yaw_prev is None else _wrap(yaw - self.yaw_prev)
        self.yaw_prev = yaw
        bottom = float(q[2]) - 0.5 * cc.grip_height
        dx, dy = float(q[0]) - sc.base_axis[0], float(q[1]) - sc.base_axis[1]
        offset = math.hypot(dx, dy)
        vz = float(qd[2])
        near = offset <= cc.engage_radius and bottom <= sc.land_z + 0.5e-3
        skirt_on = offset <= cc.engage_radius and bottom <= sc.land_z + cc.skirt_depth
        force = np.zeros(3)
        torque = 0.0
        held = self.held(sim)
        if self.spec.kind == "thread":
            force, torque = self._thread(sim, near, bottom, vz, dyaw, held, float(qd[5]))
        elif self.spec.kind == "snap":
            force = self._snap(sim, near, bottom, vz)
        if self.spec.kind != "twist" and not (near or self.engaged or self.snapped):
            if offset <= cc.neck_radius + cc.skirt_radius and bottom < sc.land_z:
                # off the axis, the cap rests on the neck's top
                force[2] += max(-cc.axial_ke * (bottom - sc.land_z) - cc.axial_kd * vz, 0.0)
        tilt = (0.0, 0.0)
        if skirt_on or self.engaged or self.snapped:
            # every cap's skirt centres it on the base's neck and keeps it upright, and the thread or the latch
            # keeps it there
            force[0] += -cc.radial_ke * dx - cc.radial_kd * float(qd[0])
            force[1] += -cc.radial_ke * dy - cc.radial_kd * float(qd[1])
            # the cap's axis in the world (quaternion x, y, z, w); the torque turns it back towards +z
            x, y, z, w = (float(v) for v in q[3:7])
            ax, ay = 2.0 * (x * z + w * y), 2.0 * (y * z - w * x)
            tilt = (cc.tilt_ke * ay - cc.tilt_kd * float(qd[3]), -cc.tilt_ke * ax - cc.tilt_kd * float(qd[4]))
        self.force, self.torque = force, torque
        sim.set_body_force(self.body, force=tuple(force), torque=(tilt[0], tilt[1], torque))

    # ------------------------------------------------------------------ thread
    def _thread(self, sim, near, bottom, vz, dyaw, held, spin) -> tuple[np.ndarray, float]:
        cc, sc, s = self.cc, self.scene, self.spec.direction
        force = np.zeros(3)
        if not near and not self.engaged:
            if bottom > sc.land_z + 1.0e-3:
                self.phi = 0.0
            return force, 0.0
        dphi = s * dyaw  # closing turn of this step
        if self.engaged:
            self.phi += dphi
            if self.phi < 0.0:  # unscrewed off the start
                self.engaged, self.phi = False, 0.0
                self.events.append((sim.time, "thread disengaged"))
        elif bottom <= sc.land_z + 0.3e-3:
            self.phi = max(0.0, self.phi + dphi)
            if self.phi >= math.radians(cc.thread_engage_deg):
                self.engaged = True
                self.events.append((sim.time, "thread engaged"))
        self.phi_max = max(self.phi_max, self.phi)
        z_target = max(sc.land_z - cc.pitch * self.phi / (2.0 * math.pi), sc.seat_z - 0.2e-3)
        err = bottom - z_target
        fz = -cc.axial_ke * err - cc.axial_kd * vz
        force[2] = fz if self.engaged else max(fz, 0.0) if err < 0.0 else 0.0
        omega = s * spin  # closing spin [rad/s]
        if not held:
            # nobody turns it: the thread's friction keeps it where it is
            return force, -0.5 * self.izz / self.dt * spin
        tau = 0.0  # torque in the closing direction
        if self.engaged:
            tau -= cc.thread_drag * math.tanh(omega / cc.thread_drag_speed)
        past = self.phi - self.phi_seat
        if past > 0.0:
            seat = cc.seat_stiffness * past + cc.seat_damping * omega
            seat = min(max(seat, 0.0), cc.seat_max_torque)
            tau -= seat
            if self.max_seat_torque == 0.0:
                self.events.append((sim.time, "seated"))
            self.max_seat_torque = max(self.max_seat_torque, seat)
        return force, s * tau

    # ------------------------------------------------------------------ snap
    def _snap(self, sim, near, bottom, vz) -> np.ndarray:
        cc, sc = self.cc, self.scene
        force = np.zeros(3)
        depth = sc.land_z - bottom  # how far the cap has gone down past the lip
        if self.snapped:
            hold = cc.land_height - 0.2e-3  # the latch catches 0.2 mm above the seat
            if depth >= hold:
                force[2] = -cc.snap_pull_in
            else:
                pull = cc.axial_ke * (hold - depth) + cc.axial_kd * max(vz, 0.0)
                if pull > cc.snap_release_force:
                    self.snapped = False
                    self.events.append((sim.time, "torn off"))
                else:
                    force[2] = -pull
            return force
        if not near or depth <= 0.0:
            return force
        if depth >= cc.click_depth:
            self.snapped = True
            self.events.append((sim.time, "clicked"))
            force[2] = -cc.snap_pull_in
            return force
        ramp = cc.snap_preload + (self.spec.snap_peak - cc.snap_preload) * depth / cc.click_depth
        support = min(cc.axial_ke * depth, ramp) - cc.axial_kd * min(vz, 0.0) * (cc.axial_ke * depth < ramp)
        force[2] = max(support, 0.0)
        self.max_ramp_force = max(self.max_ramp_force, force[2])
        return force
