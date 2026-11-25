# SPDX-License-Identifier: Apache-2.0
"""Cartesian waypoint controller: ``newton.ik`` for the arm and a gripper state machine.

The demo is a fixed list of phases. Every phase interpolates the tool pose between two
Cartesian waypoints with a minimum-jerk profile, the pose is solved with
``newton.ik`` (position + rotation + joint-limit objectives) at the control rate, and
the solution is sent as joint position targets. A phase ends when its nominal time has
passed and its success check holds, or when its timeout expires.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton.ik as ik

from .config import Config
from .scene import Scene, build_ik_model
from .sim import Sim
from .xela_pad import quat_to_matrix, sensor_pose_world

logger = logging.getLogger("xela_umi_sim")

GRIPPER_DOWN = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
"""Orientation of the end-effector body for a top-down grasp, ``(x, y, z, w)``: its +x axis
(the finger direction) points along world -z and its +y axis (the closing axis) along world +y."""


def min_jerk(tau: float) -> float:
    """Minimum-jerk time scaling: 0 -> 1 with zero velocity and acceleration at both ends."""
    tau = min(max(tau, 0.0), 1.0)
    return tau * tau * tau * (10.0 - 15.0 * tau + 6.0 * tau * tau)


class ArmIK:
    """Inverse kinematics of the arm for a tool-centre-point pose.

    Args:
        cfg: Package configuration.
        tcp_offset: Tool centre point in the end-effector body frame [m].
    """

    def __init__(self, cfg: Config, tcp_offset: tuple[float, float, float]):
        self.model, self.ee_body, self.arm_q = build_ik_model(cfg)
        device = self.model.device
        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.ee_body,
            link_offset=wp.vec3(*tcp_offset),
            target_positions=wp.zeros(1, dtype=wp.vec3, device=device),
        )
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.ee_body,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([wp.vec4(*GRIPPER_DOWN)], dtype=wp.vec4, device=device),
        )
        self.limit_obj = ik.IKObjectiveJointLimit(
            joint_limit_lower=self.model.joint_limit_lower,
            joint_limit_upper=self.model.joint_limit_upper,
            weight=10.0,
        )
        q0 = self.model.joint_q.numpy().copy()
        q0[self.arm_q] = cfg.arm.seed_q
        self.q = wp.array(q0.reshape(1, -1), dtype=wp.float32, device=device)
        self.solver = ik.IKSolver(
            model=self.model,
            n_problems=1,
            objectives=[self.pos_obj, self.rot_obj, self.limit_obj],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )

    def solve(self, position, quat=GRIPPER_DOWN, iterations: int = 12) -> np.ndarray:
        """Solve for the arm joints, warm-started from the previous solution.

        Args:
            position: Target tool-centre-point position in world coordinates [m].
            quat: Target end-effector orientation ``(x, y, z, w)``.
            iterations: Levenberg-Marquardt iterations.

        Returns:
            Arm joint coordinates [rad], one per arm joint.
        """
        self.pos_obj.set_target_position(0, wp.vec3(*[float(v) for v in position]))
        self.rot_obj.set_target_rotation(0, wp.vec4(*[float(v) for v in quat]))
        self.solver.step(self.q, self.q, iterations=iterations)
        return self.q.numpy()[0, self.arm_q].astype(np.float64)


@dataclass
class Segment:
    """Part of a phase: move the tool from ``start`` to ``end`` during ``[t0, t1]`` (fractions of the phase)."""

    t0: float
    t1: float
    start: np.ndarray
    end: np.ndarray


@dataclass
class Phase:
    """One state of the demo state machine."""

    name: str
    duration: float
    segments: list[Segment] = field(default_factory=list)
    gripper: str = "hold"
    """``"hold"``, ``"open"``, ``"close"`` or ``"servo"``."""
    free_space: bool = True
    """False while the held part touches the table or the fixture; the joint integrator is frozen then."""


@dataclass
class PhaseResult:
    """Outcome of a finished phase."""

    name: str
    start: float
    end: float
    success: bool
    detail: str


class DemoController:
    """Scripted pick-and-insert controller for the full scene.

    Args:
        scene: Full scene.
        sim: Simulation harness of that scene.
        durations: Optional overrides of phase durations by phase name [s].
        stop_after: Optional name of the last phase to run.
    """

    def __init__(
        self, scene: Scene, sim: Sim, durations: dict[str, float] | None = None, stop_after: str | None = None
    ):
        self.scene = scene
        self.sim = sim
        self.cfg = cfg = scene.cfg
        self.dc = cfg.demo
        self.gc = cfg.gripper
        self.ik = ArmIK(cfg, scene.tcp_offset)
        self.dt_control = cfg.control_every * cfg.contact.dt

        self.phases = self._plan(durations or {}, stop_after)
        self.results: list[PhaseResult] = []
        self.phase_index = 0
        self.phase_start = 0.0
        self.done = False

        self.opening_cmd = self.gc.open_width
        self.grip_established = False
        self.integral = np.zeros(len(scene.arm_q))
        self.xy_correction = np.zeros(3)
        """Lateral shift of the tool targets that puts the measured part centre over the hole."""
        self.sensor_pad = next(p for p in scene.pads if p.sensing)
        self.shear_history: deque[float] = deque(maxlen=self.dc.bottom_baseline_samples)
        self.insert_baseline: float | None = None
        """Shear along gravity on the sensing pad while the part hangs free above the hole [N]."""
        self.insert_stop: dict | None = None
        """Set when the tactile stop of the insertion fires: time, commanded depth and shear values."""
        self._bottom_count = 0
        self.insert_base = np.zeros(3)
        """Last commanded tool target of the insertion, before the alignment shift [m]."""
        self.q_ik = self.ik.solve(self.phases[0].segments[0].start, iterations=200)
        kp = scene.model.joint_target_ke.numpy()[scene.arm_qd]
        kd = scene.model.joint_target_kd.numpy()[scene.arm_qd]
        self.ff_time = kd / kp + cfg.arm.feedforward_lead if cfg.arm.velocity_feedforward else np.zeros(len(kp))
        self.tcp_target = self.phases[0].segments[0].start.copy()
        self.part_start_height = float(scene.peg_start[2])

    # ------------------------------------------------------------------ plan
    def _plan(self, durations: dict[str, float], stop_after: str | None) -> list[Phase]:
        cfg, dc = self.cfg, self.dc
        base = np.array(cfg.base_position)
        part_height = self.scene.part_height
        self.part_height = part_height
        table = cfg.table.height
        start = np.array(self.scene.peg_start)
        hold_drop = part_height - dc.grasp_top_overlap  # part bottom below the tool centre point while held

        home = base + np.array(dc.home_tcp_offset)
        grasp = np.array([start[0], start[1], table + part_height - dc.grasp_top_overlap])
        pregrasp = grasp + np.array([0.0, 0.0, dc.pregrasp_height])
        lift = grasp + np.array([0.0, 0.0, dc.lift_height])
        hole = np.array(self.scene.hole_centre)
        offset = np.array([0.0, dc.edge_offset, 0.0])  # along the closing axis (world y)
        hover = np.array([hole[0], hole[1], hole[2] + dc.hover_above_rim + hold_drop]) + offset
        edge = np.array([hole[0], hole[1], hole[2] - dc.edge_press + hold_drop]) + offset
        clear = np.array([hole[0], hole[1], hole[2] + dc.edge_clear + hold_drop])
        self.waypoints = {
            "home": home, "pregrasp": pregrasp, "grasp": grasp, "lift": lift, "hover": hover,
            "edge": edge, "clear": clear,
        }  # fmt: skip
        self.insert_base = clear.copy()

        def move(a, b):
            return [Segment(0.0, 1.0, a, b)]

        table_ = {
            "home": (move(home, home), "open"),
            "pre-grasp": (move(home, pregrasp), "open"),
            "descend": (move(pregrasp, grasp), "open"),
            "close": (move(grasp, grasp), "close"),
            "settle": (move(grasp, grasp), "servo"),
            "lift": (move(grasp, lift), "hold"),
            "static hold": (move(lift, lift), "hold"),
            "transport": (move(lift, hover), "hold"),
            "edge contact": (move(hover, edge), "hold"),
            # insert, release and retreat are driven by the tactile stop; see _guarded_insert_target
            "insert": (move(edge, clear), "hold"),
            "release": (move(clear, clear), "open"),
            "retreat": (move(clear, clear), "open"),
        }
        in_contact = ("close", "settle", "edge contact", "insert")
        phases = []
        for name, duration in zip(dc.phase_names, dc.phase_durations, strict=True):
            segments, gripper = table_[name]
            phases.append(Phase(name, float(durations.get(name, duration)), segments, gripper, name not in in_contact))
            if name == stop_after:
                break
        return phases

    # ------------------------------------------------------------------ state
    @property
    def phase(self) -> Phase:
        """Current phase."""
        return self.phases[min(self.phase_index, len(self.phases) - 1)]

    @property
    def phase_id(self) -> int:
        """Index of the current phase in ``cfg.demo.phase_names``."""
        return self.dc.phase_names.index(self.phase.name)

    def home_configuration(self) -> dict[int, float]:
        """Joint coordinates of the start pose, keyed by ``joint_q`` index."""
        q = {index: float(value) for index, value in zip(self.scene.arm_q, self.q_ik, strict=True)}
        carriage = self.scene.opening_to_q(self.gc.open_width)
        q[self.scene.left_q] = q[self.scene.right_q] = carriage
        return q

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured tool-centre-point position and rotation matrix."""
        q = self.sim.body_q()[self.scene.ee_body]
        rot = quat_to_matrix(q[3:7])
        return q[:3] + rot @ np.array(self.scene.tcp_offset), rot

    def opening(self) -> float:
        """Measured distance between the two skin surfaces [m]."""
        q = self.sim.joint_q()
        return float(q[self.scene.left_q] + q[self.scene.right_q]) + self.cfg.finger.min_opening

    def pad_force(self) -> float:
        """Total normal force on sensor 0 in the latest tactile sample [N]."""
        return float(self.sim.tactile[0, :, 2].sum())

    def shear_along_gravity(self) -> float:
        """Shear on the sensing pad along gravity in the latest tactile sample [N].

        Positive while the held part hangs from the pad; it falls, and turns negative, when
        something pushes the part up.
        """
        _, r_ws = sensor_pose_world(self.sensor_pad, self.sim.body_q())
        gravity_s = -r_ws[2, :]  # world -z expressed in the sensor frame
        total = self.sim.tactile[0].astype(np.float64).sum(axis=0)
        sc = self.cfg.sensor
        return float(total[0] * sc.sign_x * gravity_s[0] + total[1] * sc.sign_y * gravity_s[1])

    def part_pose(self) -> np.ndarray:
        """Pose of the grasped part: position + ``(x, y, z, w)`` quaternion."""
        return self.sim.body_q()[self.scene.part_body]

    def part_bottom(self) -> float:
        """Height of the part's centre minus half its height [m] (exact for an upright part)."""
        return float(self.part_pose()[2]) - 0.5 * self.part_height

    def inserted(self) -> bool:
        """True when the part sits in the hole: deep enough and laterally inside the clearance."""
        hole = np.array(self.scene.hole_centre)
        pose = self.part_pose()
        deep = self.part_bottom() <= hole[2] - self.dc.insert_depth + self.dc.inserted_tolerance
        lateral = float(np.linalg.norm(pose[:2] - hole[:2]))
        upright = abs(quat_to_matrix(pose[3:7])[2, 2]) > 0.995
        return bool(deep and lateral <= self.dc.inserted_tolerance and upright)

    # ------------------------------------------------------------------ checks
    def _check(self, phase: Phase) -> tuple[bool, str]:
        dc, gc = self.dc, self.gc
        tcp, _ = self.tcp_pose()
        err = float(np.linalg.norm(tcp - self.tcp_target))
        width = self.opening()
        force = self.pad_force()
        part_width = self.scene.part_width
        held = abs(width - part_width) < 0.003 and force > 0.3 * gc.grip_force
        rise = float(self.part_pose()[2]) - self.part_start_height
        name = phase.name
        if name in ("home", "pre-grasp", "descend"):
            ok = err < dc.position_tolerance and abs(width - gc.open_width) < 0.002
            return ok, f"tcp error {err * 1e3:.2f} mm, opening {width * 1e3:.1f} mm"
        if name == "close":
            return force >= gc.grip_force - gc.force_tolerance, f"pad force {force:.2f} N"
        if name == "settle":
            ok = abs(force - gc.grip_force) < gc.force_tolerance and abs(width - part_width) < 0.003
            return ok, f"pad force {force:.2f} N, opening {width * 1e3:.2f} mm"
        if name in ("lift", "static hold"):
            return held and rise > dc.lift_success_height, f"part rise {rise * 1e3:.1f} mm, pad force {force:.2f} N"
        if name == "transport":
            return held and err < dc.position_tolerance, f"tcp error {err * 1e3:.2f} mm, pad force {force:.2f} N"
        if name == "edge contact":
            above = self.part_bottom() - self.scene.hole_centre[2]
            return held and above > -0.001, f"part bottom {above * 1e3:.2f} mm above the rim"
        if name == "insert":
            depth = self.scene.hole_centre[2] - self.part_bottom()
            if self.insert_stop is None:
                return False, f"no tactile stop; insertion depth {depth * 1e3:.1f} mm"
            stop = self.insert_stop
            return self.inserted(), (
                f"tactile stop at t = {stop['time']:.2f} s (shear swung up {stop['shear_rise']:.2f} N), "
                f"insertion depth {depth * 1e3:.1f} mm"
            )
        if name == "release":
            return width > gc.open_width - 0.003, f"opening {width * 1e3:.1f} mm"
        if name == "retreat":
            return (
                self.inserted() and err < dc.position_tolerance,
                f"tcp error {err * 1e3:.2f} mm, inserted {self.inserted()}",
            )
        return True, ""

    # ------------------------------------------------------------------ guarded insertion
    def _guarded_insert_target(self, phase: Phase, elapsed: float) -> np.ndarray:
        """Tool target of the insert phase: clear the rim, then descend until the pad feels the bottom.

        The descent has no target depth. It runs at ``insert_speed`` until the sensing pad's shear
        has swung upward by ``bottom_shear_rise`` from its free-hanging value, which is what the
        part landing on the bottom of the hole does, and holds the commanded position from then on.
        """
        dc = self.dc
        edge, clear = self.waypoints["edge"], self.waypoints["clear"]
        shear = self.shear_along_gravity()
        if elapsed < dc.insert_clear_time:
            self.shear_history.append(shear)
            self.insert_base = edge + min_jerk(elapsed / dc.insert_clear_time) * (clear - edge)
            return self.insert_base
        if self.insert_stop is not None:
            return self.insert_base  # stopped: hold
        if self.insert_baseline is None:
            self.insert_baseline = float(np.mean(self.shear_history)) if self.shear_history else shear

        depth = dc.insert_speed * (elapsed - dc.insert_clear_time)  # travel below the clear height
        limit = dc.insert_max_depth + dc.edge_clear
        self.insert_base = clear - np.array([0.0, 0.0, min(depth, limit)])
        rise = self.insert_baseline - shear
        self._bottom_count = self._bottom_count + 1 if rise >= dc.bottom_shear_rise else 0
        if self._bottom_count >= dc.bottom_debounce_samples:
            self.insert_stop = {
                "time": self.sim.time,
                "commanded_depth": float(min(depth, limit) - dc.edge_clear),
                "baseline_shear": self.insert_baseline,
                "shear": shear,
                "shear_rise": rise,
                "threshold": dc.bottom_shear_rise,
            }
            phase.duration = elapsed + dc.bottom_settle_time  # end the phase after a short dwell
        return self.insert_base

    # ------------------------------------------------------------------ update
    def update(self) -> tuple[np.ndarray, float]:
        """Advance the state machine by one control period.

        Returns:
            Arm joint targets [rad] and the carriage joint target [m].
        """
        t = self.sim.time
        phase = self.phase
        elapsed = t - self.phase_start

        if not self.done and elapsed >= phase.duration - 1.0e-9:
            ok, detail = self._check(phase)
            if ok or elapsed >= phase.duration + self.dc.phase_timeout_extra - 1.0e-9:
                self.results.append(PhaseResult(phase.name, self.phase_start, t, ok, detail))
                if phase.name == "transport" and self.dc.part_pose_feedback:
                    # where the part actually sits in the hand, measured while it hangs free
                    tcp, _ = self.tcp_pose()
                    self.xy_correction[:2] = tcp[:2] - self.part_pose()[:2]
                if not ok:
                    logger.warning("phase '%s' failed its check after timeout: %s", phase.name, detail)
                if self.phase_index + 1 < len(self.phases):
                    self.phase_index += 1
                    self.phase_start = t
                    phase = self.phase
                    elapsed = 0.0
                else:
                    self.done = True

        # tool pose
        tau = min(elapsed / phase.duration, 1.0) if phase.duration > 0.0 else 1.0
        target = phase.segments[-1].end
        for seg in phase.segments:
            if tau <= seg.t1 or seg is phase.segments[-1]:
                s = min_jerk((tau - seg.t0) / (seg.t1 - seg.t0))
                target = seg.start + s * (seg.end - seg.start)
                break
        if phase.name == "edge contact":
            # blend the alignment in early in the descent, so nothing moves sideways once the part touches the rim
            target = target + min_jerk(tau / self.dc.alignment_blend_fraction) * self.xy_correction
        elif phase.name == "insert":
            target = self._guarded_insert_target(phase, elapsed) + self.xy_correction
        elif phase.name == "release":
            target = self.insert_base + self.xy_correction  # stay where the insertion stopped
        elif phase.name == "retreat":
            lift_off = np.array([-self.dc.retreat_back, 0.0, self.dc.retreat_height])
            target = self.insert_base + min_jerk(tau) * lift_off + self.xy_correction
        self.tcp_target = target
        q_previous = self.q_ik
        self.q_ik = self.ik.solve(target, iterations=self.dc.ik_iterations)
        feedforward = self.ff_time * (self.q_ik - q_previous) / self.dt_control

        # outer-loop integral action on the joint error (removes the sag under the part's weight)
        ac = self.cfg.arm
        moving = float(np.abs(self.q_ik - q_previous).max()) / self.dt_control > ac.integral_max_speed
        # the part's weight comes onto the arm in the lift and leaves it again before the retreat
        load_changes = phase.name in ("lift", "transport", "retreat")
        if ac.integral_gain > 0.0 and phase.free_space and (load_changes or not moving):
            q_meas = self.sim.joint_q()[self.scene.arm_q]
            self.integral += ac.integral_gain * (self.q_ik - q_meas) * self.dt_control
            np.clip(self.integral, -ac.integral_limit, ac.integral_limit, out=self.integral)

        # gripper
        gc = self.gc
        if phase.gripper == "open":
            self.opening_cmd = gc.open_width
            self.grip_established = False
        elif phase.gripper in ("close", "servo"):
            force = self.pad_force()
            if not self.grip_established:
                rate = (gc.open_width - gc.close_command) / gc.close_ramp_time
                self.opening_cmd = max(gc.close_command, self.opening_cmd - rate * self.dt_control)
                if force >= gc.grip_force:
                    self.grip_established = True  # stop the ramp at the grip-force target
            else:
                self.opening_cmd += gc.force_servo_gain * (force - gc.grip_force) * self.dt_control
        self.opening_cmd = min(max(self.opening_cmd, gc.opening_min), gc.opening_max)
        return self.q_ik + feedforward + self.integral, self.scene.opening_to_q(self.opening_cmd)
