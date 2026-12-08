# SPDX-License-Identifier: Apache-2.0
"""Robot skills of the cap task: what the robot can do with the cap, and what it can tell from doing it.

Every skill is a small controller that runs until its own stop condition and then reports what it felt. A runner
(:class:`xela_umi_sim.cap_task.CapSession`) steps the simulation while a skill runs, so a decision-maker, scripted
or not, picks the next skill from the reports alone.

The skills read only what a real robot has:

* its joint state, and from it the tool pose (forward kinematics);
* the XELA pad (normal force, shear along gravity, shear across the finger);
* its own commands;
* calibrated fixture positions (:attr:`xela_umi_sim.cap_scene.CapScene.fixture`): the pick stand, the base axis
  and the seat height.

They never read the cap's pose or its hidden fastening; ``tests/test_cap_task.py`` checks that this module does
not import :mod:`xela_umi_sim.cap_hidden` or :mod:`xela_umi_sim.cap_mechanism` and does not touch the cap's body.

Turning directions are tool yaw directions seen from above: ``-1`` clockwise, ``+1`` counter-clockwise.
"""

from __future__ import annotations

import math

import numpy as np

from .controller import ArmIK
from .nut_task import Move, yaw_quat
from .xela_pad import quat_to_matrix, sensor_pose_world

HEX_STEP_DEG = 60.0
"""The grip is a hexagon: the tool can let go and take the cap again at any multiple of 60 deg."""


def direction_of(direction) -> int:
    """``-1`` (clockwise) or ``+1`` (counter-clockwise), from a number or ``"cw"`` / ``"ccw"``."""
    if isinstance(direction, str):
        name = direction.strip().lower()
        if name in ("cw", "clockwise"):
            return -1
        if name in ("ccw", "counterclockwise", "counter-clockwise", "anticlockwise"):
            return 1
        raise ValueError(f"unknown direction {direction!r}")
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or +1, got {direction!r}")
    return int(direction)


def direction_name(direction: int) -> str:
    return "cw" if direction < 0 else "ccw"


class CapRobot:
    """Robot side of the cap task: measurements and command state.

    Args:
        scene: :class:`xela_umi_sim.cap_scene.CapScene`; only its robot indices and :attr:`fixture` are used.
        sim: Simulation harness of that scene; only the joint state, the arm's own link poses and the pad are read.
    """

    def __init__(self, scene, sim):
        self.scene = scene
        self.sim = sim
        self.cfg = cfg = scene.cfg
        self.cc = cfg.cap
        self.gc = cfg.gripper
        self.fixture = dict(scene.fixture)
        self.ik = ArmIK(cfg, scene.tcp_offset)
        self.dt = cfg.control_every * cfg.contact.dt
        self.sensor_pad = next(p for p in scene.pads if p.sensing)
        self.home = np.array(cfg.base_position) + np.array(cfg.demo.home_tcp_offset)
        self.pos = self.home.copy()
        """Commanded tool-centre-point position [m]."""
        self.yaw = 0.0
        """Commanded tool yaw [rad]."""
        self.opening_cmd = self.gc.open_width
        self.grip_established = False
        self.grip_ok_time = 0.0
        self.baseline = 0.0
        """Shear along gravity on the sensing pad with no axial load on the cap [N]."""
        self.grasp_offset = self.cc.grasp_above_bottom
        """Height of the tool centre point above the cap's grip face, as grasped [m]."""
        self.phase = "home"
        """Name of what the robot is doing (the video's phase strip)."""
        self.events: list[tuple[float, str]] = []
        self.q_ik = self.ik.solve(self.home, yaw_quat(0.0), iterations=200)
        kp = scene.model.joint_target_ke.numpy()[scene.arm_qd]
        kd = scene.model.joint_target_kd.numpy()[scene.arm_qd]
        self.ff_time = kd / kp + cfg.arm.feedforward_lead if cfg.arm.velocity_feedforward else np.zeros(len(kp))

    # ------------------------------------------------------------------ measurements
    @property
    def time(self) -> float:
        return self.sim.time

    def home_configuration(self) -> dict[int, float]:
        """Joint coordinates of the start pose, keyed by ``joint_q`` index."""
        q = {index: float(value) for index, value in zip(self.scene.arm_q, self.q_ik, strict=True)}
        q[self.scene.left_q] = q[self.scene.right_q] = self.scene.opening_to_q(self.gc.open_width)
        return q

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured tool-centre-point position and rotation matrix (forward kinematics of the joint state)."""
        q = self.sim.body_q()[self.scene.ee_body]
        rot = quat_to_matrix(q[3:7])
        return q[:3] + rot @ np.array(self.scene.tcp_offset), rot

    def tcp_z(self) -> float:
        return float(self.tcp_pose()[0][2])

    def tool_yaw(self) -> float:
        """Measured tool yaw about world z [rad], from the closing axis (world +y at yaw 0)."""
        closing = quat_to_matrix(self.sim.body_q()[self.scene.ee_body][3:7])[:, 1]
        return math.atan2(-float(closing[0]), float(closing[1]))

    def opening(self) -> float:
        """Measured distance between the two skin surfaces [m]."""
        q = self.sim.joint_q()
        return float(q[self.scene.left_q] + q[self.scene.right_q]) + self.cfg.finger.min_opening

    def pad_force(self) -> float:
        """Total normal force on the sensing pad [N]."""
        return float(self.sim.tactile[0, :, 2].sum())

    def holding(self) -> bool:
        return self.pad_force() >= 1.0

    def shear_along_gravity(self) -> float:
        """Shear on the sensing pad along gravity [N]; positive when the cap hangs from the pad."""
        _, r_ws = sensor_pose_world(self.sensor_pad, self.sim.body_q())
        gravity_s = -r_ws[2, :]
        total = self.sim.tactile[0].astype(np.float64).sum(axis=0)
        sc = self.cfg.sensor
        return float(total[0] * sc.sign_x * gravity_s[0] + total[1] * sc.sign_y * gravity_s[1])

    def axial_push(self) -> float:
        """Force with which the cap is pressed onto the base, as felt by the sensing pad [N]."""
        return self.baseline - self.shear_along_gravity()

    def torque_shear(self) -> float:
        """Shear across the finger on the sensing pad [N]: the pad's share of a torque about the base axis."""
        return float(self.cfg.sensor.sign_x * self.sim.tactile[0, :, 0].sum())

    def turning_sign(self, direction: int) -> float:
        """Sign of :meth:`torque_shear` when the tool turns the cap in ``direction`` against a resistance."""
        p_s, r_ws = sensor_pose_world(self.sensor_pad, self.sim.body_q())
        axis = self.fixture["base_axis"]
        radial = np.array([p_s[0] - axis[0], p_s[1] - axis[1], 0.0])
        pad_velocity = direction * np.array([-radial[1], radial[0], 0.0])  # (direction * z) x radial
        return 1.0 if self.cfg.sensor.sign_x * float(-pad_velocity @ r_ws[:, 0]) > 0.0 else -1.0

    def height_above_seat(self) -> float:
        """Estimated height of the cap's grip face above the seat [m]: tool height minus the grasp offset."""
        return self.tcp_z() - self.grasp_offset - self.fixture["seat_z"]

    # ------------------------------------------------------------------ commands
    def grip(self, target: float | None = None) -> bool:
        """Close on the cap and trim the opening to a grip force [N]. True once the force has settled for 0.2 s."""
        gc = self.gc
        target = gc.grip_force if target is None else target
        force = self.pad_force()
        if not self.grip_established:
            rate = (gc.open_width - gc.close_command) / gc.close_ramp_time
            self.opening_cmd = max(gc.close_command, self.opening_cmd - rate * self.dt)
            if force >= target:
                self.grip_established = True
        else:
            self.opening_cmd += gc.force_servo_gain * (force - target) * self.dt
        settled = self.grip_established and abs(force - target) <= gc.force_tolerance
        self.grip_ok_time = self.grip_ok_time + self.dt if settled else 0.0
        return self.grip_ok_time >= 0.2

    def open(self, width: float | None = None) -> None:
        self.opening_cmd = self.gc.open_width if width is None else width
        self.grip_established = False
        self.grip_ok_time = 0.0

    def follow(self, target: float, slack: float | None = None) -> None:
        """Move the tool along the base axis to keep the axial force on the pad at ``target`` [N] (negative pulls).

        The command may lead the measured tool height by at most ``slack`` [m] (default ``follow_slack``), so a
        blocked tool does not run away; the arm's servo stiffness turns that lead into force, so large forces
        need a large slack."""
        cc = self.cc
        slack = cc.follow_slack if slack is None else slack
        feed = cc.feed_gain * (target - self.axial_push())
        z = self.pos[2] - float(np.clip(feed, -cc.feed_max, cc.feed_max)) * self.dt
        # pull the command back into the band at no more than twice the feed rate: a jump would fling the arm
        tcp_z = self.tcp_z()
        band = float(np.clip(z, tcp_z - slack, tcp_z + slack))
        step = 2.0 * cc.feed_max * self.dt
        self.pos[2] = z + float(np.clip(band - z, -step, step))

    def command(self) -> tuple[np.ndarray, float]:
        """Arm joint targets [rad] (with velocity feedforward) and the carriage target [m] for the current commands."""
        q_previous = self.q_ik
        self.q_ik = self.ik.solve(self.pos, yaw_quat(self.yaw), iterations=self.cfg.demo.ik_iterations)
        feedforward = self.ff_time * (self.q_ik - q_previous) / self.dt
        gc = self.gc
        self.opening_cmd = min(max(self.opening_cmd, gc.opening_min), gc.opening_max)
        return self.q_ik + feedforward, self.scene.opening_to_q(self.opening_cmd)


class Skill:
    """A resumable controller: :meth:`start`, then :meth:`step` once per control period until :attr:`done`."""

    name = "skill"
    phase = "move"
    timeout = 10.0
    """Simulated time after which the skill gives up [s]."""

    def start(self, robot: CapRobot) -> None:
        self.robot = robot
        self.t0 = robot.time
        self.done = False
        self.ok = True
        self.info: dict = {}
        robot.phase = self.phase

    @property
    def elapsed(self) -> float:
        return self.robot.time - self.t0

    def step(self) -> None:
        raise NotImplementedError

    def finish(self, ok: bool = True, **info) -> None:
        self.done = True
        self.ok = ok
        self.info.update(info)

    def give_up(self) -> None:
        """Called by the runner at the timeout."""
        self.finish(False, stop="timeout")

    def report(self) -> dict:
        """What the skill did and felt. Lengths in mm, angles in deg, forces in N."""
        out = {
            "skill": self.name,
            "ok": bool(self.ok),
            "t_start": round(self.t0, 3),
            "duration": round(self.elapsed, 3),
        }
        for key, value in self.info.items():
            out[key] = round(float(value), 3) if isinstance(value, float | np.floating) else value
        return out


class MoveTo(Skill):
    """Min-jerk move of the tool to ``position`` [m] (``None`` keeps it) and ``yaw`` [deg] (``None`` keeps it)."""

    name = "move_to"

    def __init__(self, position=None, yaw_deg: float | None = None, duration: float = 1.5, phase: str = "move"):
        self.position = position
        self.yaw_deg = yaw_deg
        self.duration = duration
        self.phase = phase
        self.timeout = duration + 2.0

    def start(self, robot):
        super().start(robot)
        p1 = robot.pos.copy() if self.position is None else np.asarray(self.position, dtype=float)
        yaw1 = robot.yaw if self.yaw_deg is None else math.radians(self.yaw_deg)
        limit = math.radians(robot.cc.wrist_limit_deg)
        yaw1 = float(np.clip(yaw1, -limit, limit))
        self.move = Move(robot.pos.copy(), p1, robot.yaw, yaw1, self.duration)

    def step(self):
        r = self.robot
        r.pos, r.yaw = self.move.at(self.elapsed)
        if self.elapsed >= self.duration:
            tcp, _ = r.tcp_pose()
            error = 1e3 * float(np.linalg.norm(tcp - self.move.p1))
            self.finish(error < 2.0, tcp_error_mm=error, tool_yaw_deg=math.degrees(r.tool_yaw()))


class Grasp(Skill):
    """Close on the cap and settle the grip force [N]."""

    name = "grasp"
    phase = "grasp"
    timeout = 3.0

    def __init__(self, force: float | None = None):
        self.force = force

    def start(self, robot):
        super().start(robot)
        robot.grip_established = False
        robot.grip_ok_time = 0.0

    def step(self):
        r = self.robot
        if r.grip(self.force) and self.elapsed >= 0.4:
            self.finish(True, pad_force=r.pad_force(), opening_mm=1e3 * r.opening())

    def give_up(self):
        r = self.robot
        self.finish(False, stop="timeout", pad_force=r.pad_force(), opening_mm=1e3 * r.opening())


class Release(Skill):
    """Open the gripper to let go of the cap; the tool stays where it is."""

    name = "release"
    phase = "release"
    timeout = 2.0

    def __init__(self, opening: float | None = None, wait: float = 0.5):
        self.opening = opening
        self.wait = wait

    def start(self, robot):
        super().start(robot)
        robot.open(robot.cc.release_opening if self.opening is None else self.opening)

    def step(self):
        if self.elapsed >= self.wait:
            force = self.robot.pad_force()
            self.finish(force < 0.1, pad_force=force)


class EaseOff(Skill):
    """Bring the axial force on the pad to zero, so that opening the fingers does not drop or lift the tool."""

    name = "ease_off"
    phase = "twist"
    timeout = 1.5

    def step(self):
        r = self.robot
        r.grip()
        r.follow(0.0)
        if (self.elapsed >= 0.2 and abs(r.axial_push()) < 0.3) or self.elapsed >= 1.0:
            self.finish(True, axial_push=r.axial_push())


class Sequence(Skill):
    """Several skills in a row, reported as one; stops at the first that fails."""

    def __init__(self, name: str, skills: list[Skill]):
        self.name = name
        self.skills = skills
        self.timeout = sum(s.timeout for s in skills)

    def start(self, robot):
        super().start(robot)
        self.index = -1
        self.reports: list[dict] = []
        self._next()

    def _next(self):
        self.index += 1
        if self.index < len(self.skills):
            self.current = self.skills[self.index]
            self.current.start(self.robot)
        else:
            self.finish(all(r["ok"] for r in self.reports), steps=self.reports)

    def step(self):
        self.current.step()
        if self.current.done:
            self.reports.append(self.current.report())
            if not self.current.ok:
                self.finish(False, steps=self.reports)
            else:
                self._next()


def pick(robot: CapRobot) -> Sequence:
    """Take the cap from the pick stand and lift it."""
    cc = robot.cc
    start = np.array(robot.fixture["cap_start"])
    grasp = start + np.array([0.0, 0.0, cc.grasp_above_bottom - 0.5 * robot.fixture["grip_height"]])
    above = grasp + np.array([0.0, 0.0, cc.approach_height])
    lifted = grasp + np.array([0.0, 0.0, cc.lift_height])
    robot.grasp_offset = cc.grasp_above_bottom
    return Sequence(
        "pick",
        [
            MoveTo(above, 0.0, 1.5),
            MoveTo(grasp, 0.0, 1.0),
            Grasp(),
            MoveTo(lifted, None, 1.0),
        ],
    )


def carry_to_base(robot: CapRobot, yaw_deg: float = 0.0) -> MoveTo:
    """Carry the cap over the base, its grip face ``land_height + place_clearance`` above the seat."""
    cc = robot.cc
    axis = robot.fixture["base_axis"]
    z = robot.fixture["seat_z"] + cc.land_height + cc.place_clearance + robot.grasp_offset
    move = MoveTo((axis[0], axis[1], z), yaw_deg, 2.5)
    move.name = "carry_to_base"
    return move


class LowerUntilContact(Skill):
    """Lower the held cap along the base axis until the pad feels it land."""

    name = "lower_until_contact"
    phase = "lower"

    def __init__(self, max_travel: float | None = None, speed: float | None = None):
        self.max_travel = max_travel
        self.speed = speed

    def start(self, robot):
        super().start(robot)
        cc = robot.cc
        self.max_travel = cc.lower_max if self.max_travel is None else self.max_travel
        self.speed = cc.lower_speed if self.speed is None else self.speed
        self.timeout = self.max_travel / self.speed + 1.0
        robot.baseline = robot.shear_along_gravity()  # the cap hangs free in the grasp
        self.z0 = float(robot.pos[2])
        self.count = 0

    def step(self):
        r, cc = self.robot, self.robot.cc
        r.pos[2] -= self.speed * r.dt
        push = r.axial_push()
        self.count = self.count + 1 if push >= cc.land_push else 0
        travel = self.z0 - float(r.pos[2])
        if self.count >= 2:
            r.events.append((r.time, "landed"))
            self.finish(True, landed=True, travel_mm=1e3 * travel, axial_force=push,
                        height_above_seat_mm=1e3 * r.height_above_seat())  # fmt: skip
        elif travel >= self.max_travel:
            self.finish(False, landed=False, travel_mm=1e3 * travel, axial_force=push,
                        height_above_seat_mm=1e3 * r.height_above_seat())  # fmt: skip


class Push(Skill):
    """Press the cap down with a force rising to ``max_force`` [N]; stop early on a click (the force gives way)."""

    name = "push"
    phase = "push"

    def __init__(self, max_force: float | None = None, ramp_time: float | None = None):
        self.max_force = max_force
        self.ramp_time = ramp_time

    def start(self, robot):
        super().start(robot)
        cc = robot.cc
        self.max_force = cc.push_max if self.max_force is None else self.max_force
        self.ramp_time = cc.push_ramp_time if self.ramp_time is None else self.ramp_time
        self.timeout = self.ramp_time + 6.0
        self.z0 = robot.tcp_z()
        self.peak = 0.0
        self.z_at_peak = self.z0
        self.clicked = False
        self.regrip_since: float | None = None
        self.easing_since: float | None = None
        """Time [s, skill clock] since which the push eases off to the follow force: after a click or the ramp."""
        self.z_history = [self.z0] * 5

    def step(self):
        r, cc = self.robot, self.robot.cc
        if self.regrip_since is None:
            r.grip(cc.force_grip)  # squeeze harder, so the cap does not slip up through the fingers
        push = r.axial_push()
        z = r.tcp_z()
        self.z_history = [*self.z_history[1:], z]
        if push > self.peak:
            self.peak, self.z_at_peak = push, z
        if self.easing_since is None:
            s = min(1.0, self.elapsed / self.ramp_time)
            target = cc.follow_push + s * (self.max_force - cc.follow_push)
            # a click: the resistance gives way, and the tool, which leads the cap down with stored force, surges
            # down faster than the feed can move it (0.4 mm in 40 ms against a feed of at most 4 mm/s); or the
            # force collapses
            surge = self.z_history[0] - z >= 0.4e-3
            collapse = push < 0.4 * self.peak and self.z_at_peak - z > 0.2e-3
            if self.peak >= 2.0 and (surge or collapse):
                self.clicked = True
                self.easing_since = self.elapsed
                r.events.append((r.time, "click"))
            elif s >= 1.0 and self.elapsed >= self.ramp_time + 0.2:
                self.easing_since = self.elapsed
        elif self.regrip_since is None:
            # ease the force off, so the arm stores none when the fingers open (it would drop the tool and shove
            # the cap aside)
            target = 0.0
            since = self.elapsed - self.easing_since
            if (abs(push) < 0.3 and since >= 0.4) or since >= 2.5:
                self.result = {"clicked": self.clicked, "peak_force": self.peak, "descent_mm": 1e3 * (self.z0 - z),
                               "height_above_seat_mm": 1e3 * r.height_above_seat()}  # fmt: skip
                self.regrip_since = self.elapsed
                r.open(cc.release_opening)
                r.phase = "release"
        else:
            # the cap slips in the fingers under the push, and the pad's axial reading no longer starts from zero:
            # let go and take the cap again, and zero the reading with the cap resting on the base
            since = self.elapsed - self.regrip_since
            if since >= 0.4:
                r.phase = "grasp"
                if r.grip() and since >= 0.8:
                    r.baseline = r.shear_along_gravity()
                    self.finish(True, **self.result)
            return
        r.follow(target, cc.force_slack)


class Twist(Skill):
    """Turn the held cap in ``direction`` by up to ``max_deg``, pressing it down with the follow force.

    Stops on the first of:

    * ``"hard stop"``: the shear across the finger, in the turning direction, reaches ``hard_stop_shear``;
    * ``"dropped"`` (only with ``stop_on_drop``): the cap loses its support and sinks; the tool stops turning and
      follows it down before reporting;
    * ``"angle"``: the tool has turned ``max_deg``;
    * ``"wrist limit"``: the tool yaw has reached the wrist limit.

    Reports how far the tool turned, how far it went down (a thread advances 2 mm per turn), and the peak shear.
    """

    name = "twist"
    phase = "twist"

    def __init__(self, direction, max_deg: float = 150.0, stop_on_drop: bool = True, rate_deg: float | None = None,
                 stop_shear: float | None = None):  # fmt: skip
        self.direction = direction_of(direction)
        self.max_deg = max_deg
        self.stop_on_drop = stop_on_drop
        self.rate_deg = rate_deg
        self.stop_shear = stop_shear

    def start(self, robot):
        super().start(robot)
        cc = robot.cc
        self.rate = math.radians(cc.turn_rate_deg if self.rate_deg is None else self.rate_deg)
        self.stop_shear = cc.hard_stop_shear if self.stop_shear is None else self.stop_shear
        # room for pauses and for settling after a drop
        self.timeout = 2.0 * math.radians(self.max_deg) / self.rate + 6.0
        self.yaw0 = robot.yaw
        self.z0 = robot.tcp_z()
        self.sign = robot.turning_sign(self.direction)
        self.peak = 0.0
        self.count = 0
        self.lost = 0
        self.z_history = [self.z0] * 30
        self.push_history: list[float] | None = None
        self.ref = 0.0
        self.dropped_at: float | None = None
        self.dropped_deg = 0.0
        self.paused_at: float | None = None
        self.pauses = 0
        self.back = 0
        self.speed = 0.0

    def _turned(self) -> float:
        return self.direction * (self.robot.yaw - self.yaw0)

    def give_up(self):
        self._finish("timeout", ok=False)

    def _finish(self, stop: str, ok: bool = True):
        r = self.robot
        self.finish(ok, stop=stop, direction=direction_name(self.direction), turned_deg=math.degrees(self._turned()),
                    descent_mm=1e3 * (self.z0 - r.tcp_z()), peak_shear=self.peak,
                    height_above_seat_mm=1e3 * r.height_above_seat(), tool_yaw_deg=math.degrees(r.yaw))  # fmt: skip
        if self.dropped_at is not None:
            self.info["dropped_after_deg"] = self.dropped_deg
        if self.pauses:
            self.info["pauses"] = self.pauses

    def step(self):
        r, cc = self.robot, self.robot.cc
        r.grip()
        r.follow(cc.follow_push)
        push = r.axial_push()
        z = r.tcp_z()
        self.z_history = [*self.z_history[1:], z]
        # the axial reading's zero can be a newton or two off after a slip or a regrasp, so the support is judged
        # against the reading's own level over the 0.4 s before the last 0.1 s, not against zero
        self.push_history = [push] * 50 if self.push_history is None else [*self.push_history[1:], push]
        level = float(np.median(self.push_history[:40]))
        if self.dropped_at is not None:
            # stopped turning on a drop: follow the cap down until it rests again (the force is back and the
            # tool has stopped sinking)
            self.back = self.back + 1 if push >= self.ref - 0.4 * cc.follow_push else 0
            still = abs(self.z_history[-10] - z) < 0.05e-3
            settled = self.back >= 5 and still and self.elapsed - self.dropped_at >= 0.3
            if settled or self.elapsed - self.dropped_at >= 2.0:
                self._finish("dropped")
            return
        shear = self.sign * r.torque_shear()
        self.peak = max(self.peak, shear)
        self.count = self.count + 1 if shear >= self.stop_shear else 0
        if self.count >= cc.stop_samples:
            r.events.append((r.time, "hard stop"))
            self._finish("hard stop")
            return
        # a drop: the cap loses its support and the tool sinks after it, faster than any thread draws it down
        # (a thread advances 2 mm per turn). A slot is only about 10 deg wider than a lug, so at the first sign the
        # turn pauses and gives the cap time to sink; if the tool has not sunk 0.5 mm after 0.5 s, or the support
        # comes back, the turn goes on.
        lost = push < level - (1.0 - cc.lost_support) * cc.follow_push and self.elapsed > 0.5
        self.lost = self.lost + 1 if lost else 0
        if self.stop_on_drop:
            # the support goes, or the tool sinks faster than a thread draws it (0.15 mm in 0.1 s against at most
            # 0.05 mm at 90 deg/s)
            sinking = max(self.z_history[-10:]) - z >= 0.15e-3
            if self.paused_at is None and (self.lost >= 2 or sinking) and self.elapsed > 0.2:
                self.paused_at = self.elapsed
                self.pauses += 1
                self.ref = level
            if self.paused_at is not None:
                if max(self.z_history) - z >= 0.5e-3:
                    self.back = 0
                    self.dropped_at = self.elapsed
                    self.dropped_deg = math.degrees(self._turned())
                    r.events.append((r.time, "drop"))
                    return
                self.back = self.back + 1 if push >= self.ref - 0.4 * cc.follow_push else 0
                if self.back >= 3 or self.elapsed - self.paused_at >= 0.5:
                    self.paused_at = None
                    self.speed = 0.0
                else:
                    return
        limit = math.radians(cc.wrist_limit_deg)
        if self._turned() >= math.radians(self.max_deg) - 1e-6:
            self._finish("angle")
            return
        if self.direction * r.yaw >= limit - 1e-6:
            self._finish("wrist limit")
            return
        # ease in over 0.25 s, then turn at the set rate
        self.speed = min(self.rate, self.speed + self.rate * r.dt / 0.25)
        step = min(self.speed * r.dt, math.radians(self.max_deg) - self._turned())
        r.yaw = float(np.clip(r.yaw + self.direction * step, -limit, limit))


class Regrasp(Skill):
    """Let go, turn the tool back by a multiple of 60 deg so the next turn in ``direction`` has the most room,
    and take the cap again."""

    name = "regrasp"
    phase = "release"

    def __init__(self, direction):
        self.direction = direction_of(direction)
        self.timeout = 8.0

    def start(self, robot):
        super().start(robot)
        cc = robot.cc
        limit = cc.wrist_limit_deg - 5.0
        yaw = math.degrees(robot.yaw)
        # the furthest yaw on the far side that keeps the grip on the hexagon's flats
        k = math.floor((limit + self.direction * yaw) / HEX_STEP_DEG)
        self.target = yaw - self.direction * k * HEX_STEP_DEG
        self.stage = "ease"
        self.stage_t = self.elapsed

    def step(self):
        r = self.robot
        t = self.elapsed - self.stage_t
        if self.stage == "ease":
            # take the axial force off first, so the arm stores none when the fingers open
            r.follow(0.0)
            if (abs(r.axial_push()) < 0.3 and t >= 0.2) or t >= 1.0:
                self.stage, self.stage_t = "release", self.elapsed
                r.open(r.cc.release_opening)
        elif self.stage == "release" and t >= 0.5:
            self.stage, self.stage_t = "return", self.elapsed
            self.move = Move(r.pos.copy(), r.pos.copy(), r.yaw, math.radians(self.target), 1.5)
            r.phase = "move"
        elif self.stage == "return":
            r.pos, r.yaw = self.move.at(t)
            if t >= self.move.duration:
                self.stage, self.stage_t = "grasp", self.elapsed
                r.grip_established = False
                r.grip_ok_time = 0.0
                r.phase = "grasp"
        elif self.stage == "grasp":
            if r.grip() and t >= 0.4:
                # the cap rests on the base and the tool does not press: this is the zero of the axial reading
                r.baseline = r.shear_along_gravity()
                self.finish(True, tool_yaw_deg=math.degrees(r.yaw), pad_force=r.pad_force())
            elif t >= 3.0:
                self.finish(False, stop="no grip", tool_yaw_deg=math.degrees(r.yaw), pad_force=r.pad_force())


class PullTest(Skill):
    """Raise the tool to pull on the cap with ``force`` [N]; a fastened cap holds the tool back, a loose one comes up.

    The pull is measured from the pad's reading at the start, not from its zero, which a slip in the grip can
    leave a newton or two off. The tool rises at ``feed_max`` while the pull is below ``force``, by at most
    ``pull_max_lift``; it then goes back down to where it started (a loose cap rests on its support again) and
    eases the force off.
    """

    name = "pull_test"
    phase = "pull"

    def __init__(self, force: float | None = None, duration: float = 1.5):
        self.force = force
        self.duration = duration
        self.timeout = duration + 4.5

    def start(self, robot):
        super().start(robot)
        self.force = robot.cc.pull_force if self.force is None else self.force
        self.z0 = robot.tcp_z()
        self.readings: list[float] = []
        self.f0 = None
        self.lift = 0.0
        self.max_pull = 0.0
        self.stage = "zero"
        self.since = 0.0

    def step(self):
        r, cc = self.robot, self.robot.cc
        settled = r.grip(cc.force_grip)
        if self.stage == "zero":  # hold still, squeeze, and take the starting reading once the grip has settled
            if settled:
                self.readings.append(r.axial_push())
            if len(self.readings) >= 10 or self.elapsed >= 1.0:
                self.f0 = float(np.mean(self.readings[-5:] or [r.axial_push()]))
                self.stage, self.since = "pull", self.elapsed
            return
        if self.stage == "pull":
            pull = self.f0 - r.axial_push()
            self.max_pull = max(self.max_pull, pull)
            self.lift = max(self.lift, r.tcp_z() - self.z0)
            if pull < self.force:
                r.pos[2] = min(r.pos[2] + cc.feed_max * r.dt, r.tcp_z() + cc.force_slack)
            if self.elapsed - self.since >= self.duration or self.lift >= cc.pull_max_lift:
                self.stage, self.since = "return", self.elapsed
            return
        if self.stage == "return":
            # put a loose cap back where it was: lower the tool to its starting height (by height, not by force:
            # a hanging 40 g cap reads within half a newton of resting)
            r.pos[2] = max(r.pos[2] - cc.feed_max * r.dt, r.tcp_z() - cc.force_slack)
            if r.tcp_z() <= self.z0 + 0.05e-3 or self.elapsed - self.since >= 1.5:
                self.stage, self.since = "ease", self.elapsed
            return
        r.follow(0.0, cc.force_slack)  # ease off before anything lets go
        if self.elapsed - self.since >= 0.4:
            held = self.lift < 0.5 * cc.pull_max_lift and self.max_pull >= 0.8 * self.force
            self.finish(True, held=held, lift_mm=1e3 * self.lift, max_pull=self.max_pull,
                        height_above_seat_mm=1e3 * r.height_above_seat())  # fmt: skip


def retreat(robot: CapRobot) -> Sequence:
    """Open fully and move the tool up and away."""
    up = robot.pos + np.array([0.0, 0.0, robot.cc.retreat_height])
    return Sequence("retreat", [Release(robot.gc.open_width, wait=0.4), MoveTo(up, None, 1.5, phase="retreat")])
