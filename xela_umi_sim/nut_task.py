# SPDX-License-Identifier: Apache-2.0
"""Nut-threading task: scripted motion, with every decision that depends on contact taken from the pad.

The arm picks the nut from a stand, lowers it onto the bolt until the pad feels it land, then turns it
with repeated grasps. While turning, the tool follows the nut down the thread by keeping a small axial
force on the pad, and the task ends when the shear across the finger says the nut has gone tight.

Tactile signals used (sensing pad only):

* axial force: shear along gravity, relative to the value while the nut hangs free in the grasp;
* tightening torque: shear across the finger (sensor x). With the pads on two opposite flats, a torque
  about the bolt axis is carried almost entirely by this shear (measured: 94 %).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from .config import Config, default_config
from .controller import GRIPPER_DOWN, ArmIK, PhaseResult, min_jerk
from .nut_scene import NutScene, build_nut_scene
from .sim import Sim
from .xela_pad import quat_to_matrix, sensor_pose_world

logger = logging.getLogger("xela_umi_sim")


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """End-effector orientation ``(x, y, z, w)`` of a top-down grasp turned by ``yaw`` about world z."""
    s, c = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
    x, y, z, w = GRIPPER_DOWN
    return (c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z)


def body_yaw(q: np.ndarray) -> float:
    """Yaw of a body transform ``(px, py, pz, qx, qy, qz, qw)`` about world z [rad]."""
    x, y, z, w = q[3:7]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


@dataclass
class Move:
    """Min-jerk move of the tool between two poses."""

    p0: np.ndarray
    p1: np.ndarray
    yaw0: float
    yaw1: float
    duration: float

    def at(self, elapsed: float) -> tuple[np.ndarray, float]:
        s = min_jerk(elapsed / self.duration) if self.duration > 0.0 else 1.0
        return self.p0 + s * (self.p1 - self.p0), self.yaw0 + s * (self.yaw1 - self.yaw0)


class NutController:
    """State machine of the nut-threading task.

    Args:
        scene: Scene from :func:`xela_umi_sim.nut_scene.build_nut_scene`.
        sim: Simulation harness of that scene.
    """

    def __init__(self, scene: NutScene, sim: Sim):
        self.scene = scene
        self.sim = sim
        self.cfg = cfg = scene.cfg
        self.nc = nc = cfg.nut
        self.gc = cfg.gripper
        self.ik = ArmIK(cfg, scene.tcp_offset)
        self.dt = cfg.control_every * cfg.contact.dt
        self.sensor_pad = next(p for p in scene.pads if p.sensing)

        half_stroke = math.radians(0.5 * nc.stroke_deg)
        self.yaw_start = half_stroke
        """Tool yaw at the start of every stroke [rad]; tightening turns toward negative yaw."""
        self.yaw_end = -half_stroke
        grasp = np.array(scene.nut_start) + np.array([0.0, 0.0, nc.grasp_above_bottom - 0.5 * nc.nut_height])
        above = grasp + np.array([0.0, 0.0, nc.approach_height])
        lifted = grasp + np.array([0.0, 0.0, nc.lift_height])
        place = np.array(
            [scene.bolt_axis[0], scene.bolt_axis[1], scene.bolt_top_z + nc.place_clearance + nc.grasp_above_bottom]
        )
        home = np.array(cfg.base_position) + np.array(cfg.demo.home_tcp_offset)
        self.moves = {
            "home": Move(home, home, 0.0, 0.0, 0.5),
            "pre-grasp": Move(home, above, 0.0, 0.0, 1.5),
            "descend": Move(above, grasp, 0.0, 0.0, 1.0),
            "lift": Move(grasp, lifted, 0.0, 0.0, 1.0),
            "transport": Move(lifted, place, 0.0, self.yaw_start, 2.5),
        }
        self.phase = "home"
        self.phase_start = 0.0
        self.results: list[PhaseResult] = []
        self.done = False
        self.pos = home.copy()
        self.yaw = 0.0
        self.opening_cmd = self.gc.open_width
        self.grip_established = False
        self.grip_ok_time = 0.0
        self.stroke = 0
        self.baseline = 0.0
        """Shear along gravity on the sensing pad with no axial load on the nut [N]."""
        self.count = 0
        self.lower_start = 0.0
        self.events: list[tuple[float, str]] = []
        self.tight: dict | None = None
        self.landing: dict | None = None
        self.peak_shear = 0.0
        """Largest shear across the finger seen while turning, before the tight signal [N]."""
        self.tq: dict = {}
        self.torque_pending = False
        self.ff_last = np.zeros(len(scene.arm_q))
        self.torque_result: dict | None = None
        self.q_ik = self.ik.solve(home, yaw_quat(0.0), iterations=200)
        kp = scene.model.joint_target_ke.numpy()[scene.arm_qd]
        kd = scene.model.joint_target_kd.numpy()[scene.arm_qd]
        self.ff_time = kd / kp + cfg.arm.feedforward_lead if cfg.arm.velocity_feedforward else np.zeros(len(kp))

    # ------------------------------------------------------------------ measurements
    @property
    def phase_id(self) -> int:
        return self.nc.phase_names.index(self.phase)

    def home_configuration(self) -> dict[int, float]:
        """Joint coordinates of the start pose, keyed by ``joint_q`` index."""
        q = {index: float(value) for index, value in zip(self.scene.arm_q, self.q_ik, strict=True)}
        q[self.scene.left_q] = q[self.scene.right_q] = self.scene.opening_to_q(self.gc.open_width)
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
        """Total normal force on the sensing pad [N]."""
        return float(self.sim.tactile[0, :, 2].sum())

    def shear_along_gravity(self) -> float:
        """Shear on the sensing pad along gravity [N]; positive when the nut hangs from the pad."""
        _, r_ws = sensor_pose_world(self.sensor_pad, self.sim.body_q())
        gravity_s = -r_ws[2, :]
        total = self.sim.tactile[0].astype(np.float64).sum(axis=0)
        sc = self.cfg.sensor
        return float(total[0] * sc.sign_x * gravity_s[0] + total[1] * sc.sign_y * gravity_s[1])

    def axial_push(self) -> float:
        """Force with which the nut is pressed onto the bolt, as felt by the sensing pad [N]."""
        return self.baseline - self.shear_along_gravity()

    def torque_shear(self) -> float:
        """Shear across the finger on the sensing pad [N]: the pad's share of the turning torque."""
        return float(self.cfg.sensor.sign_x * self.sim.tactile[0, :, 0].sum())

    # ------------------------------------------------------------------ state machine
    def _next(self, name: str, ok: bool = True, detail: str = "") -> None:
        t = self.sim.time
        self.results.append(PhaseResult(self.phase, self.phase_start, t, ok, detail))
        if not ok:
            logger.warning("phase '%s' did not meet its condition: %s", self.phase, detail)
        self.phase, self.phase_start, self.count = name, t, 0

    def _grip(self, target: float | None = None) -> bool:
        """Close on the nut and trim the opening to a grip force [N] (default ``gripper.grip_force``).
        True once the force has settled."""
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

    def tool_yaw(self) -> float:
        """Yaw of the tool about world z [rad], from its closing axis (world +y at yaw 0)."""
        closing = quat_to_matrix(self.sim.body_q()[self.scene.ee_body][3:7])[:, 1]
        return math.atan2(-float(closing[0]), float(closing[1]))

    def _start_torque(self, t: float) -> None:
        self.sim.set_impratio(self.nc.torque_impratio)
        body_q = self.sim.body_q()
        self.tq = {
            "step": "squeeze",
            "step_start": t,
            "sign": self._tightening_sign(),
            "yaw_at_tight": self.yaw,
            "hold_start": None,
            "shear": [],
            "normal": [],
            "nut_yaw0": None,
            "tool_yaw0": None,
            "nut_yaw_tight": body_yaw(body_q[self.scene.nut_body]),
        }

    def _tightening_sign(self) -> float:
        """Sign of the sensing pad's shear-x reading when the tool tightens the nut (turns toward negative yaw).

        The pad moves along -yaw about the bolt axis; the nut's friction on the pad opposes that motion, and the
        readout reports the force on the pad along sensor x times ``sensor.sign_x``.
        """
        p_s, r_ws = sensor_pose_world(self.sensor_pad, self.sim.body_q())
        radial = np.array([p_s[0] - self.scene.bolt_axis[0], p_s[1] - self.scene.bolt_axis[1], 0.0])
        pad_velocity = np.array([radial[1], -radial[0], 0.0])  # (-z) x radial
        return 1.0 if self.cfg.sensor.sign_x * float(-pad_velocity @ r_ws[:, 0]) > 0.0 else -1.0

    def _follow_thread(self) -> None:
        """Move the tool along the bolt to keep the axial force on the pad at ``push_target``."""
        nc = self.nc
        feed = nc.feed_gain * (nc.push_target - self.axial_push())
        self.pos[2] -= float(np.clip(feed, -nc.feed_max, nc.feed_max)) * self.dt
        # if the tool is blocked, do not let the command run away from where the tool actually is
        tcp, _ = self.tcp_pose()
        self.pos[2] = float(np.clip(self.pos[2], tcp[2] - 1.0e-3, tcp[2] + 1.0e-3))

    def _torque_step(self, t: float) -> None:
        """Torque the seated nut: squeeze, turn on to the target shear, hold it, ease off."""
        nc, gc, tq = self.nc, self.gc, self.tq
        self._follow_thread()  # the nut still advances a little, and settles into the seat under the torque
        in_step = t - tq["step_start"]
        mag = tq["sign"] * self.torque_shear()  # shear in the tightening direction [N]
        rate = 0.0
        if tq["step"] == "squeeze":
            # raise the grip force with the shear eased to zero: the pads have usually crept a little on the flats
            # when the nut went tight, and squeezing harder turns the nut square to them again
            s = min(1.0, in_step / nc.torque_squeeze_time)
            self._grip(gc.grip_force + s * (nc.torque_grip_force - gc.grip_force))
            rate = nc.torque_gain * (0.0 - mag)
            if s >= 1.0:
                tq["step"], tq["step_start"] = "wind", t
                tq["yaw_wind_start"] = self.yaw
                tq["integral"] = 0.0
        elif tq["step"] in ("wind", "hold"):
            self._grip(nc.torque_grip_force)
            error = nc.torque_target_shear - mag
            tq["integral"] = float(
                np.clip(tq["integral"] + error * self.dt, -nc.torque_integral_max, nc.torque_integral_max)
            )
            rate = nc.torque_gain * error + nc.torque_ki * tq["integral"]
            tq["above"] = tq.get("above", 0) + 1 if mag >= 0.9 * nc.torque_target_shear else 0
            if tq["step"] == "wind" and (tq["above"] >= 3 or in_step >= nc.torque_wind_timeout):
                body_q = self.sim.body_q()
                tq.update(step="hold", step_start=t, hold_start=t, reached=tq["above"] >= 3)
                tq["nut_yaw0"] = body_yaw(body_q[self.scene.nut_body])
                tq["tool_yaw0"] = self.tool_yaw()
                self.events.append((t, "torque on"))
            elif tq["step"] == "hold":
                tq["shear"].append(mag)
                tq["normal"].append(self.pad_force())
                if in_step >= nc.torque_hold:
                    self._finish_torque(t)
        elif tq["step"] == "relax":
            # first take the shear off at full grip, so the pads cannot slip while torque is still stored
            s = min(1.0, in_step / nc.torque_relax_time)
            self._grip(nc.torque_grip_force)
            rate = nc.torque_gain * ((1.0 - s) * nc.torque_target_shear - mag)
            if s >= 1.0:
                tq["step"], tq["step_start"] = "ungrip", t
        elif tq["step"] == "ungrip":
            s = min(1.0, in_step / nc.torque_ungrip_time)
            self._grip(nc.torque_grip_force + s * (gc.grip_force - nc.torque_grip_force))
            rate = nc.torque_gain * (0.0 - mag)
            if s >= 1.0:
                self.sim.set_impratio(self.cfg.contact.impratio)
                self._next("tight", self.torque_result["reached"], self.torque_result["detail"])
        rate = float(np.clip(rate, -nc.torque_max_rate, nc.torque_max_rate))
        if tq["step"] == "squeeze":
            floor = math.radians(-170.0)
            self.yaw = max(self.yaw - rate * self.dt, floor)
            return
        # tightening turns toward negative yaw; never further than the slip guard or the wrist allows
        floor = max(tq.get("yaw_wind_start", self.yaw) - math.radians(nc.torque_max_wind_deg), math.radians(-170.0))
        self.yaw = max(self.yaw - rate * self.dt, floor)

    def _finish_torque(self, t: float) -> None:
        nc, tq = self.nc, self.tq
        body_q = self.sim.body_q()
        wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi  # noqa: E731
        nut_turn = -math.degrees(wrap(body_yaw(body_q[self.scene.nut_body]) - tq["nut_yaw0"]))
        tool_turn = -math.degrees(wrap(self.tool_yaw() - tq["tool_yaw0"]))
        shear = np.abs(np.array(tq["shear"]))
        self.torque_result = {
            "reached": bool(tq["reached"]),
            "hold_start": float(tq["hold_start"]),
            "hold_end": float(t),
            "target_shear": nc.torque_target_shear,
            "mean_shear": float(shear.mean()),
            "min_shear": float(shear.min()),
            "max_shear": float(shear.max()),
            "mean_normal": float(np.mean(tq["normal"])),
            "nut_turn_during_hold_deg": nut_turn,
            "tool_turn_during_hold_deg": tool_turn,
            "detail": f"held {shear.mean():.1f} N shear (min {shear.min():.1f}) for {t - tq['hold_start']:.2f} s "
            f"at {np.mean(tq['normal']):.1f} N grip; nut turned {nut_turn:+.1f} deg, tool {tool_turn:+.1f} deg",
        }
        self.events.append((t, "torque off"))
        self.tq.update(step="relax", step_start=t)

    def update(self) -> tuple[np.ndarray, float]:
        """Advance by one control period. Returns arm joint targets [rad] and the carriage target [m]."""
        nc, gc = self.nc, self.gc
        t = self.sim.time
        elapsed = t - self.phase_start
        phase = self.phase

        if phase in self.moves:
            move = self.moves[phase]
            self.pos, self.yaw = move.at(elapsed)
            if elapsed >= move.duration:
                tcp, _ = self.tcp_pose()
                error = 1e3 * float(np.linalg.norm(tcp - move.p1))
                if phase == "transport":
                    self.baseline = self.shear_along_gravity()
                    self.lower_start = float(self.pos[2])
                following = {"home": "pre-grasp", "pre-grasp": "descend", "descend": "close", "lift": "transport",
                             "transport": "lower"}[phase]  # fmt: skip
                self._next(following, error < 1.5, f"tcp error {error:.2f} mm")
        elif phase in ("close", "regrasp"):
            if self._grip() and elapsed >= 0.4:
                detail = f"pad force {self.pad_force():.2f} N, opening {1e3 * self.opening():.2f} mm"
                if phase == "close":
                    self._next("lift", True, detail)
                else:
                    self.baseline = self.shear_along_gravity() + nc.push_target  # the nut rests on the thread now
                    if self.torque_pending:
                        self.torque_pending = False
                        self._start_torque(t)
                        self._next("torque", True, detail)
                    else:
                        self._next("turn", True, detail)
            elif elapsed >= 3.0:
                self._next("lift" if phase == "close" else "turn", False, f"pad force {self.pad_force():.2f} N")
        elif phase == "lower":
            # guarded: go down until the pad feels the nut land on the bolt
            self.pos[2] -= nc.lower_speed * self.dt
            push = self.axial_push()
            self.count = self.count + 1 if push >= nc.land_push else 0
            travel = self.lower_start - float(self.pos[2])
            if self.count >= 2:
                self.landing = {"time": t, "push": push, "travel": travel}
                self.events.append((t, "landed"))
                self._next("turn", True, f"landed after {1e3 * travel:.1f} mm, axial force {push:.2f} N")
            elif travel >= nc.lower_max:
                self._next("turn", False, f"no landing felt within {1e3 * nc.lower_max:.0f} mm")
        elif phase == "turn":
            s = min_jerk(elapsed / nc.stroke_time)
            self.yaw = self.yaw_start + s * (self.yaw_end - self.yaw_start)
            # follow the nut down the thread: keep a small axial force on the pad
            self._follow_thread()
            shear = self.torque_shear()
            self.peak_shear = max(self.peak_shear, abs(shear))
            self.count = self.count + 1 if abs(shear) >= nc.tight_shear else 0
            turned = self.stroke * nc.stroke_deg + math.degrees(self.yaw_start - self.yaw)
            if nc.tactile_stop and self.count >= nc.tight_samples:
                self.tight = {"time": t, "shear": shear, "stroke": self.stroke + 1, "turned_deg": turned, "by": "touch"}
                self.events.append((t, "tight"))
                detail = f"shear {shear:+.2f} N after {turned:.0f} deg (stroke {self.stroke + 1})"
                if nc.torque_up:
                    # torque from a fresh grasp at the start of a stroke: the nut may still turn tens of degrees
                    # while the shear builds, more than is left of the stroke when the nut goes tight
                    self.torque_pending = True
                    self._next("release", True, detail)
                else:
                    self._next("tight", True, detail)
            elif not nc.tactile_stop and turned >= nc.blind_turn_deg:
                self.tight = {"time": t, "shear": shear, "stroke": self.stroke + 1, "turned_deg": turned, "by": "count"}
                self.events.append((t, "turn count reached"))
                self._next("tight", True, f"stopped by turn count at {turned:.0f} deg, shear {shear:+.2f} N")
            elif elapsed >= nc.stroke_time:
                self.stroke += 1
                detail = f"stroke {self.stroke}: peak shear {shear:+.2f} N, axial {self.axial_push():.2f} N"
                if self.stroke >= nc.max_strokes:
                    self._next("tight", False, "not tight after the last stroke")
                else:
                    self._next("release", True, detail)
        elif phase == "release":
            ease = nc.torque_relax_time if self.torque_pending else 0.0
            if elapsed < ease:
                # the nut has just gone tight: take the shear off before letting go
                mag = self._tightening_sign() * self.torque_shear()
                rate = float(np.clip(nc.torque_gain * (0.0 - mag), -nc.torque_max_rate, nc.torque_max_rate))
                self.yaw = max(self.yaw - rate * self.dt, math.radians(-170.0))
            else:
                self.opening_cmd = nc.release_opening
                self.grip_established = False
                self.grip_ok_time = 0.0
            if elapsed >= ease + 0.5:
                self.return_from = self.yaw
                self._next("return", self.pad_force() < 0.1, f"pad force {self.pad_force():.2f} N")
        elif phase == "return":
            s = min_jerk(elapsed / nc.return_time)
            self.yaw = self.return_from + s * (self.yaw_start - self.return_from)
            if elapsed >= nc.return_time:
                self._next("regrasp", True, "")
        elif phase == "torque":
            self._torque_step(t)
        elif phase == "tight":
            # stop turning, let go, and see that the nut stays
            if elapsed >= 0.3:
                self.opening_cmd = gc.open_width
                self.grip_established = False
            if elapsed >= 1.0:
                self.retreat_from = self.pos.copy()
                self._next("retreat", self.tight is not None, "released")
        elif phase == "retreat":
            s = min_jerk(elapsed / 1.5)
            self.pos = self.retreat_from + s * np.array([0.0, 0.0, nc.retreat_height])
            if elapsed >= 1.5:
                self.results.append(PhaseResult(phase, self.phase_start, t, True, "done"))
                self.done = True

        if phase in ("home", "pre-grasp", "descend"):
            self.opening_cmd = gc.open_width
        q_previous = self.q_ik
        self.q_ik = self.ik.solve(self.pos, yaw_quat(self.yaw), iterations=self.cfg.demo.ik_iterations)
        feedforward = self.ff_time * (self.q_ik - q_previous) / self.dt
        if self.phase in ("torque", "tight"):
            # in firm contact the feedforward must not jump: when the tool stops turning, a sudden drop of the
            # velocity feedforward snaps the wrist back by about a degree and reverses the shear on the pad
            blend = 1.0 - math.exp(-self.dt / self.nc.torque_feedforward_tau)
            feedforward = self.ff_last + blend * (feedforward - self.ff_last)
        self.ff_last = feedforward
        self.opening_cmd = min(max(self.opening_cmd, gc.opening_min), gc.opening_max)
        return self.q_ik + feedforward, self.scene.opening_to_q(self.opening_cmd)


def run_nut_episode(cfg: Config | None = None, record_frames: bool = True, max_time: float = 90.0):
    """Simulate the nut-threading task and log it.

    Args:
        cfg: Package configuration; defaults to :func:`default_config` with the task's contact settings.
        record_frames: Whether to keep the body poses of every video frame.
        max_time: Safety limit on simulated time [s].

    Returns:
        A :class:`xela_umi_sim.run_demo.Episode`.
    """
    from .run_demo import Episode, package_versions  # noqa: PLC0415

    cfg = cfg or nut_config()
    nc = cfg.nut
    wall0 = time.perf_counter()
    scene = build_nut_scene(cfg)
    sim = Sim(scene)
    ctrl = NutController(scene, sim)
    sim.set_configuration(ctrl.home_configuration())

    n_control = cfg.control_every
    targets_q = [*scene.arm_q, scene.left_q]
    q_next = np.array([sim.joint_target()[i] for i in targets_q], dtype=np.float64)
    q_prev = q_next.copy()
    frame_dt_steps = 1.0 / (cfg.video.fps * cfg.contact.dt)
    keys = ("t", "tactile_forces", "phase_id", "t_control", "gripper_width", "gripper_command", "ee_pose", "tcp_target",
            "yaw_command", "peg_pose", "nut_turns", "axial_push", "torque_shear", "phase_id_control", "contact_count",
            "solver_contact_count", "frame_t", "frame_step", "frame_body_q", "frame_phase_id", "frame_tactile_index")  # fmt: skip
    log: dict[str, list] = {k: [] for k in keys}
    next_frame = 0
    nut = scene.nut_body
    yaw_prev = body_yaw(sim.body_q()[nut])
    turned = 0.0  # tightening angle of the nut [rad], positive when tightening (toward negative yaw)
    seat_turned, seat_yaw_prev = 0.0, yaw_prev
    dropped_steps = 0

    while not ctrl.done and sim.time < max_time:
        k = sim.step_count % n_control
        if k == 0:
            arm_target, carriage_target = ctrl.update()
            if ctrl.done:
                break
            q_prev = q_next
            q_next = np.append(arm_target, carriage_target)
            body_q = sim.body_q()
            tcp, _ = ctrl.tcp_pose()
            yaw = body_yaw(body_q[nut])
            turned -= (yaw - yaw_prev + math.pi) % (2.0 * math.pi) - math.pi
            yaw_prev = yaw
            log["t_control"].append(sim.time)
            log["gripper_width"].append(ctrl.opening())
            log["gripper_command"].append(ctrl.opening_cmd)
            log["ee_pose"].append(np.concatenate([tcp, body_q[scene.ee_body][3:7]]))
            log["tcp_target"].append(ctrl.pos.copy())
            log["yaw_command"].append(ctrl.yaw)
            log["peg_pose"].append(body_q[nut].copy())
            log["nut_turns"].append(turned / (2.0 * math.pi))
            log["axial_push"].append(ctrl.axial_push())
            log["torque_shear"].append(ctrl.torque_shear())
            log["phase_id_control"].append(ctrl.phase_id)
            n_pipeline = sim.contact_count()
            n_solver = int(sim.solver.mjw_data.nacon.numpy()[0])
            dropped_steps += int(n_solver < n_pipeline)
            log["contact_count"].append(n_pipeline)
            log["solver_contact_count"].append(n_solver)
        if sim.step_count >= round(next_frame * frame_dt_steps):
            log["frame_t"].append(sim.time)
            log["frame_step"].append(sim.step_count)
            log["frame_phase_id"].append(ctrl.phase_id)
            log["frame_tactile_index"].append(max(0, len(log["t"]) - 1))
            if record_frames:
                log["frame_body_q"].append(sim.body_q().copy())
            next_frame += 1
        if nc.thread == "none":
            # stand-in for the seat, applied every step: a damped spring that resists tightening beyond a set
            # number of turns, only while the nut is held (a real thread keeps its torque by friction)
            body = sim.body_q()[nut]
            yaw = body_yaw(body)
            seat_turned -= (yaw - seat_yaw_prev + math.pi) % (2.0 * math.pi) - math.pi
            seat_yaw_prev = yaw
            over = seat_turned - 2.0 * math.pi * nc.virtual_seat_turns
            torque = 0.0
            if over > 0.0 and ctrl.pad_force() > 1.0:
                spin = float(sim.state.body_qd.numpy()[nut][5])
                torque = nc.virtual_seat_stiffness * over - nc.virtual_seat_damping * spin
                torque = min(max(torque, 0.0), 1.0)
            sim.set_body_force(nut, torque=(0.0, 0.0, torque))
        sim.set_joint_target(targets_q, q_prev + (k + 1) / n_control * (q_next - q_prev))
        if sim.step():
            log["t"].append(sim.time)
            log["tactile_forces"].append(sim.tactile.copy())
            log["phase_id"].append(ctrl.phase_id)

    arrays = {key: np.asarray(values) for key, values in log.items() if values}
    arrays["tactile_forces"] = arrays["tactile_forces"].astype(np.float32)
    assert arrays["tactile_forces"].shape[1:] == (cfg.sensor.n_sensors, 16, 3)
    body_q = sim.body_q()
    nut_bottom = float(body_q[nut][2] - 0.5 * nc.nut_height)
    rot = quat_to_matrix(body_q[nut][3:7])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rot[2, 2])))))
    seated = abs(nut_bottom - scene.seat_z) < 0.5e-3
    torqued = not (nc.tactile_stop and nc.torque_up) or bool(ctrl.torque_result and ctrl.torque_result["reached"])
    if nc.thread == "mesh":
        success = bool(ctrl.tight is not None and seated and tilt < 2.0 and ctrl.done and torqued)
    else:
        # nothing holds the stand-in nut on its post once it is released, so only the sequence counts
        success = bool(ctrl.tight is not None and ctrl.done and torqued)
    meta = {
        "task": "nut threading",
        "thread": nc.thread,
        "phase_names": list(nc.phase_names),
        "events": [[float(t), label] for t, label in ctrl.events],
        "landing": ctrl.landing,
        "tight": ctrl.tight,
        "torque_up": ctrl.torque_result,
        "result": {
            "success": success,
            "nut_turns": turned / (2.0 * math.pi),
            "nut_bottom_above_seat_mm": 1e3 * (nut_bottom - scene.seat_z),
            "nut_tilt_deg": tilt,
            "strokes": ctrl.stroke + (1 if ctrl.tight else 0),
            "peak_torque_shear_N": ctrl.peak_shear,
            "tool_turned_deg": ctrl.tight["turned_deg"] if ctrl.tight else ctrl.stroke * nc.stroke_deg,
            "stopped_by": ctrl.tight["by"] if ctrl.tight else "stroke limit",
            "steps_with_contacts_dropped_by_the_solver": dropped_steps,
        },
        "phases": [vars(r) for r in ctrl.results],
        "simulated_time": sim.time,
        "device": str(scene.model.device),
        "versions": package_versions(),
    }
    episode = Episode(cfg=cfg, scene=scene, success=success, phase_results=ctrl.results, arrays=arrays, meta=meta)
    episode.wall_time = time.perf_counter() - wall0
    return episode


def nut_config() -> Config:
    """Default configuration with the contact settings the nut task was developed with."""
    cfg = default_config()
    con = cfg.contact
    con.model = "newton"
    con.force_impedance = 0.5
    con.skin_ke = 1000.0
    con.skin_kd = 40.0
    # a stiffer gripper servo: with the default gain the squeeze tops out near 22 N, too little to torque the nut
    cfg.arm.gripper_kp = 8000.0
    cfg.arm.gripper_kd = 170.0
    # the nut weighs 33 g: with the default rigid gains it jitters and drifts on the stand
    con.stiff_ke = 2000.0
    con.stiff_kd = 20.0
    con.nconmax = 1500
    con.njmax = 6000
    # video: the close-up turns with the tool, so it keeps looking between the fingers at the nut
    vc = cfg.video
    vc.camera_pos_offset = (0.86, -0.52, 0.46)
    vc.camera_target_offset = (0.18, 0.0, 0.15)
    vc.inset_eye_offset = (0.20, 0.0, 0.05)
    vc.inset_follow_yaw = True
    vc.inset_fov_deg = 16.0
    vc.normal_scale = 6.0
    vc.shear_scale = 2.0
    vc.plot_shear_max = 20.0
    vc.plot_normal_max = 40.0
    return cfg


def summarize_nut(episode) -> str:
    """Phase table and result of a nut episode."""
    lines = [f"{'phase':12s} {'t0':>6s} {'t1':>6s}  ok   detail"]
    for r in episode.phase_results:
        lines.append(f"{r.name:12s} {r.start:6.2f} {r.end:6.2f}  {'yes' if r.success else 'NO ':3s}  {r.detail}")
    res = episode.meta["result"]
    lines.append(
        f"success: {res['success']}; nut turned {res['nut_turns']:.2f} turns, bottom {res['nut_bottom_above_seat_mm']:+.2f} mm "
        f"from the seat, tilt {res['nut_tilt_deg']:.2f} deg, {res['strokes']} strokes; "
        f"simulated {episode.meta['simulated_time']:.1f} s in {episode.wall_time:.0f} s"
    )
    return "\n".join(lines)
