# SPDX-License-Identifier: Apache-2.0
"""Cap task: close a cap whose fastening is hidden, by touch.

A cap is one of five classes: a right- or left-hand thread, a twist-lock that locks clockwise or
counter-clockwise, or a snap. All look the same. The robot learns which one it holds only from what the skills
(:mod:`xela_umi_sim.cap_skills`) feel: a push that clicks, a twist that drops the cap into slots, a twist that
draws it down a thread, or nothing.

:class:`CapSession` runs one skill at a time and returns its report; it is what a decision-maker drives.
:func:`expert_strategy` is a scripted decision tree over those reports; :func:`fixed_script` runs the same skills
in a fixed order with no decisions, for comparison. The episode is scored by
:func:`xela_umi_sim.cap_hidden.verify`, which reads the true state.
"""

from __future__ import annotations

import time

import numpy as np

from .cap_hidden import CapSpec, sample_spec, spec_for, verify
from .cap_mechanism import CapMechanism
from .cap_scene import build_cap_scene, cap_config
from .cap_skills import (
    CapRobot,
    LowerUntilContact,
    PullTest,
    Push,
    Regrasp,
    Release,
    Skill,
    Twist,
    carry_to_base,
    direction_name,
    pick,
    retreat,
)
from .config import Config
from .sim import Sim

STRATEGIES = (
    "expert", "push", "turn-cw", "turn-ccw", "push+turn-cw", "push+turn-ccw", "push+turn-cw+turn-ccw",
    "push+turn-ccw+turn-cw",
)  # fmt: skip
"""The expert, and fixed scripts named by their steps in order."""
FIXED_TURN_DEG = 630.0
"""How far a fixed script turns at most before giving up on a stop [deg]: a thread needs about 560."""


class CapSession:
    """The cap task's simulation, stepped one skill at a time.

    Args:
        spec: Hidden fastening of the cap; ``None`` draws one from ``seed``.
        cfg: Configuration; defaults to :func:`xela_umi_sim.cap_scene.cap_config`.
        seed: Seed for drawing the cap when ``spec`` is ``None``.
        record_frames: Whether to keep the body poses of every video frame.
        max_time: Simulated time after which every skill gives up [s].
    """

    def __init__(self, spec: CapSpec | None = None, cfg: Config | None = None, seed: int = 0,
                 record_frames: bool = False, max_time: float = 150.0):  # fmt: skip
        self.wall0 = time.perf_counter()
        self.cfg = cfg = cfg or cap_config()
        self.spec = spec or sample_spec(cfg, seed)
        self.scene = build_cap_scene(cfg, self.spec)
        self.sim = Sim(self.scene)
        self.mechanism = CapMechanism(self.scene, self.spec)
        self.sim.step_hooks.append(self.mechanism)
        self.robot = CapRobot(self.scene, self.sim)
        self.sim.set_configuration(self.robot.home_configuration())
        self.record_frames = record_frames
        self.max_time = max_time
        sc = self.scene
        self.targets_q = [*sc.arm_q, sc.left_q]
        self.q_next = np.array([self.sim.joint_target()[i] for i in self.targets_q], dtype=np.float64)
        self.q_prev = self.q_next.copy()
        self.frame_dt_steps = 1.0 / (cfg.video.fps * cfg.contact.dt)
        self.next_frame = 0
        keys = ("t", "tactile_forces", "phase_id", "t_control", "gripper_width", "gripper_command", "ee_pose",
                "tcp_target", "yaw_command", "peg_pose", "axial_push", "torque_shear", "phase_id_control",
                "frame_t", "frame_step", "frame_body_q", "frame_phase_id", "frame_tactile_index")  # fmt: skip
        self.log: dict[str, list] = {k: [] for k in keys}
        self.reports: list[dict] = []

    @property
    def phase_id(self) -> int:
        return self.cfg.cap.phase_names.index(self.robot.phase)

    def run(self, skill: Skill) -> dict:
        """Run ``skill`` to its end and return its report."""
        sim, robot, log = self.sim, self.robot, self.log
        n_control = self.cfg.control_every
        skill.start(robot)
        while not skill.done:
            k = sim.step_count % n_control
            if k == 0:
                if skill.elapsed >= skill.timeout or sim.time >= self.max_time:
                    skill.give_up()
                else:
                    skill.step()
                arm_target, carriage_target = robot.command()
                self.q_prev = self.q_next
                self.q_next = np.append(arm_target, carriage_target)
                self._log_control()
            if sim.step_count >= round(self.next_frame * self.frame_dt_steps):
                log["frame_t"].append(sim.time)
                log["frame_step"].append(sim.step_count)
                log["frame_phase_id"].append(self.phase_id)
                log["frame_tactile_index"].append(max(0, len(log["t"]) - 1))
                if self.record_frames:
                    log["frame_body_q"].append(sim.body_q().copy())
                self.next_frame += 1
            sim.set_joint_target(self.targets_q, self.q_prev + (k + 1) / n_control * (self.q_next - self.q_prev))
            if sim.step():
                log["t"].append(sim.time)
                log["tactile_forces"].append(sim.tactile.copy())
                log["phase_id"].append(self.phase_id)
        report = skill.report()
        self.reports.append(report)
        return report

    def _log_control(self) -> None:
        sim, robot, log = self.sim, self.robot, self.log
        body_q = sim.body_q()
        tcp, _ = robot.tcp_pose()
        log["t_control"].append(sim.time)
        log["gripper_width"].append(robot.opening())
        log["gripper_command"].append(robot.opening_cmd)
        log["ee_pose"].append(np.concatenate([tcp, body_q[self.scene.ee_body][3:7]]))
        log["tcp_target"].append(robot.pos.copy())
        log["yaw_command"].append(robot.yaw)
        log["peg_pose"].append(body_q[self.scene.cap_body].copy())
        log["axial_push"].append(robot.axial_push())
        log["torque_shear"].append(robot.torque_shear())
        log["phase_id_control"].append(self.phase_id)

    def verdict(self) -> dict:
        """Whether the cap is closed, from the true state (:func:`xela_umi_sim.cap_hidden.verify`)."""
        return verify(self.scene, self.sim, self.spec, self.mechanism)

    def episode(self, strategy: str, outcome: dict):
        """Package the run as a :class:`xela_umi_sim.run_demo.Episode`."""
        from .run_demo import Episode, package_versions  # noqa: PLC0415

        self.robot.phase = "done"
        arrays = {key: np.asarray(values) for key, values in self.log.items() if values}
        arrays["tactile_forces"] = arrays["tactile_forces"].astype(np.float32)
        verdict = self.verdict()
        meta = {
            "task": "cap",
            "class": self.spec.label,
            "spec": {
                "kind": self.spec.kind,
                "direction": self.spec.direction,
                "slot_deg": self.spec.slot_deg,
                "snap_peak": self.spec.snap_peak,
            },
            "strategy": strategy,
            "phase_names": list(self.cfg.cap.phase_names),
            "events": [[float(t), label] for t, label in self.robot.events],
            "ground_truth_events": [[float(t), label] for t, label in self.mechanism.events],
            "outcome": outcome,
            "reports": self.reports,
            "result": verdict,
            "simulated_time": self.sim.time,
            "device": str(self.scene.model.device),
            "versions": package_versions(),
        }
        episode = Episode(cfg=self.cfg, scene=self.scene, success=bool(verdict["closed"]), phase_results=[],
                          arrays=arrays, meta=meta)  # fmt: skip
        episode.wall_time = time.perf_counter() - self.wall0
        return episode


# ---------------------------------------------------------------------- building blocks of the strategies
def turn_until_stop(session: CapSession, direction: int, max_deg: float, pause_on_drop: bool = False,
                    rate_deg: float | None = None) -> dict:  # fmt: skip
    """Turn in ``direction``, regrasping at the wrist limit, until a hard stop or ``max_deg`` in all.

    With ``pause_on_drop``, a drop pauses the turn while the cap settles, then the turn goes on. Returns the stop
    reason, the total turn and the total descent."""
    turned, descent, drops = 0.0, 0.0, []
    stop = "angle"
    while turned < max_deg - 1e-3:
        rep = session.run(Twist(direction, max_deg - turned, stop_on_drop=pause_on_drop, rate_deg=rate_deg))
        turned += rep["turned_deg"]
        descent += rep["descent_mm"]
        stop = rep["stop"]
        if stop == "dropped":
            drops.append(round(turned, 1))
            continue
        if stop == "wrist limit":
            if not session.run(Regrasp(direction))["ok"]:
                stop = "lost grip"
                break
            continue
        break
    return {"stop": stop, "turned_deg": round(turned, 1), "descent_mm": round(descent, 3), "drops_at_deg": drops}


def _finish(session: CapSession) -> dict:
    """Pull test, let go, retreat."""
    pull = session.run(PullTest())
    session.run(Release())
    session.run(retreat(session.robot))
    return pull


def expert_strategy(session: CapSession) -> dict:
    """Close the cap by deciding, from the skill reports, what kind it is.

    1. Pick the cap, carry it over the base and lower it until it lands. A landing at the seat means its lugs
       went straight into the slots: a twist-lock.
    2. Push up to 10 N. A click means a snap, and the snap is closed.
    3. Otherwise twist clockwise up to 150 deg, pressing gently. If the cap drops, it is a twist-lock: turn on
       to its stop; a stop within 20 deg means the wrong way, so turn back the other way to the stop. If the cap
       advances steadily, it is a thread: run it down, regrasping, until it goes tight. If nothing happens, do
       the same counter-clockwise, up to 300 deg.
    4. Pull with 3 N to check, let go, retreat.

    Returns the belief (kind and direction) and the decision trail.
    """
    r = session.robot
    trail: list[str] = []
    belief = {"kind": None, "direction": None}

    def out(**kw) -> dict:
        return {"belief": belief, "trail": trail, **kw}

    if not session.run(pick(r))["ok"]:
        return out(error="pick failed")
    session.run(carry_to_base(r))
    land = session.run(LowerUntilContact())
    if not land["landed"]:
        return out(error="no landing")
    trail.append(f"landed {land['height_above_seat_mm']:+.1f} mm above the seat")

    def lock(direction: int) -> None:
        first = turn_until_stop(session, direction, 90.0)
        trail.append(f"lock {direction_name(direction)}: {first['stop']} after {first['turned_deg']:.0f} deg")
        if first["stop"] == "hard stop" and first["turned_deg"] < 20.0:
            direction = -direction
            again = turn_until_stop(session, direction, 120.0)
            trail.append(f"lock {direction_name(direction)}: {again['stop']} after {again['turned_deg']:.0f} deg")
        belief["direction"] = direction_name(direction)

    if land["height_above_seat_mm"] < 1.0:
        belief["kind"] = "twist"
        trail.append("down at the seat: lugs in the slots")
        lock(-1)
    else:
        push = session.run(Push())
        trail.append(f"push: {'click' if push['clicked'] else 'no click'} (peak {push['peak_force']:.1f} N)")
        if push["clicked"]:
            belief["kind"] = "snap"
        else:
            for direction, max_deg in ((-1, 150.0), (1, 300.0)):
                probe = session.run(Twist(direction, max_deg, stop_on_drop=True))
                name = direction_name(direction)
                trail.append(f"probe {name}: {probe['stop']} after {probe['turned_deg']:.0f} deg, "
                             f"down {probe['descent_mm']:.2f} mm")  # fmt: skip
                if probe["stop"] == "dropped":
                    belief["kind"] = "twist"
                    lock(direction)
                    break
                if probe["descent_mm"] >= 0.3:
                    belief["kind"], belief["direction"] = "thread", name
                    if probe["stop"] != "hard stop":
                        session.run(Regrasp(direction))
                        down = turn_until_stop(session, direction, 900.0, rate_deg=90.0)
                        trail.append(f"run down {name}: {down['stop']} after {down['turned_deg']:.0f} deg, "
                                     f"down {down['descent_mm']:.2f} mm")  # fmt: skip
                    break
            else:
                trail.append("nothing felt either way")
    pull = _finish(session)
    trail.append(f"pull {pull['max_pull']:.1f} N: lifted {pull['lift_mm']:.2f} mm")
    return out(pull_held=pull["held"])


def fixed_script(session: CapSession, name: str) -> dict:
    """Run a fixed sequence of steps with no decisions, e.g. ``push+turn-cw``: after the landing, each step of
    the name in order. ``push`` is the push test; ``turn-cw`` and ``turn-ccw`` turn, regrasping, until a hard stop
    or :data:`FIXED_TURN_DEG`, pausing whenever the cap drops."""
    r = session.robot
    trail: list[str] = []
    if not session.run(pick(r))["ok"]:
        return {"trail": trail, "error": "pick failed"}
    session.run(carry_to_base(r))
    land = session.run(LowerUntilContact())
    trail.append(f"landed {land['height_above_seat_mm']:+.1f} mm above the seat")
    for step in name.split("+"):
        if step == "push":
            push = session.run(Push())
            trail.append(f"push: {'click' if push['clicked'] else 'no click'}")
        elif step in ("turn-cw", "turn-ccw"):
            direction = -1 if step == "turn-cw" else 1
            turn = turn_until_stop(session, direction, FIXED_TURN_DEG, pause_on_drop=True)
            trail.append(f"turn {direction_name(direction)}: {turn['stop']} after {turn['turned_deg']:.0f} deg")
        else:
            raise ValueError(f"unknown step {step!r} in {name!r}")
    pull = _finish(session)
    trail.append(f"pull: lifted {pull['lift_mm']:.2f} mm")
    return {"trail": trail, "pull_held": pull["held"]}


def run_cap_episode(cap: str | CapSpec, strategy: str = "expert", cfg: Config | None = None, seed: int = 0,
                    record_frames: bool = False):  # fmt: skip
    """Simulate one cap episode.

    Args:
        cap: Class label (``"thread-cw"``, ...) or a full :class:`xela_umi_sim.cap_hidden.CapSpec`.
        strategy: ``"expert"`` or one of the fixed scripts in :data:`STRATEGIES`.
        cfg: Configuration; defaults to :func:`xela_umi_sim.cap_scene.cap_config`.
        seed: Seed of the hidden continuous variables (slot angle, snap force).
        record_frames: Whether to keep the body poses of every video frame.

    Returns:
        A :class:`xela_umi_sim.run_demo.Episode`; ``meta["result"]["closed"]`` is the score.
    """
    cfg = cfg or cap_config()
    spec = cap if isinstance(cap, CapSpec) else spec_for(cap, cfg, seed)
    session = CapSession(spec, cfg, record_frames=record_frames)
    if strategy == "expert":
        outcome = expert_strategy(session)
    elif strategy in STRATEGIES:
        outcome = fixed_script(session, strategy)
    else:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    return session.episode(strategy, outcome)


def summarize_cap(episode) -> str:
    """Decision trail and score of a cap episode."""
    m = episode.meta
    res = m["result"]
    lines = [f"cap {m['class']} (slot {m['spec']['slot_deg']:.0f} deg, snap {m['spec']['snap_peak']:.1f} N), "
             f"strategy {m['strategy']}"]  # fmt: skip
    belief = m["outcome"].get("belief")
    if belief:
        lines.append(f"belief: {belief['kind']} {belief['direction'] or ''}".rstrip())
    lines += [f"  - {line}" for line in m["outcome"].get("trail", [])]
    if "error" in m["outcome"]:
        lines.append(f"  ! {m['outcome']['error']}")
    lines.append(
        f"closed: {res['closed']} (present {res['present']}, seated {res['seated']}, fastened {res['fastened']}; "
        f"{res['above_seat_mm']:+.2f} mm above the seat, tilt {res['tilt_deg']:.1f} deg); "
        f"simulated {m['simulated_time']:.1f} s in {episode.wall_time:.0f} s"
    )
    return "\n".join(lines)
