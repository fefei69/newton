# SPDX-License-Identifier: Apache-2.0
"""Mechanism bench of the cap task: a free cap on its base, pressed, turned and pulled by a virtual hand.

No arm: the hand is a force law on the cap (lateral and tilt springs, a set push, a yaw servo), so a run takes
seconds instead of minutes. It shows each fastening's signature, the force and torque a hand feels, and is
what ``tests/test_cap_task.py`` checks the mechanisms with.

    python xela_umi_sim/cap_bench.py            # every class, one line each
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from xela_umi_sim.cap_hidden import CLASSES, CapSpec, spec_for
from xela_umi_sim.cap_mechanism import CapMechanism
from xela_umi_sim.cap_scene import build_cap_scene, cap_config
from xela_umi_sim.config import Config
from xela_umi_sim.sim import Sim
from xela_umi_sim.xela_pad import quat_to_matrix


def _yaw(q) -> float:
    return math.atan2(2.0 * (q[6] * q[5] + q[3] * q[4]), 1.0 - 2.0 * (q[4] ** 2 + q[5] ** 2))


@dataclass
class VirtualHand:
    """Holds the cap upright on the base axis, pushes it down with ``push`` [N] and turns it toward ``yaw`` [rad]."""

    scene: object
    push: float = 0.0
    yaw: float = 0.0
    on: bool = True
    k_lateral: float = 500.0
    c_lateral: float = 5.0
    k_tilt: float = 0.5
    c_tilt: float = 0.002
    k_yaw: float = 2.0
    c_yaw: float = 0.05
    torque_z: float = 0.0
    """Torque the hand applies about the axis in the last step [N m]."""
    lift: float = 0.0
    """Upward force the hand applies beyond gravity compensation in the last step [N] (negative while pushing)."""
    _yaw_unwrapped: float = field(default=0.0, repr=False)
    _yaw_prev: float | None = field(default=None, repr=False)

    def __call__(self, sim) -> None:
        sc = self.scene
        q = sim.body_q()[sc.cap_body]
        qd = sim.state.body_qd.numpy()[sc.cap_body]
        yaw = _yaw(q)
        if self._yaw_prev is not None:
            self._yaw_unwrapped += (yaw - self._yaw_prev + math.pi) % (2.0 * math.pi) - math.pi
        else:
            self._yaw_unwrapped = yaw
        self._yaw_prev = yaw
        if not self.on:
            self.torque_z = self.lift = 0.0
            return
        weight = sc.cfg.cap.mass * 9.81
        fx = -self.k_lateral * (q[0] - sc.base_axis[0]) - self.c_lateral * qd[0]
        fy = -self.k_lateral * (q[1] - sc.base_axis[1]) - self.c_lateral * qd[1]
        fz = weight - self.push - 2.0 * qd[2]
        z_axis = quat_to_matrix(q[3:7])[:, 2]
        tilt = np.cross(z_axis, (0.0, 0.0, 1.0))
        tx = self.k_tilt * tilt[0] - self.c_tilt * qd[3]
        ty = self.k_tilt * tilt[1] - self.c_tilt * qd[4]
        tz = -self.k_yaw * (self._yaw_unwrapped - self.yaw) - self.c_yaw * qd[5]
        self.torque_z = float(tz)
        self.lift = float(fz - weight)
        sim.add_body_force(sc.cap_body, force=(fx, fy, fz), torque=(tx, ty, tz))

    @property
    def cap_yaw(self) -> float:
        """Unwrapped yaw of the cap [rad]."""
        return self._yaw_unwrapped


@dataclass
class BenchRun:
    """Time series of a bench run (control rate, 100 Hz)."""

    spec: CapSpec
    t: list = field(default_factory=list)
    height: list = field(default_factory=list)
    """Grip face above the seat [m]."""
    turn: list = field(default_factory=list)
    """Cap yaw relative to its start [rad]."""
    torque: list = field(default_factory=list)
    """Torque the hand applies about the axis [N m]."""
    push: list = field(default_factory=list)
    """Downward force the hand applies [N]."""
    step: list = field(default_factory=list)
    events: list = field(default_factory=list)
    mechanism: CapMechanism | None = None

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(getattr(self, k)) for k in ("t", "height", "turn", "torque", "push")}


class Bench:
    """A free cap on its base with a virtual hand.

    Args:
        spec: The cap's hidden fastening.
        cfg: Configuration; defaults to :func:`xela_umi_sim.cap_scene.cap_config` on the CPU.
        start_yaw: Cap yaw at the start [rad].
        clearance: Height of the grip face above the landing height at the start [m].
    """

    def __init__(self, spec: CapSpec, cfg: Config | None = None, start_yaw: float = 0.5 * math.pi, clearance=0.5e-3):
        cfg = cfg or cap_config()
        if cfg.device is None:
            cfg.device = "cpu"
        self.cfg = cfg
        self.spec = spec
        self.scene = sc = build_cap_scene(cfg, spec, with_robot=False, cap_inertia_scale=100.0)
        self.sim = Sim(sc)
        self.hand = VirtualHand(sc, yaw=start_yaw)
        self.mechanism = CapMechanism(sc, spec, held=lambda sim: self.hand.on)
        self.sim.step_hooks += [self.mechanism, self.hand]
        z = sc.land_z + clearance + 0.5 * cfg.cap.grip_height
        s, c = math.sin(0.5 * start_yaw), math.cos(0.5 * start_yaw)
        pose = (sc.base_axis[0], sc.base_axis[1], z, 0.0, 0.0, s, c)
        self.sim.set_configuration({sc.cap_q + i: v for i, v in enumerate(pose)})
        self.start_yaw = start_yaw
        self.run = BenchRun(spec=spec, mechanism=self.mechanism)

    def advance(self, duration: float, name: str, push=None, yaw_rate: float = 0.0, until=None) -> float:
        """Run for ``duration`` [s]: ``push`` is a constant [N] or a function of the step time; the yaw target
        moves at ``yaw_rate`` [rad/s]. Stops early when ``until(run)`` is true. Returns the time spent."""
        sim, hand, cfg = self.sim, self.hand, self.cfg
        every = cfg.control_every
        t0 = sim.time
        while sim.time - t0 < duration - 1e-9:
            elapsed = sim.time - t0
            if push is not None:
                hand.push = push(elapsed) if callable(push) else push
            hand.yaw += yaw_rate * cfg.contact.dt
            sim.step()
            if sim.step_count % every == 0:
                q = sim.body_q()[self.scene.cap_body]
                r = self.run
                r.t.append(sim.time)
                r.height.append(float(q[2]) - 0.5 * cfg.cap.grip_height - self.scene.seat_z)
                r.turn.append(hand.cap_yaw - self.start_yaw)
                r.torque.append(hand.torque_z)
                r.push.append(-hand.lift)
                r.step.append(name)
                if until is not None and until(r):
                    break
        return sim.time - t0


def probe(spec: CapSpec, cfg: Config | None = None, **kw) -> BenchRun:
    """Standard bench program: land, press up to 10 N and ease off, turn 210 deg clockwise, then 420 deg
    counter-clockwise, pull up with 3 N, and finally let go for 0.5 s."""
    b = Bench(spec, cfg, **kw)
    b.advance(0.4, "land", push=1.0)
    b.advance(1.5, "press", push=lambda t: 1.0 + 6.0 * t)
    b.advance(0.3, "ease", push=1.0)
    w = math.radians(60.0)
    b.advance(3.5, "turn cw", push=1.0, yaw_rate=-w)
    b.advance(7.0, "turn ccw", push=1.0, yaw_rate=w)
    b.advance(0.6, "pull", push=-3.0)
    b.hand.on = False
    b.advance(0.5, "free")
    b.run.events = list(b.mechanism.events)
    return b.run


def close_and_release(spec: CapSpec, cfg: Config | None = None, **kw) -> tuple[BenchRun, dict, Bench]:
    """Close the cap the way its type needs (the bench knows the type), let go for 2 s, then pull with 3 N.

    Returns the run, the verifier's verdict after letting go, and the bench (for further checks)."""
    from xela_umi_sim.cap_hidden import verify  # noqa: PLC0415

    b = Bench(spec, cfg, **kw)
    b.advance(0.4, "land", push=1.0)
    w = math.radians(60.0) * spec.direction

    def stopped(r, limit=0.06):
        return abs(r.torque[-1]) > limit

    if spec.kind == "snap":
        b.advance(1.5, "close", push=lambda t: 1.0 + 6.0 * t)
    elif spec.kind == "thread":
        # run down, then on until the seat resists with more than the tightening torque
        b.advance(12.0, "close", push=1.0, yaw_rate=w, until=lambda r: stopped(r, 0.1))
    else:
        # turn the closing way: past the drop into a slot, then along the groove to the stop
        b.advance(4.0, "close", push=1.0, yaw_rate=w, until=lambda r: stopped(r) and r.height[-1] < 1.0e-3)
    b.hand.yaw = b.hand.cap_yaw
    b.advance(0.3, "settle", push=1.0)
    b.hand.on = False
    b.advance(2.0, "free")
    verdict = verify(b.scene, b.sim, spec, b.mechanism)
    b.hand.on = True
    b.hand.yaw = b.hand.cap_yaw
    b.advance(0.5, "pull", push=-3.0)
    b.run.events = list(b.mechanism.events)
    return b.run, verdict, b


def describe(run: BenchRun) -> str:
    """One line: depth reached in each step, peak torques, events."""
    a = run.arrays()
    steps = np.asarray(run.step)
    parts = []
    for name in ("land", "press", "turn cw", "turn ccw", "pull", "free"):
        m = steps == name
        if not m.any():
            continue
        h = 1e3 * a["height"][m]
        tq = a["torque"][m]
        parts.append(f"{name}: h {h[0]:+.2f}->{h[-1]:+.2f} mm, |tau| max {np.abs(tq).max():.3f}")
    ev = ", ".join(f"{label}@{t:.2f}" for t, label in run.events)
    return f"{run.spec.label:10s} " + "; ".join(parts) + (f"; events: {ev}" if ev else "")


if __name__ == "__main__":
    import warp as wp

    wp.config.quiet = True
    for label in CLASSES:
        print(describe(probe(spec_for(label, cap_config(), seed=1))))
