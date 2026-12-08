# SPDX-License-Identifier: Apache-2.0
"""Hidden state of the cap task, and the check that scores an episode.

This module holds what the robot is supposed to find out by touch: which fastening the cap has, which way it
closes, and where a twist-lock's slots are. :func:`verify` scores an episode from the simulator's ground truth
(cap pose, mechanism state). The skills (``cap_skills.py``) and anything built on them, such as an agent's
tools, must not import it; ``tests/test_cap_task.py`` checks that.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .xela_pad import quat_to_matrix

KINDS = ("thread", "twist", "snap")
CLASSES = ("thread-cw", "thread-ccw", "twist-cw", "twist-ccw", "snap")
"""Every combination of fastening and closing direction (a snap has no direction)."""


@dataclass(frozen=True)
class CapSpec:
    """One cap's hidden fastening."""

    kind: str
    """``"thread"``, ``"twist"`` (twist-lock) or ``"snap"``."""
    direction: int = -1
    """Closing direction about the base axis: -1 clockwise seen from above (toward negative yaw), +1
    counter-clockwise. A right-hand thread closes clockwise. Not used by a snap."""
    slot_deg: float = 0.0
    """Twist-lock: world angle of the first slot's centre about the base axis [deg]."""
    snap_peak: float = 6.0
    """Snap: force needed to push it on [N]."""
    seed: int | None = None

    @property
    def label(self) -> str:
        """Class name, one of :data:`CLASSES`."""
        return "snap" if self.kind == "snap" else f"{self.kind}-{'cw' if self.direction < 0 else 'ccw'}"


def spec_for(label: str, cfg: Config, seed: int = 0) -> CapSpec:
    """Cap of a given class, with its continuous unknowns (slot angle, snap force) drawn from ``seed``."""
    if label not in CLASSES:
        raise ValueError(f"unknown cap class {label!r}; expected one of {CLASSES}")
    rng = np.random.default_rng(seed)
    slot = float(rng.uniform(0.0, 360.0 / cfg.cap.lugs))
    peak = float(rng.uniform(*cfg.cap.snap_peak_range))
    kind, _, way = label.partition("-")
    return CapSpec(kind=kind, direction=-1 if way != "ccw" else 1, slot_deg=slot, snap_peak=peak, seed=seed)


def sample_spec(cfg: Config, seed: int) -> CapSpec:
    """Cap of a class drawn uniformly from :data:`CLASSES`."""
    rng = np.random.default_rng([seed, 7])
    return spec_for(CLASSES[int(rng.integers(len(CLASSES)))], cfg, seed)


def wrap_deg(angle: float) -> float:
    """Angle in (-180, 180] [deg]."""
    return -((-angle + 180.0) % 360.0 - 180.0)


def lug_angle_from_slot(cfg: Config, spec: CapSpec, cap_yaw: float) -> float:
    """How far a twist-lock cap has turned from its slots in the closing direction [deg], in (-P/2, P/2] for
    the slot period P. The first lug sits at 90 deg in the cap frame."""
    period = 360.0 / cfg.cap.lugs
    rel = (math.degrees(cap_yaw) + 90.0 - spec.slot_deg) % period
    if rel > 0.5 * period:
        rel -= period
    return spec.direction * rel


def verify(scene, sim, spec: CapSpec, mechanism) -> dict:
    """Score the end of an episode from ground truth.

    The cap counts as closed when it is on the base axis, upright, down on the seat, and its fastening is done:
    a thread tightened into a seat torque of at least ``tight_torque`` and still turned to within 5 deg of the seat
    (not backed off since), a twist-lock down in its slots and turned well under the rim, a snap snapped.

    Args:
        scene: :class:`xela_umi_sim.cap_scene.CapScene`.
        sim: The episode's :class:`xela_umi_sim.sim.Sim`.
        spec: The cap's hidden fastening.
        mechanism: The episode's :class:`xela_umi_sim.cap_mechanism.CapMechanism`.
    """
    cc = scene.cfg.cap
    q = sim.body_q()[scene.cap_body]
    rot = quat_to_matrix(q[3:7])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(rot[2, 2])))))
    offset = math.hypot(q[0] - scene.base_axis[0], q[1] - scene.base_axis[1])
    bottom = float(q[2] - 0.5 * cc.grip_height)
    above_seat = bottom - scene.seat_z
    present = offset <= 1.0e-3 and tilt <= 3.0
    seated = abs(above_seat) <= 0.4e-3
    yaw = math.atan2(2.0 * (q[6] * q[5] + q[3] * q[4]), 1.0 - 2.0 * (q[4] ** 2 + q[5] ** 2))
    out = {
        "class": spec.label,
        "present": present,
        "seated": seated,
        "above_seat_mm": 1e3 * above_seat,
        "offset_mm": 1e3 * offset,
        "tilt_deg": tilt,
    }
    if spec.kind == "thread":
        torque = mechanism.max_seat_torque
        backed_off = math.degrees(mechanism.phi_seat - mechanism.phi)
        fastened = torque >= mechanism.tight_torque and backed_off <= 5.0
        out.update(max_seat_torque=torque, closing_turns=mechanism.max_turns, backed_off_from_seat_deg=backed_off)
    elif spec.kind == "twist":
        turned = lug_angle_from_slot(scene.cfg, spec, yaw)
        fastened = seated and turned >= 0.6 * cc.lock_deg  # the lugs are down and under the rim
        out["turned_from_slot_deg"] = turned
    else:
        fastened = mechanism.snapped
        out["snapped"] = mechanism.snapped
    out["fastened"] = bool(fastened)
    out["closed"] = bool(present and seated and fastened)
    return out
