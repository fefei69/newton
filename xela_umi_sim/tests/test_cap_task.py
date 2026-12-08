# SPDX-License-Identifier: Apache-2.0
"""Tests of the cap task.

* The skills and the strategies never see the hidden fastening or the cap's pose.
* Mechanism bench (no arm): each fastening shows its signature, closes when worked the right way, and a released
  cap stays put.
* With the arm: the expert strategy closes every class, and a fixed script fails off its diagonal.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from xela_umi_sim.cap_bench import Bench, close_and_release
from xela_umi_sim.cap_hidden import CLASSES, spec_for, verify
from xela_umi_sim.cap_scene import cap_config
from xela_umi_sim.cap_task import run_cap_episode

wp.config.quiet = True

PACKAGE = Path(__file__).resolve().parents[1]
HIDDEN_MODULES = {"cap_hidden", "cap_mechanism", "cap_bench"}
HIDDEN_NAMES = {"cap_body", "cap_q", "lug_shapes", "lock_shapes", "grip_shapes", "land_z", "spec", "mechanism",
                "peg_start", "part_body"}  # fmt: skip
STRATEGY_FUNCTIONS = ("expert_strategy", "fixed_script", "turn_until_stop", "_finish")


def _config():
    cfg = cap_config()
    cfg.device = os.environ.get("XELA_SIM_DEVICE") or None
    return cfg


def _attribute_names(node: ast.AST) -> set[str]:
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)}


def test_skills_do_not_see_the_hidden_state():
    """The skills import nothing that knows the fastening and read nothing of the cap's body."""
    tree = ast.parse((PACKAGE / "cap_skills.py").read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[-1])
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[-1] for alias in node.names}
    assert not imported & HIDDEN_MODULES, imported & HIDDEN_MODULES
    assert not _attribute_names(tree) & HIDDEN_NAMES, _attribute_names(tree) & HIDDEN_NAMES
    # the strategies reach the world only through session.run(skill) and the robot
    task = ast.parse((PACKAGE / "cap_task.py").read_text())
    for node in task.body:
        if isinstance(node, ast.FunctionDef) and node.name in STRATEGY_FUNCTIONS:
            used = _attribute_names(node) & (HIDDEN_NAMES | {"sim", "scene", "verdict"})
            assert not used, f"{node.name} reads {used}"


@pytest.mark.parametrize("label", CLASSES)
def test_bench_closes_and_holds(label):
    """Worked the right way by a virtual hand, every class closes; let go for 2 s, the cap stays put."""
    cfg = _config()
    run, verdict, _ = close_and_release(spec_for(label, cfg, seed=1), cfg)
    assert verdict["closed"], verdict
    a = run.arrays()
    free = np.asarray(run.step) == "free"
    assert np.ptp(a["height"][free]) < 0.05e-3
    assert np.ptp(a["turn"][free]) < math.radians(0.5)


def test_thread_backed_off_is_not_closed():
    """A thread tightened and then backed off by 30 deg is still on the seat within 0.4 mm, but not closed."""
    cfg = _config()
    spec = spec_for("thread-cw", cfg, seed=1)
    _, verdict, b = close_and_release(spec, cfg)
    assert verdict["closed"], verdict
    b.hand.yaw = b.hand.cap_yaw
    b.advance(0.5, "back off", push=0.5, yaw_rate=math.radians(60.0))
    b.hand.on = False
    b.advance(0.3, "free")
    verdict = verify(b.scene, b.sim, spec, b.mechanism)
    assert abs(verdict["above_seat_mm"]) < 0.4 and not verdict["closed"], verdict


def test_bench_signatures():
    """What a hand feels: a thread advances 2 mm per turn only one way, a twist-lock drops into its slot either
    way but turns on to its stop only the closing way, and a snap needs its peak force once."""
    cfg = _config()
    w = math.radians(60.0)

    # right-hand thread: turned counter-clockwise it stays on the start, clockwise it runs down
    b = Bench(spec_for("thread-cw", cfg, seed=1), cfg)
    b.advance(0.4, "land", push=1.0)
    landed = b.run.height[-1]
    b.advance(2.5, "ccw", push=1.0, yaw_rate=w)
    assert abs(b.run.height[-1] - landed) < 0.1e-3
    b.hand.yaw = b.hand.cap_yaw
    b.advance(3.0, "cw", push=1.0, yaw_rate=-w)
    steps = np.asarray(b.run.step) == "cw"
    turned = -(b.run.turn[-1] - np.asarray(b.run.turn)[steps][0])
    advance = np.asarray(b.run.height)[steps][0] - b.run.height[-1]
    expected = cfg.cap.pitch * (turned - math.radians(cfg.cap.thread_engage_deg)) / (2.0 * math.pi)
    assert advance == pytest.approx(expected, abs=0.15e-3)

    # twist-lock, clockwise: from 40 deg before its slot either way, it drops, then turns on only clockwise
    spec = spec_for("twist-cw", cfg, seed=1)
    for direction, lo, hi in ((-1, 25.0, 45.0), (1, 0.0, 20.0)):
        yaw = math.radians(spec.slot_deg - 90.0) - direction * math.radians(40.0)
        b = Bench(spec, cfg, start_yaw=yaw)
        b.advance(0.4, "land", push=1.0)
        b.advance(4.0, "turn", push=1.0, yaw_rate=direction * w, until=lambda r: abs(r.torque[-1]) > 0.05)
        h = np.asarray(b.run.height)
        turn = np.degrees(np.abs(np.asarray(b.run.turn)))
        dropped = turn[np.argmax(h < 1.5e-3)]
        assert h[-1] < 0.1e-3, "the cap did not drop into the slots"
        assert lo <= turn[-1] - dropped <= hi, (direction, turn[-1] - dropped)

    # snap: no click below the peak force, a click above it, and the cap then holds against a pull. The push
    # rises slowly, as the robot's does: a step would overshoot past the click on the ramp's spring
    spec = spec_for("snap", cfg, seed=1)
    b = Bench(spec, cfg)
    b.advance(0.4, "land", push=1.0)
    b.advance(1.5, "below", push=lambda t: 1.0 + (spec.snap_peak - 2.5) * min(t, 1.0))
    assert not b.mechanism.snapped
    b.advance(1.0, "above", push=lambda t: spec.snap_peak - 1.5 + 4.0 * t)
    assert b.mechanism.snapped
    b.advance(0.5, "pull", push=-3.0)
    assert b.run.height[-1] < 0.6e-3


EXPERT_CASES = [
    ("thread-cw", 2),  # the clockwise probe advances: run it down
    ("thread-ccw", 2),  # nothing clockwise, the counter-clockwise probe advances
    ("twist-cw", 1),  # the lugs land straight in the slots
    ("twist-cw", 4),  # the probe drops it, and the lock goes on the same way
    ("twist-ccw", 2),  # the probe drops it the wrong way: a stop within 20 deg, then the lock the other way
    ("snap", 2),  # the push clicks
]
"""One episode per branch of the expert's decision tree."""


@pytest.mark.parametrize(("label", "seed"), EXPERT_CASES)
def test_expert_closes_every_class(label, seed):
    """The expert decides from the skill reports alone and closes the cap; its belief names the true class."""
    episode = run_cap_episode(label, "expert", _config(), seed=seed)
    res = episode.meta["result"]
    assert res["closed"], (episode.meta["outcome"], res)
    belief = episode.meta["outcome"]["belief"]
    kind, _, direction = label.partition("-")
    assert belief["kind"] == kind
    if direction:
        assert belief["direction"] == direction
    assert episode.meta["outcome"]["pull_held"]


@pytest.mark.parametrize(("label", "closes"), [("twist-cw", True), ("twist-ccw", False), ("thread-ccw", False)])
def test_fixed_script_push_then_clockwise(label, closes):
    """The fixed script "push, then turn clockwise to a stop" works on a clockwise cap and fails on a
    counter-clockwise one, which the expert closes (the full table is ``run_cap_demo.py --table``)."""
    episode = run_cap_episode(label, "push+turn-cw", _config(), seed=2)
    assert episode.meta["result"]["closed"] == closes, (episode.meta["outcome"], episode.meta["result"])
