# SPDX-License-Identifier: Apache-2.0
"""Tests of the nut-threading task.

The motion and the tactile decisions are tested on any device with the stand-in nut (a solid nut on a
plain post, with a spring in place of the seat). Real threads use mesh distance fields and need CUDA,
so those tests are skipped without it.

Environment variables: ``XELA_SIM_NUT_ASSETS`` (folder with the Factory nut/bolt OBJ files; default:
download into Newton's cache) and ``XELA_SIM_SDF_CACHE`` (where to cache the mesh distance fields).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import warp as wp

from xela_umi_sim.nut_task import nut_config, run_nut_episode

wp.config.quiet = True


def _device() -> str | None:
    return os.environ.get("XELA_SIM_DEVICE") or None


def _uses_cuda() -> bool:
    device = _device()
    return wp.get_device(device).is_cuda if device else wp.get_preferred_device().is_cuda


needs_cuda = pytest.mark.skipif(not _uses_cuda(), reason="real threads use mesh distance fields, which need CUDA")


def _config(thread: str, **nut):
    cfg = nut_config()
    cfg.device = _device()
    cfg.nut.thread = thread
    cfg.nut.asset_dir = os.environ.get("XELA_SIM_NUT_ASSETS") or None
    cfg.nut.sdf_cache_dir = os.environ.get("XELA_SIM_SDF_CACHE") or None
    for key, value in nut.items():
        setattr(cfg.nut, key, value)
    return cfg


def _check_torque_up(episode) -> None:
    """After the tight signal the shear is brought to its target and held for the set time without slipping."""
    nc = episode.cfg.nut
    tq = episode.meta["torque_up"]
    assert tq is not None and tq["reached"], tq
    assert tq["hold_end"] - tq["hold_start"] >= nc.torque_hold - 0.02
    assert tq["min_shear"] >= 0.85 * nc.torque_target_shear, tq
    assert abs(tq["tool_turn_during_hold_deg"] - tq["nut_turn_during_hold_deg"]) <= 3.0, "the pads slipped on the nut"
    # the reading stays large for the whole hold and comes back down before the fingers open
    a = episode.arrays
    t = a["t"]
    shear = np.abs(a["tactile_forces"][:, 0, :, 0].sum(axis=1))
    hold = (t >= tq["hold_start"]) & (t <= tq["hold_end"])
    assert shear[hold].min() >= 0.85 * nc.torque_target_shear
    names = list(nc.phase_names)
    tight_phase = a["phase_id"] == names.index("tight")
    assert shear[tight_phase][:5].max() <= 0.3 * nc.torque_target_shear, "the shear was not eased off before letting go"


def _phases(episode, name: str):
    return [r for r in episode.phase_results if r.name == name]


@pytest.fixture(scope="module")
def stand_in_episode():
    return run_nut_episode(_config("none"), record_frames=False)


@pytest.fixture(scope="module")
def thread_episode():
    return run_nut_episode(_config("mesh"), record_frames=False)


def test_nut_sequence_with_stand_in(stand_in_episode):
    """Pick, guarded landing, turn-release-regrasp strokes and the tactile stop, without thread physics."""
    ep = stand_in_episode
    assert all(r.success for r in ep.phase_results), [(r.name, r.detail) for r in ep.phase_results if not r.success]
    assert ep.meta["landing"] is not None, "the landing on the bolt was not felt"
    regrasps = _phases(ep, "regrasp")
    assert len(regrasps) >= 2, "expected at least two regrasps before the stand-in seat resists"
    tight = ep.meta["tight"]
    assert tight is not None and tight["by"] == "touch"
    assert abs(tight["shear"]) >= ep.cfg.nut.tight_shear
    _check_torque_up(ep)
    out = ep.arrays["tactile_forces"]
    assert out.shape[1:] == (1, 16, 3) and out.dtype == np.float32


def test_nut_regrasp_restores_the_grip(stand_in_episode):
    """After every return stroke the flats line up again and the grip force comes back to its target."""
    ep = stand_in_episode
    cfg = ep.cfg
    names = list(cfg.nut.phase_names)
    force = ep.arrays["tactile_forces"][:, 0, :, 2].sum(axis=1)
    turning = ep.arrays["phase_id"] == names.index("turn")
    # leave out the last stroke, which ends in the tight signal
    t = ep.arrays["t"]
    for stroke in _phases(ep, "turn")[:-1]:
        in_stroke = turning & (t >= stroke.start + 0.2) & (t <= stroke.end)
        assert in_stroke.any()
        assert abs(force[in_stroke].mean() - cfg.gripper.grip_force) <= 1.0, f"grip {force[in_stroke].mean():.2f} N"


@needs_cuda
def test_nut_threads_on_and_stops_by_touch(thread_episode):
    """Real threads: the nut lands, runs down at the thread pitch, seats, and the tactile stop fires."""
    ep = thread_episode
    res = ep.meta["result"]
    assert ep.success, res
    assert all(r.success for r in ep.phase_results), [(r.name, r.detail) for r in ep.phase_results if not r.success]
    assert res["stopped_by"] == "touch"
    _check_torque_up(ep)
    # torquing presses the nut 0.1 to 0.25 mm into the washer: the thread and washer contacts are soft
    assert abs(res["nut_bottom_above_seat_mm"]) <= 0.3
    assert res["nut_tilt_deg"] <= 0.5
    assert res["steps_with_contacts_dropped_by_the_solver"] == 0


@needs_cuda
def test_nut_advances_at_the_thread_pitch(thread_episode):
    """During the second stroke the engaged nut moves down by the pitch for every turn."""
    ep = thread_episode
    cfg = ep.cfg
    strokes = _phases(ep, "turn")
    assert len(strokes) >= 2
    tc = ep.arrays["t_control"]
    m = (tc >= strokes[1].start) & (tc <= strokes[1].end)
    turns = ep.arrays["nut_turns"][m]
    z = ep.arrays["peg_pose"][m][:, 2]
    advance = -(z[-1] - z[0]) / (turns[-1] - turns[0])
    assert abs(advance - cfg.nut.pitch) <= 0.15 * cfg.nut.pitch, f"{1e3 * advance:.3f} mm per turn"


@needs_cuda
def test_nut_holds_after_release(thread_episode):
    """Once tight and released, the nut neither turns nor moves."""
    ep = thread_episode
    names = list(ep.cfg.nut.phase_names)
    retreat = ep.arrays["phase_id_control"] == names.index("retreat")
    assert retreat.sum() > 10
    turns = ep.arrays["nut_turns"][retreat]
    z = ep.arrays["peg_pose"][retreat][:, 2]
    assert abs(turns[-1] - turns[0]) <= 0.01
    assert abs(z[-1] - z[0]) <= 0.05e-3


@needs_cuda
def test_touch_adapts_to_the_seat_height_and_a_turn_count_does_not():
    """A seat 2 mm higher is reached one turn earlier: touch stops there, a fixed turn count overdrives.

    The touch run's own peak is not bounded tightly here: the stop overshoots its threshold by an amount
    that depends on where in the stroke the seat is met (measured peaks: 5.5 to 9.4 N for a 4 N threshold).
    """
    touch = run_nut_episode(_config("mesh", seat_height=0.037), record_frames=False)
    count = run_nut_episode(
        _config("mesh", seat_height=0.037, tactile_stop=False, blind_turn_deg=800.0), record_frames=False
    )
    assert touch.success
    assert touch.meta["result"]["tool_turned_deg"] <= 600.0
    peak_touch = touch.meta["result"]["peak_torque_shear_N"]
    peak_count = count.meta["result"]["peak_torque_shear_N"]
    assert peak_count > 2.0 * peak_touch, f"fixed turn count {peak_count:.1f} N, touch {peak_touch:.1f} N"
