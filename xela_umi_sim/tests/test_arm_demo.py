# SPDX-License-Identifier: Apache-2.0
"""T2, T6-T10: tactile behaviour with the full arm and the end-to-end demo."""

from __future__ import annotations

import json

import numpy as np

from xela_umi_sim.xela_pad import cell_of_index, quat_to_matrix

GRAVITY = 9.81


def phase_index(cfg, name: str) -> int:
    return cfg.demo.phase_names.index(name)


def sensor_rotations(episode, sensor: int = 0) -> np.ndarray:
    """``R_ws`` of a sensor at every control sample, shape ``(N, 3, 3)``.

    The pad sits on a carriage, which slides on the end-effector body without rotating
    relative to it, so the carriage orientation equals the logged end-effector orientation.
    """
    pad = [p for p in episode.scene.pads if p.sensing][sensor]
    r_bs = quat_to_matrix(np.array(pad.xform)[3:7])
    return np.stack([quat_to_matrix(q) @ r_bs for q in episode.arrays["ee_pose"][:, 3:7]])


def test_t2_zero(hold_episode):
    """T2: arm moving, gripper open, nothing touching: every value below 1e-3 N."""
    cfg, a = hold_episode.cfg, hold_episode.arrays
    free = [phase_index(cfg, n) for n in ("home", "pre-grasp", "descend")]
    mask = np.isin(a["phase_id"], free)
    t = a["t"][mask]
    assert t[-1] - t[0] >= 2.0, "need at least 2 s of free motion"
    assert float(np.abs(a["tactile_forces"][mask]).max()) < 1.0e-3

    moving = np.isin(a["phase_id_control"], free)
    travel = np.linalg.norm(a["ee_pose"][moving][-1, :3] - a["ee_pose"][moving][0, :3])
    assert travel > 0.05, "the arm must actually move during the check"
    assert np.all(np.abs(a["gripper_width"][moving] - cfg.gripper.open_width) < 0.002), "gripper must stay open"


def test_t6_hold(hold_episode):
    """T6: grasp the 300 g peg, lift, hold still 3 s."""
    cfg, a = hold_episode.cfg, hold_episode.arrays
    hold = phase_index(cfg, "static hold")
    assert all(r.success for r in hold_episode.phase_results), [r for r in hold_episode.phase_results if not r.success]

    # (a) the peg slides under 0.5 mm relative to the fingertip
    ctrl = a["phase_id_control"] == hold
    t_ctrl = a["t_control"][ctrl]
    assert t_ctrl[-1] - t_ctrl[0] >= 2.9
    rot = np.stack([quat_to_matrix(q) for q in a["ee_pose"][ctrl, 3:7]])
    rel = np.einsum("nji,nj->ni", rot, a["peg_pose"][ctrl, :3] - a["ee_pose"][ctrl, :3])  # peg in the fingertip frame
    slide = np.linalg.norm(rel - rel[0], axis=1).max()
    assert slide < 0.5e-3, f"peg slid {slide * 1e3:.3f} mm relative to the fingertip"

    # (b) shear along gravity on the sensed finger is about half the weight
    r_ws = sensor_rotations(hold_episode)
    tac = a["phase_id"] == hold
    t_tac = a["t"][tac]
    nearest = np.clip(np.searchsorted(a["t_control"], t_tac), 0, len(a["t_control"]) - 1)
    g_s = -r_ws[nearest][:, 2, :]  # gravity direction (world -z) expressed in the sensor frame
    total = a["tactile_forces"][tac, 0].astype(np.float64).sum(axis=1)
    shear = total[:, 0] * cfg.sensor.sign_x * g_s[:, 0] + total[:, 1] * cfg.sensor.sign_y * g_s[:, 1]
    half_weight = 0.5 * cfg.parts.peg_mass * GRAVITY
    assert abs(shear.mean() - half_weight) <= 0.15 * half_weight, (
        f"shear along gravity {shear.mean():.3f} N vs {half_weight:.3f} N"
    )

    # (c) steady over the last 2 s
    last = shear[t_tac >= t_tac[-1] - 2.0]
    assert last.std() < 0.05 * abs(last.mean()), f"shear std {last.std():.4f} N, mean {last.mean():.3f} N"


def test_t7_edge(hold_episode):
    """T7: with the peg top crossing the pad, rows above the peg read under 5 % of the busiest row."""
    cfg, a = hold_episode.cfg, hold_episode.arrays
    rows = cell_of_index(cfg.taxel_order)[:, 0]
    centres = np.array(cfg.pad.taxel_centres)
    above = [r for r in range(4) if centres[r] - 0.5 * cfg.pad.taxel_face > cfg.demo.grasp_top_overlap]
    below = [r for r in range(4) if centres[r] + 0.5 * cfg.pad.taxel_face < cfg.demo.grasp_top_overlap]
    assert above, "the grasp must leave at least one taxel row above the peg"
    assert len(below) >= 2, "the grasp must cover at least two full taxel rows"

    grasped = np.isin(a["phase_id"], [phase_index(cfg, n) for n in ("settle", "lift", "static hold")])
    z = a["tactile_forces"][grasped, 0, :, 2].astype(np.float64)
    row_sum = np.stack([z[:, rows == r].sum(axis=1) for r in range(4)], axis=1)
    busiest = row_sum.max(axis=1)
    assert busiest.min() > 1.0, "the pad must be loaded during the grasp"
    worst = (row_sum[:, above].max(axis=1) / busiest).max()
    assert worst < 0.05, f"a row above the peg reads {worst:.1%} of the busiest row"


def test_only_taxels_touch_the_part(hold_episode):
    """The taxels stand proud of every other finger surface: nothing else carries contact force."""
    cfg, a = hold_episode.cfg, hold_episode.arrays
    assert float(a["finger_force"].max()) < 1.0e-3, "a finger box or pad plate touched something"
    grasped = np.isin(a["phase_id_control"], [phase_index(cfg, n) for n in ("settle", "lift", "static hold")])
    indentation = 0.5 * (cfg.parts.peg_size[1] - a["gripper_width"][grasped])
    assert indentation.max() < 0.5e-3, f"skin indentation {indentation.max() * 1e3:.3f} mm per pad"
    assert indentation.min() > 0.0


def test_insert_stops_on_tactile_bottom_contact(demo_runs):
    """The insertion has no target depth: it ends when the pad's shear swings upward at the bottom of the hole."""
    episodes, _ = demo_runs
    episode = episodes[0]
    cfg, a, dc = episode.cfg, episode.arrays, episode.cfg.demo
    stop = episode.meta["insert_stop"]
    assert stop is not None, "the tactile stop never fired"
    assert stop["shear_rise"] >= dc.bottom_shear_rise
    assert stop["commanded_depth"] < dc.insert_max_depth, "stopped by the search limit, not by touch"

    # ground truth: the stop comes right after the peg reaches the bottom of the hole (the table top)
    t = a["t_control"]
    insert = a["phase_id_control"] == phase_index(cfg, "insert")
    bottom = a["peg_pose"][:, 2] - 0.5 * cfg.parts.peg_size[2] - cfg.table.height
    assert bottom[insert].min() < 0.3e-3, "the peg never reached the bottom"
    touch_down = t[insert][np.argmax(bottom[insert] < 0.3e-3)]
    delay = stop["time"] - touch_down
    assert -0.02 <= delay <= 0.1, f"tactile stop at {stop['time']:.2f} s, touch-down at {touch_down:.2f} s"

    # no false trigger on the way down: the shear stays near its free-hanging value until touch-down
    r_ws = sensor_rotations(episode)
    descending = insert & (t >= t[insert][0] + dc.insert_clear_time) & (t < touch_down - 0.03)
    assert descending.sum() > 50
    samples = np.clip(np.searchsorted(a["t"], t[descending]), 0, len(a["t"]) - 1)
    total = a["tactile_forces"][samples, 0].astype(np.float64).sum(axis=1)
    g_s = -r_ws[descending][:, 2, :]
    shear = total[:, 0] * cfg.sensor.sign_x * g_s[:, 0] + total[:, 1] * cfg.sensor.sign_y * g_s[:, 1]
    assert np.abs(stop["baseline_shear"] - shear).max() < 0.5 * dc.bottom_shear_rise

    # after the stop the commanded tool target no longer moves, and the peg is left standing on the bottom
    held = insert & (t > stop["time"] + 0.015)
    assert held.any() and np.ptp(a["tcp_target"][held, 2]) < 1.0e-9
    assert abs(bottom[-1]) < 0.3e-3


def test_t8_no_pull(demo_runs):
    """T8: over the whole demo the normal force never goes below -1e-3 N (before clipping)."""
    episodes, _ = demo_runs
    for episode in episodes:
        assert episode.meta["negative_z_readings"] == 0
        assert episode.meta["min_normal_before_clip"] >= -1.0e-3
        assert float(episode.arrays["tactile_forces"][..., 2].min()) >= 0.0


def test_t9_repeat(demo_runs):
    """T9: two demo runs with the same seed give the same log.

    On the CPU the logs match within 1e-4 N (in practice bit for bit). CUDA runs are not bit-for-bit
    repeatable, which Newton does not promise either. Five same-seed runs on an L40S agreed within
    0.005 N everywhere except at the impact of the edge contact (one or two samples at t = 9.77 s),
    where single taxels differed by up to 0.46 N. There the check is statistical: 99.9 % of all
    readings within 0.02 N, the tactile stop within one tactile sample, and the same final peg
    position. Over the ten pairs of those runs the 99.9 % quantile was at most 0.0034 N and at most
    20 of the 65,232 readings exceeded 0.02 N, against the 65 the quantile allows.
    """
    episodes, _ = demo_runs
    first, second = episodes[0], episodes[1]
    a, b = first.arrays["tactile_forces"], second.arrays["tactile_forces"]
    assert a.shape == b.shape
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if not first.scene.model.device.is_cuda:
        assert float(diff.max()) <= 1.0e-4
        return
    assert float(np.quantile(diff, 0.999)) <= 0.02
    stop_a, stop_b = first.meta["insert_stop"], second.meta["insert_stop"]
    assert abs(stop_a["time"] - stop_b["time"]) <= 1.0 / first.cfg.sensor.tactile_hz + 1.0e-9
    end_a, end_b = first.arrays["peg_pose"][-1, :3], second.arrays["peg_pose"][-1, :3]
    assert float(np.abs(end_a - end_b).max()) <= 1.0e-4


def test_t10_end_to_end(demo_runs):
    """T10: run_demo writes the MP4 and the NPZ, and the peg is inserted in every run."""
    import imageio_ffmpeg  # noqa: PLC0415

    episodes, paths = demo_runs
    cfg = episodes[0].cfg
    for key in ("video", "npz", "meta"):
        assert paths[key].is_file() and paths[key].stat().st_size > 0, f"{key} was not written"

    log = np.load(paths["npz"])
    n = cfg.sensor.n_sensors
    assert log["tactile_forces"].shape[1:] == (n, 16, 3)
    assert log["tactile_forces"].dtype == np.float32
    assert log["tactile_forces"].shape[0] == log["t"].shape[0] == log["phase_id"].shape[0]
    assert np.allclose(np.diff(log["t"]), 1.0 / cfg.sensor.tactile_hz, atol=1.0e-9), (
        "tactile samples must lie on a fixed time grid"
    )
    for key in ("joint_q", "gripper_width", "ee_pose", "peg_pose"):
        assert log[key].shape[0] == log["t_control"].shape[0]
    with open(paths["meta"]) as f:
        meta = json.load(f)
    for key in (
        "units",
        "sensor_frame",
        "taxel_order",
        "sign_flags",
        "sim_timestep",
        "tactile_hz",
        "contact_parameters",
        "versions",
        "phase_names",
    ):
        assert key in meta
    assert meta["taxel_order"] == list(cfg.taxel_order)

    reader = imageio_ffmpeg.read_frames(str(paths["video"]))
    info = next(reader)
    reader.close()
    assert info["codec"].startswith("h264")
    assert info["pix_fmt"].startswith("yuv420p")
    assert abs(info["fps"] - cfg.video.fps) < 1.0e-6
    width, height = info["size"]
    assert width / height == (cfg.video.sim_width + cfg.video.panel_width) / cfg.video.sim_height
    assert abs(info["duration"] - len(episodes[0].arrays["frame_t"]) / cfg.video.fps) < 0.2

    assert len(episodes) >= 1
    inserted = [episode.success for episode in episodes]
    assert all(inserted), f"peg inserted in {sum(inserted)} of {len(inserted)} runs"
    for episode in episodes:
        failed = [r.name for r in episode.phase_results if not r.success]
        assert not failed, f"phases failed their success check: {failed}"
