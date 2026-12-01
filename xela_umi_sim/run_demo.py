# SPDX-License-Identifier: Apache-2.0
"""Peg pick-and-insert demo: simulation loop, logging and the side-by-side video.

Run from the Newton repository root::

    python xela_umi_sim/run_demo.py

It writes ``outputs/demo.mp4``, ``outputs/demo_log.npz`` and ``outputs/demo_meta.json``
inside ``xela_umi_sim/``. The demo runs in two passes: the physics is simulated and
logged first, then the video is rendered from the logged states, so every video frame
shows the scene and the tactile sample of the same simulation time.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # executed as a script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xela_umi_sim.config import OUTPUT_DIR, Config, default_config
from xela_umi_sim.controller import DemoController, PhaseResult
from xela_umi_sim.scene import Scene, build_scene
from xela_umi_sim.sim import Sim

logger = logging.getLogger("xela_umi_sim")


@dataclass
class Episode:
    """Everything one run produced."""

    cfg: Config
    scene: Scene
    success: bool
    """True when the part ended up inserted in the fixture."""
    phase_results: list[PhaseResult]
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    wall_time: float = 0.0

    def save(self, npz_path: Path, meta_path: Path) -> None:
        """Write the log arrays and the metadata JSON."""
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        skip = ("frame_body_q", "frame_step")
        np.savez_compressed(npz_path, **{k: v for k, v in self.arrays.items() if k not in skip})
        with open(meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)


def package_versions() -> dict[str, str]:
    """Versions of the packages the simulation depends on, plus the repository commit."""
    from importlib import metadata  # noqa: PLC0415

    versions = {}
    for dist in ("newton", "warp-lang", "mujoco-core", "mujoco", "mujoco-warp", "numpy"):
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    try:
        root = Path(__file__).resolve().parents[1]
        versions["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        versions["git_commit"] = "unknown"
    return versions


def _jsonable(value):
    if dataclasses.is_dataclass(value):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_episode(
    cfg: Config | None = None,
    durations: dict[str, float] | None = None,
    stop_after: str | None = None,
    part: str = "peg",
    hex_yaw: float = 0.0,
    record_frames: bool = True,
    max_time: float = 60.0,
) -> Episode:
    """Simulate the scripted demo (or a prefix of it) and log it.

    Args:
        cfg: Package configuration; defaults to :func:`default_config`.
        durations: Optional overrides of phase durations by phase name [s].
        stop_after: Optional name of the last phase to run.
        part: ``"peg"`` or ``"hex"``.
        hex_yaw: Yaw of the hex prism [rad].
        record_frames: Whether to keep the body poses of every video frame.
        max_time: Safety limit on simulated time [s].

    Returns:
        The episode with its log arrays and metadata.
    """
    cfg = cfg or default_config()
    wall0 = time.perf_counter()
    scene = build_scene(cfg, part=part, hex_yaw=hex_yaw)
    sim = Sim(scene)
    ctrl = DemoController(scene, sim, durations=durations, stop_after=stop_after)
    sim.set_configuration(ctrl.home_configuration())

    n_control = cfg.control_every
    targets_q = [*scene.arm_q, scene.left_q]
    q_next = np.array([sim.joint_target()[i] for i in targets_q], dtype=np.float64)
    q_prev = q_next.copy()
    frame_dt_steps = 1.0 / (cfg.video.fps * cfg.contact.dt)

    log: dict[str, list] = {
        k: []
        for k in (
            "t", "tactile_forces", "tactile_raw", "phase_id", "finger_force",
            "t_control", "joint_q", "joint_target", "gripper_width", "gripper_command", "ee_pose", "tcp_target",
            "peg_pose", "phase_id_control", "contact_count",
            "frame_t", "frame_step", "frame_body_q", "frame_phase_id", "frame_tactile_index",
        )
    }  # fmt: skip
    joint_cols = [*scene.arm_q, scene.right_q, scene.left_q]
    next_frame = 0

    def record_frame():
        nonlocal next_frame
        log["frame_t"].append(sim.time)
        log["frame_step"].append(sim.step_count)
        log["frame_phase_id"].append(ctrl.phase_id)
        log["frame_tactile_index"].append(len(log["t"]) - 1)
        if record_frames:
            log["frame_body_q"].append(sim.body_q().copy())
        next_frame += 1

    while not ctrl.done and sim.time < max_time:
        phase_in_step = sim.step_count % n_control
        if phase_in_step == 0:
            arm_target, carriage_target = ctrl.update()
            if ctrl.done:
                break
            q_prev = q_next
            q_next = np.append(arm_target, carriage_target)
            tcp, _ = ctrl.tcp_pose()
            body_q = sim.body_q()
            log["t_control"].append(sim.time)
            log["joint_q"].append(sim.joint_q()[joint_cols].copy())
            log["joint_target"].append(q_next.copy())
            log["gripper_width"].append(ctrl.opening())
            log["gripper_command"].append(ctrl.opening_cmd)
            log["ee_pose"].append(np.concatenate([tcp, body_q[scene.ee_body][3:7]]))
            log["tcp_target"].append(ctrl.tcp_target.copy())
            log["peg_pose"].append(body_q[scene.part_body].copy())
            log["phase_id_control"].append(ctrl.phase_id)
            log["contact_count"].append(sim.contact_count())
        if sim.step_count >= round(next_frame * frame_dt_steps):
            record_frame()
        # joint targets move linearly from the previous to the new solution over one control period
        alpha = (phase_in_step + 1) / n_control
        sim.set_joint_target(targets_q, q_prev + alpha * (q_next - q_prev))
        if sim.step():
            log["t"].append(sim.time)
            log["tactile_forces"].append(sim.tactile.copy())
            log["phase_id"].append(ctrl.phase_id)
            # contact force on the gripper shapes that are not taxels (finger boxes, pad plates)
            log["finger_force"].append(float(np.abs(sim.force_on_shapes(scene.finger_shapes)).sum()))
            if cfg.sensor.emit_raw:
                log["tactile_raw"].append(sim.readout.to_raw(sim.tactile))

    arrays = {}
    for key, values in log.items():
        if not values:
            continue
        arrays[key] = np.asarray(values)
    arrays["tactile_forces"] = arrays["tactile_forces"].astype(np.float32)
    n_sensors = cfg.sensor.n_sensors
    assert arrays["tactile_forces"].shape[1:] == (n_sensors, 16, 3)

    success = bool(ctrl.inserted()) if scene.hole_centre != (0.0, 0.0, 0.0) else False
    readout = sim.readout
    meta = {
        "units": {
            "t": "s",
            "tactile_forces": "N, sensor frame, [x shear, y shear, z normal]; z positive when the skin is pressed",
            "tactile_raw": "counts (placeholder calibration)",
            "finger_force": "N, summed contact force magnitude on the finger boxes and pad plates (not taxels)",
            "joint_q": "rad (6 arm joints), m (right carriage, left carriage)",
            "gripper_width": "m, distance between the two skin surfaces",
            "ee_pose": "m + quaternion (x, y, z, w): tool-centre-point position, end-effector orientation",
            "peg_pose": "m + quaternion (x, y, z, w)",
        },
        "shapes": {k: list(v.shape) for k, v in arrays.items() if k not in ("frame_body_q",)},
        "sensor_frame": (
            "origin at the centre of the skin surface; +z out of the skin toward the opposite finger; "
            "+y toward the cable (wrist); +x along a taxel row (right-handed)"
        ),
        "taxel_order": list(cfg.taxel_order),
        "taxel_order_meaning": "taxel_order[row * 4 + col] = driver index of sim cell (row along +y, col along +x)",
        "sign_flags": {"sign_x": cfg.sensor.sign_x, "sign_y": cfg.sensor.sign_y},
        "n_sensors": n_sensors,
        "sim_timestep": cfg.contact.dt,
        "tactile_hz": cfg.sensor.tactile_hz,
        "control_hz": cfg.demo.control_hz,
        "contact_parameters": _jsonable(cfg.contact),
        "phase_names": list(cfg.demo.phase_names),
        "phase_results": [_jsonable(r) for r in ctrl.results],
        "success": success,
        "insert_stop": _jsonable(ctrl.insert_stop),
        "saturated_readings": readout.saturated_count,
        "negative_z_readings": readout.negative_z_count,
        "min_normal_before_clip": readout.min_z,
        "device": str(scene.model.device),
        "seed": cfg.demo.seed,
        "versions": package_versions(),
        "config": _jsonable(cfg),
    }
    return Episode(
        cfg=cfg,
        scene=scene,
        success=success,
        phase_results=list(ctrl.results),
        arrays=arrays,
        meta=meta,
        wall_time=time.perf_counter() - wall0,
    )


def summarize(episode: Episode) -> str:
    """Human-readable phase table with the tactile signal seen in each phase."""
    a = episode.arrays
    forces = a["tactile_forces"][:, 0]
    lines = [f"{'phase':<14}{'t0':>6}{'t1':>7}  {'ok':<4}{'sum z [N]':>10}{'sum x [N]':>10}{'sum y [N]':>10}  check"]
    for result in episode.phase_results:
        pid = episode.cfg.demo.phase_names.index(result.name)
        mask = a["phase_id"] == pid
        if mask.any():
            tail = forces[mask][-max(1, int(mask.sum() * 0.3)) :]  # last 30 % of the phase
            sums = tail.sum(axis=1).mean(axis=0)
        else:
            sums = np.zeros(3)
        lines.append(
            f"{result.name:<14}{result.start:>6.2f}{result.end:>7.2f}  {'yes' if result.success else 'NO':<4}"
            f"{sums[2]:>10.3f}{sums[0]:>10.3f}{sums[1]:>10.3f}  {result.detail}"
        )
    lines.append(f"inserted: {episode.success}; simulated {a['t'][-1]:.2f} s in {episode.wall_time:.1f} s wall time")
    return "\n".join(lines)


def run_demo(
    cfg: Config | None = None,
    output_dir: Path = OUTPUT_DIR,
    name: str = "demo",
    video: bool = True,
    video_scale: float = 1.0,
    part: str = "peg",
    hex_yaw: float = 0.0,
) -> tuple[Episode, dict[str, Path]]:
    """Run the demo once and write the video, the log and the metadata.

    Args:
        cfg: Package configuration; defaults to :func:`default_config`.
        output_dir: Directory for ``<name>.mp4``, ``<name>_log.npz`` and ``<name>_meta.json``.
        name: Base name of the output files.
        video: Whether to render the video.
        video_scale: Resolution scale of the video (1.0 gives 1600 x 720).
        part: ``"peg"`` (full pick-and-insert) or ``"hex"`` (grasp, lift and hold only).
        hex_yaw: Yaw of the hex prism [rad].

    Returns:
        The episode and the paths that were written (keys ``"npz"``, ``"meta"`` and, with video, ``"video"``).
    """
    output_dir = Path(output_dir)
    stop_after = None if part == "peg" else "static hold"
    episode = run_episode(cfg, part=part, hex_yaw=hex_yaw, stop_after=stop_after, record_frames=video)
    paths = {"npz": output_dir / f"{name}_log.npz", "meta": output_dir / f"{name}_meta.json"}
    if video:
        from xela_umi_sim.video import render_video  # noqa: PLC0415

        paths["video"] = output_dir / f"{name}.mp4"
        route = render_video(episode, paths["video"], scale=video_scale)
        episode.meta["video"] = {"path": str(paths["video"]), "render_route": route}
    episode.save(paths["npz"], paths["meta"])
    return episode, paths


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="Warp device (default: CUDA if available, else CPU).")
    parser.add_argument("--n-sensors", type=int, default=None, choices=(1, 2), help="Number of sensing pads.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Where to write the video and logs.")
    parser.add_argument("--name", default="demo", help="Base name of the output files.")
    parser.add_argument("--no-video", action="store_true", help="Simulate and log only.")
    parser.add_argument("--renderer", default=None, choices=("auto", "gl", "camera", "rtx"), help="Rendering route.")
    parser.add_argument("--video-scale", type=float, default=1.0, help="Scale factor of the video resolution.")
    parser.add_argument("--part", default="peg", choices=("peg", "hex"), help="Part to grasp.")
    parser.add_argument("--hex-yaw-deg", type=float, default=0.0, help="Yaw of the hex prism (0: flats, 30: corners).")
    parser.add_argument("--raw", action="store_true", help="Also log placeholder raw counts.")
    parser.add_argument("--realism", action="store_true", help="Enable the sensor realism layer.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    import warp as wp  # noqa: PLC0415

    wp.config.quiet = True

    cfg = default_config()
    cfg.device = args.device
    if args.n_sensors is not None:
        cfg.sensor.n_sensors = args.n_sensors
    if args.renderer is not None:
        cfg.video.renderer = args.renderer
    cfg.sensor.emit_raw = args.raw
    cfg.sensor.realism = args.realism

    episode, paths = run_demo(
        cfg,
        args.output_dir,
        name=args.name,
        video=not args.no_video,
        video_scale=args.video_scale,
        part=args.part,
        hex_yaw=float(np.radians(args.hex_yaw_deg)),
    )
    print(summarize(episode))
    for key, path in paths.items():
        route = f" (render route: {episode.meta['video']['render_route']})" if key == "video" else ""
        print(f"wrote {path}{route}")
    if args.part == "peg" and not episode.success:
        print("FAILED: the peg was not inserted")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
