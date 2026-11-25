# SPDX-License-Identifier: Apache-2.0
"""Checkpoints of build phases 0-3: prints the measured numbers and writes one screenshot each.

Run from the Newton repository root::

    python xela_umi_sim/phase_checks.py            # all phases
    python xela_umi_sim/phase_checks.py phase2     # one phase

Screenshots go to ``xela_umi_sim/outputs/phase<N>.png``. Phases 4-6 are covered by
``pytest xela_umi_sim/tests`` and ``python xela_umi_sim/run_demo.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # executed as a script: make the package importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp

import newton
from xela_umi_sim.config import OUTPUT_DIR, Config, default_config
from xela_umi_sim.controller import ArmIK, min_jerk
from xela_umi_sim.render import SceneRenderer, draw_frame_axes
from xela_umi_sim.scene import build_scene
from xela_umi_sim.sim import Sim
from xela_umi_sim.video import camera_pose, save_png
from xela_umi_sim.xela_pad import quat_to_matrix, sensor_pose_world


def say(text: str = "") -> None:
    print(text)


def tcp_position(sim: Sim) -> np.ndarray:
    q = sim.body_q()[sim.scene.ee_body]
    return q[:3] + quat_to_matrix(q[3:7]) @ np.array(sim.scene.tcp_offset)


def home_sim(cfg: Config, part: str = "none", with_fixture: bool = False) -> tuple[Sim, np.ndarray]:
    """Full scene with the arm at the IK solution of the home pose."""
    scene = build_scene(cfg, part=part, with_fixture=with_fixture)
    sim = Sim(scene)
    ik = ArmIK(cfg, scene.tcp_offset)
    q_home = ik.solve(np.array(cfg.base_position) + np.array(cfg.demo.home_tcp_offset), iterations=200)
    q = {index: float(v) for index, v in zip(scene.arm_q, q_home, strict=True)}
    q[scene.left_q] = q[scene.right_q] = scene.opening_to_q(cfg.gripper.open_width)
    sim.set_configuration(q)
    return sim, q_home


def phase0(cfg: Config) -> bool:
    """Run an existing Newton robot manipulation example headless and save one frame."""
    from newton.examples.ik import example_ik_cube_stacking as example_module  # noqa: PLC0415

    args = example_module.Example.create_parser().parse_args([])
    args.world_count = 1
    args.headless = True
    example = example_module.Example(newton.viewer.ViewerNull(num_frames=120), args)
    for _ in range(120):
        example.step()
    body_q = example.state_0.body_q.numpy()
    centre = body_q[:, :3].mean(axis=0)
    renderer = SceneRenderer(example.model, cfg)
    image = renderer.render(example.state_0, centre + np.array([1.1, -1.1, 0.8]), centre, 40.0)
    save_png(image, OUTPUT_DIR / "phase0.png")
    renderer.close()
    ok = bool(image.std() > 5.0)
    say(f"phase 0: example ik_cube_stacking ran 120 frames on {example.model.device}; render route '{renderer.route}'")
    say(f"phase 0: wrote {OUTPUT_DIR / 'phase0.png'} (image contrast ok: {ok})")
    return ok


def phase1(cfg: Config) -> bool:
    """Table and arm: joint table, hold drift, 1 s move overshoot, three joint-space waypoints."""
    sim, q_home = home_sim(cfg)
    scene, model = sim.scene, sim.model
    mj = sim.solver.mj_model
    say("phase 1: joints (name, type, lower, upper, armature, friction loss, target kp, target kd)")
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    arm, fric = model.joint_armature.numpy(), model.joint_friction.numpy()
    ke, kd = model.joint_target_ke.numpy(), model.joint_target_kd.numpy()
    qd_start = model.joint_qd_start.numpy()
    joint_type = model.joint_type.numpy()
    type_names = {int(getattr(newton.JointType, n)): n for n in dir(newton.JointType) if n.isupper()}
    for j, label in enumerate(model.joint_label):
        name = label.rsplit("/", 1)[-1]
        if (
            joint_type[j] not in (int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC))
            or "joint" not in name
        ):
            continue
        d = qd_start[j]
        say(
            f"  {name:<22}{type_names.get(int(joint_type[j]), '?'):<10}{lower[d]:9.4f}{upper[d]:9.4f}"
            f"{arm[d]:8.4f}{fric[d]:6.2f}{ke[d]:8.1f}{kd[d]:7.1f}"
        )
    say(
        f"  MuJoCo actuators: {mj.nu} (gains {mj.actuator_gainprm[:, 0].tolist()}, force ranges {mj.actuator_forcerange.tolist()})"
    )
    say(
        f"  equality constraints: {mj.neq} (carriage coupling solref {mj.eq_solref[0].tolist()}); the single gripper actuator drives the left carriage"
    )
    say(
        f"  gravity compensation: body gravcomp {sorted(set(mj.body_gravcomp.tolist()))}, joint actuatorgravcomp {sorted(set(mj.jnt_actgravcomp.tolist()))}"
    )

    # hold under gravity for 5 s
    start = tcp_position(sim)
    drift = 0.0
    for _ in range(50):
        sim.run(0.1)
        drift = max(drift, float(np.linalg.norm(tcp_position(sim) - start)))
    say(f"phase 1: hold 5 s at home: max end-effector drift {drift * 1e3:.3f} mm (target < 1 mm)")

    # three joint-space waypoints, 1 s each, with the same feedforward the demo uses
    waypoints = [
        q_home + np.array(d)
        for d in ((0.35, -0.10, -0.20, 0.25, 0.0, 0.3), (-0.35, 0.05, -0.35, 0.30, 0.2, -0.3), (0.0,) * 6)
    ]
    kp, kv = ke[scene.arm_qd], kd[scene.arm_qd]
    ff_time = kv / kp + cfg.arm.feedforward_lead if cfg.arm.velocity_feedforward else 0.0
    overshoot_max, reach_max = 0.0, 0.0
    q_from = q_home
    for q_to in waypoints:
        steps = round(1.0 / sim.dt)
        prev = q_from
        start = tcp_position(sim)
        track = []
        for i in range(steps):
            q_des = q_from + min_jerk((i + 1) / steps) * (q_to - q_from)
            sim.set_joint_target(scene.arm_q, q_des + ff_time * (q_des - prev) / sim.dt)
            prev = q_des
            sim.step()
            if i % 10 == 0:
                track.append(tcp_position(sim))
        sim.set_joint_target(scene.arm_q, q_to)
        for _ in range(100):  # one more second to settle
            sim.run(0.01)
            track.append(tcp_position(sim))
        # overshoot: how far the tool travels past its final position along the direction of the move
        final = track[-1]
        direction = (final - start) / np.linalg.norm(final - start)
        overshoot_max = max(overshoot_max, *(float(np.dot(p - final, direction)) for p in track))
        reach_max = max(reach_max, float(np.abs(sim.joint_q()[scene.arm_q] - q_to).max()))
        q_from = q_to
    say(
        f"phase 1: three 1 s joint-space moves: max overshoot {overshoot_max * 1e3:.3f} mm (target < 2 mm), max final joint error {reach_max * 1e3:.2f} mrad"
    )

    renderer = SceneRenderer(model, cfg)
    eye, target = camera_pose(cfg)
    save_png(renderer.render(sim.state, eye + np.array([0.25, -0.25, 0.25]), target, 45.0), OUTPUT_DIR / "phase1.png")
    renderer.close()
    Sim(scene, save_to_mjcf=str(OUTPUT_DIR / "phase1_model.xml"))
    say(f"phase 1: wrote {OUTPUT_DIR / 'phase1.png'} and the MuJoCo model dump {OUTPUT_DIR / 'phase1_model.xml'}")
    return drift < 1.0e-3 and overshoot_max < 2.0e-3


def phase2(cfg: Config) -> bool:
    """UMI fingers and pad: open/close on nothing without jitter, close-up with taxels and sensor axes."""
    sim, _ = home_sim(cfg)
    scene = sim.scene
    widths, jitter, tactile_max = [], 0.0, 0.0
    for opening in (0.0, cfg.gripper.opening_max, 0.0, cfg.gripper.open_width):
        start_cmd = sim.joint_target()[scene.left_q]
        end_cmd = scene.opening_to_q(opening)
        steps = round(cfg.gripper.close_ramp_time / sim.dt)
        for i in range(steps):
            sim.set_joint_target(scene.left_q, start_cmd + (i + 1) / steps * (end_cmd - start_cmd))
            sim.step()
            tactile_max = max(tactile_max, float(np.abs(sim.tactile).max()))
        sim.run(0.3)
        samples = []
        for _ in range(200):
            sim.step()
            q = sim.joint_q()
            samples.append((q[scene.left_q], q[scene.right_q]))
            tactile_max = max(tactile_max, float(np.abs(sim.tactile).max()))
        samples = np.array(samples)
        jitter = max(jitter, float(samples.std(axis=0).max()))
        widths.append((opening, scene.q_to_opening(float(samples[-1].mean())), float(samples[-1, 1] - samples[-1, 0])))
    for opening, measured, diff in widths:
        say(
            f"phase 2: commanded opening {opening * 1e3:5.1f} mm -> measured {measured * 1e3:6.2f} mm, right - left carriage {diff * 1e3:+.3f} mm"
        )
    say(
        f"phase 2: carriage jitter at rest {jitter * 1e6:.2f} um (std), max |tactile| while cycling {tactile_max:.2e} N"
    )

    renderer = SceneRenderer(sim.model, cfg)
    body_q = sim.body_q()
    origin, r_ws = sensor_pose_world(next(p for p in scene.pads if p.sensing), body_q)
    eye = origin + r_ws @ np.array([0.035, 0.012, 0.085])
    image = renderer.render(sim.state, eye, origin, 24.0, 720, 720)
    image = draw_frame_axes(image, origin, r_ws, eye, origin, 24.0, length=0.012)
    save_png(image, OUTPUT_DIR / "phase2.png")
    renderer.close()
    say(f"phase 2: wrote {OUTPUT_DIR / 'phase2.png'} (4 x 4 taxels with the sensor frame: x red, y green, z blue)")
    return jitter < 5.0e-6 and tactile_max < 1.0e-3


def phase3(cfg: Config) -> bool:
    """Tactile readout: with no contact all 48 values stay below 1e-3 N for 2 s of sim."""
    sim, _ = home_sim(cfg, part="peg", with_fixture=True)
    worst = 0.0
    for _ in range(round(2.0 / sim.dt)):
        if sim.step():
            assert sim.tactile.shape == (cfg.sensor.n_sensors, 16, 3) and sim.tactile.dtype == np.float32
            worst = max(worst, float(np.abs(sim.tactile).max()))
    say(
        f"phase 3: 2 s without contact, {sim.tactile_samples} samples at {cfg.sensor.tactile_hz:g} Hz: max |value| {worst:.2e} N (target < 1e-3 N)"
    )
    renderer = SceneRenderer(sim.model, cfg)
    eye, target = camera_pose(cfg)
    save_png(renderer.render(sim.state, eye, target, cfg.video.camera_fov_deg), OUTPUT_DIR / "phase3.png")
    renderer.close()
    say(f"phase 3: wrote {OUTPUT_DIR / 'phase3.png'}")
    return worst < 1.0e-3


PHASES = {"phase0": phase0, "phase1": phase1, "phase2": phase2, "phase3": phase3}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phases", nargs="*", default=["all"], help="phase0 phase1 phase2 phase3 (default: all)")
    parser.add_argument("--device", default=None, help="Warp device (default: CUDA if available, else CPU).")
    args = parser.parse_args(argv)
    wp.config.quiet = True
    if args.device:
        wp.set_device(args.device)
    names = list(PHASES) if "all" in args.phases else args.phases
    results = {}
    for name in names:
        cfg = default_config()
        cfg.device = args.device
        results[name] = PHASES[name](cfg)
        say()
    for name, ok in results.items():
        say(f"{name}: {'PASS' if ok else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
