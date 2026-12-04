# SPDX-License-Identifier: Apache-2.0
"""Contact study: score the three contact models on the same bare-fingertip bench.

    python xela_umi_sim/contact_study.py --model mujoco --device cpu
    python xela_umi_sim/contact_study.py --model newton --device cpu
    python xela_umi_sim/contact_study.py --model hydroelastic --device cuda:0

Each run prints one scorecard and can write it as JSON. The checks:

* press: a flat 5 N box rests on the pad. Sum of z, spread over the taxels, how far the box
  sinks into the skin, and how steady the reading is.
* shear: a 2 N push in the pad plane. Sum of shear, and how fast the box creeps.
* half cover: a narrower box whose two edges run through the middle of the outer taxel columns.
  An elastic skin loads a half-covered taxel half as much as a covered one.
* tilt: the 5 N box with a torque about a pad axis. An elastic skin answers with a pressure that
  grows linearly across the pad; the expected taxel forces follow from the force and the torque.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp

from xela_umi_sim.config import Config, default_config
from xela_umi_sim.scene import BENCH_HEIGHT, bench_sensor_rotation, build_bench
from xela_umi_sim.sim import Sim
from xela_umi_sim.xela_pad import cell_of_index

BOX_WEIGHT = 5.0
BOX_HALF = (0.015, 0.015, 0.010)
PUSH = 2.0
TILT_TORQUE = 0.010
LOAD_TIME = 1.0


def make_config(args) -> Config:
    """Default configuration with the requested contact model and overrides."""
    cfg = default_config()
    cfg.device = args.device
    cfg.contact.model = args.model
    for item in args.cfg or []:
        key, value = item.split("=", 1)
        obj = cfg
        *path, last = key.split(".")
        for name in path:
            obj = getattr(obj, name)
        if not hasattr(obj, last):
            raise AttributeError(f"no config field {key}")
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
        setattr(obj, last, value)
    return cfg


def taxel_x(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Sensor-frame x and y of each taxel in driver order [m]."""
    cells = cell_of_index(cfg.taxel_order)
    centres = np.array(cfg.pad.taxel_centres)
    return centres[cells[:, 1]], centres[cells[:, 0]]


def ramp(sim: Sim, body: int, force, torque=(0.0, 0.0, 0.0), ramp_time: float = 0.3, hold: float = 0.7) -> None:
    """Apply a world-frame force and torque slowly: linear ramp, then hold."""
    steps = round(ramp_time / sim.dt)
    for i in range(steps):
        s = (i + 1) / steps
        sim.set_body_force(body, np.asarray(force) * s, np.asarray(torque) * s)
        sim.step()
    sim.run(hold)


def lower_box(sim: Sim, scene, hold: float = 1.0) -> None:
    """Lower the box gently: carry its weight at first and release it over ``LOAD_TIME``.

    A dropped box enters the skin with speed, and a soft MuJoCo contact answers on its own time
    constant whatever the mass, so even a 0.1 mm drop overshoots by a millimetre or more.
    """
    steps = round(LOAD_TIME / sim.dt)
    for i in range(steps):
        sim.set_body_force(scene.probe_body, (0.0, 0.0, BOX_WEIGHT * (1.0 - (i + 1) / steps)))
        sim.step()
    sim.set_body_force(scene.probe_body, (0.0, 0.0, 0.0))
    sim.run(hold)


def read(sim: Sim) -> np.ndarray:
    return sim.sample_tactile()[0].astype(np.float64)


def sink(sim: Sim, scene) -> float:
    """How far the box's lower face is below the unloaded skin surface [m]."""
    return float(BENCH_HEIGHT - (sim.body_q()[scene.probe_body][2] - BOX_HALF[2]))


def check_press(cfg: Config) -> dict:
    scene = build_bench(cfg, probe="box", box_half=BOX_HALF, box_weight=BOX_WEIGHT)
    sim = Sim(scene)
    lower_box(sim, scene)
    trace = []
    for _ in range(300):
        sim.step()
        if sim.step_count % sim.tactile_every == 0:
            trace.append(sim.tactile[0].astype(np.float64).sum(axis=0)[2])
    out = read(sim)
    z = out[:, 2]
    result = {
        "sum_z": float(z.sum()),
        "sum_shear": float(np.hypot(out[:, 0].sum(), out[:, 1].sum())),
        "taxel_min": float(z.min()),
        "taxel_max": float(z.max()),
        "sink_mm": 1e3 * sink(sim, scene),
        "sum_z_std": float(np.std(trace)),
        "contacts": sim.contact_count(),
        "min_z_reading": float(z.min()),
    }
    # shear: push along sensor x at the height of the skin, so the push adds no tipping torque
    r_ws = bench_sensor_rotation(cfg)
    push = PUSH * r_ws[:, 0]
    lever = np.array([0.0, 0.0, -(sim.body_q()[scene.probe_body][2] - BENCH_HEIGHT)])
    ramp(sim, scene.probe_body, push, np.cross(lever, push))
    p0, t0 = sim.body_q()[scene.probe_body][:3].copy(), sim.time
    sim.run(1.0)
    out = read(sim)
    creep = np.linalg.norm(sim.body_q()[scene.probe_body][:3] - p0) / (sim.time - t0)
    result.update(
        shear_x=float(cfg.sensor.sign_x * out[:, 0].sum()),
        shear_cross=float(abs(out[:, 1].sum())),
        shear_sum_z=float(out[:, 2].sum()),
        creep_mm_per_s=1e3 * float(creep),
    )
    return result


def check_half_cover(cfg: Config) -> dict:
    """Box edges through the middle of the two outer taxel columns (sensor x)."""
    edge = float(cfg.pad.taxel_centres[3])
    r_ws = bench_sensor_rotation(cfg)
    # half extents in world axes: narrow along the sensor x axis, wide along the sensor y axis
    half = np.abs(r_ws[:, 0]) * edge + np.abs(r_ws[:, 1]) * BOX_HALF[1]
    scene = build_bench(
        cfg, probe="box", box_half=(float(half[0]), float(half[1]), BOX_HALF[2]), box_weight=BOX_WEIGHT, box_yaw=0.0
    )
    sim = Sim(scene)
    lower_box(sim, scene)
    out = read(sim)
    x, _ = taxel_x(cfg)
    outer = np.abs(x) > 0.5 * edge
    return {
        "sum_z": float(out[:, 2].sum()),
        "outer_mean": float(out[outer, 2].mean()),
        "inner_mean": float(out[~outer, 2].mean()),
        "outer_over_inner": float(out[outer, 2].mean() / max(out[~outer, 2].mean(), 1e-9)),
        "expected_outer_over_inner": 0.5,
        "sink_mm": 1e3 * sink(sim, scene),
    }


def check_tilt(cfg: Config) -> dict:
    """5 N box with a torque about the sensor y axis; compare with a linear pressure field."""
    scene = build_bench(cfg, probe="box", box_half=BOX_HALF, box_weight=BOX_WEIGHT)
    sim = Sim(scene)
    lower_box(sim, scene)
    r_ws = bench_sensor_rotation(cfg)
    ramp(sim, scene.probe_body, (0.0, 0.0, 0.0), TILT_TORQUE * r_ws[:, 1])
    out = read(sim)
    x, _ = taxel_x(cfg)
    z = out[:, 2]
    # a torque +M about sensor y on the box presses its +x side into the skin
    slope_expected = TILT_TORQUE / float((x**2).sum())
    expected = BOX_WEIGHT / 16.0 + slope_expected * x
    slope = float(np.polyfit(x, z, 1)[0])
    columns = {f"x={1e3 * v:+.2f}mm": float(z[np.isclose(x, v)].mean()) for v in sorted(set(x.tolist()))}
    return {
        "sum_z": float(z.sum()),
        "slope_N_per_m": slope,
        "slope_expected": slope_expected,
        "slope_ratio": slope / slope_expected,
        "rms_error_vs_linear_N": float(np.sqrt(np.mean((z - expected) ** 2))),
        "column_means": columns,
        "min_z_reading": float(z.min()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="mujoco", choices=("mujoco", "newton", "hydroelastic"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--cfg", action="append", help="config override, e.g. contact.skin_ke=80.0")
    parser.add_argument("--checks", default="press,half,tilt")
    parser.add_argument("--json", type=Path, default=None, help="write the scorecard here")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args(argv)
    wp.config.quiet = True
    cfg = make_config(args)
    card = {"model": args.model, "tag": args.tag or args.model, "overrides": args.cfg or []}
    checks = {"press": check_press, "half": check_half_cover, "tilt": check_tilt}
    for name in args.checks.split(","):
        t0 = time.perf_counter()
        try:
            card[name] = checks[name](cfg)
        except Exception as exc:
            card[name] = {"error": f"{type(exc).__name__}: {exc}"}
        card[name]["wall_s"] = round(time.perf_counter() - t0, 1)
        print(f"[{card['tag']}] {name}: " + json.dumps(card[name], default=float))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(card, indent=2, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
