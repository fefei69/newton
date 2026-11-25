# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures of the validation tests (T1-T10).

Environment variables:

* ``XELA_SIM_DEVICE``: Warp device for the tests (default: CUDA if available, else CPU).
* ``XELA_SIM_RUNS``: number of full demo runs for T10 (default 5).
* ``XELA_SIM_VIDEO_SCALE``: resolution scale of the test video (default 1.0).
"""

from __future__ import annotations

import os

import pytest
import warp as wp

from xela_umi_sim.config import Config, default_config
from xela_umi_sim.run_demo import run_demo, run_episode
from xela_umi_sim.scene import build_bench
from xela_umi_sim.sim import Sim

wp.config.quiet = True

SETTLE_TIME = 1.0
"""Time the bench box is left to settle before T3 reads it [s]."""


def make_config() -> Config:
    """Default configuration on the device selected for the tests."""
    cfg = default_config()
    cfg.device = os.environ.get("XELA_SIM_DEVICE") or None
    return cfg


@pytest.fixture(scope="session")
def cfg() -> Config:
    return make_config()


@pytest.fixture(scope="module")
def bench_box():
    """Bare fingertip with a 5 N flat box settled on the pad (T1, T3, T5)."""
    scene = build_bench(make_config(), probe="box")
    sim = Sim(scene)
    sim.run(SETTLE_TIME)
    return scene, sim


@pytest.fixture(scope="module")
def bench_spheres():
    """Bare fingertip with one 3 mm poke sphere above every taxel centre (T4)."""
    scene = build_bench(make_config(), probe="spheres")
    return scene, Sim(scene)


@pytest.fixture(scope="session")
def hold_episode():
    """Grasp the 300 g peg, lift it and hold still for 3 s (T2, T6, T7)."""
    return run_episode(make_config(), stop_after="static hold", durations={"static hold": 3.0}, record_frames=False)


@pytest.fixture(scope="session")
def demo_runs(tmp_path_factory):
    """Full demo runs with the same seed: the first through ``run_demo`` with video, the rest log only (T8-T10)."""
    n_runs = int(os.environ.get("XELA_SIM_RUNS", "5"))
    out_dir = tmp_path_factory.mktemp("demo")
    first, paths = run_demo(make_config(), out_dir, video_scale=float(os.environ.get("XELA_SIM_VIDEO_SCALE", "1.0")))
    episodes = [first]
    for _ in range(n_runs - 1):
        episodes.append(run_episode(make_config(), record_frames=False))
    return episodes, paths
