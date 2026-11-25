# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures of the validation tests on the bare-fingertip bench (T1, T3-T5).

Environment variables:

* ``XELA_SIM_DEVICE``: Warp device for the tests (default: CUDA if available, else CPU).
"""

from __future__ import annotations

import os

import pytest
import warp as wp

from xela_umi_sim.config import Config, default_config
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
