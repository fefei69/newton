# SPDX-License-Identifier: Apache-2.0
"""T1, T3, T4, T5: output contract and pad behaviour on the bare-fingertip bench.

The bench is one fingertip fixed in the world with the pad facing up, so the arm is
out of the physics. T4 and T5 also pin down the taxel order and the sign flags: rerun
them with the real order and signs once the poke test on the real sensor is done (Q2).
"""

from __future__ import annotations

import json

import numpy as np

from xela_umi_sim.config import TAXEL_ORDER
from xela_umi_sim.scene import bench_sensor_rotation, build_bench, build_scene
from xela_umi_sim.sim import Sim
from xela_umi_sim.xela_pad import flat_view

from .conftest import make_config

BOX_WEIGHT = 5.0


def ramp_force(sim, body, force, ramp=0.3, hold=0.5):
    """Apply a world-frame force slowly: linear ramp, then hold."""
    steps = round(ramp / sim.dt)
    for i in range(steps):
        sim.set_body_force(body, np.asarray(force) * (i + 1) / steps)
        sim.step()
    sim.run(hold)


def test_t1_shape_bench(bench_box):
    """T1: (n_sensors, 16, 3) float32 and a (n_sensors, 48) flat view, one sensor."""
    _, sim = bench_box
    out = sim.sample_tactile()
    assert out.shape == (1, 16, 3)
    assert out.dtype == np.float32
    flat = flat_view(out)
    assert flat.shape == (1, 48)
    # taxel-major, then x, y, z: the same order as walking the driver's forces list
    np.testing.assert_array_equal(flat[0, 3 * 5 : 3 * 5 + 3], out[0, 5])


def test_t1_shape_two_sensors():
    """T1 with n_sensors = 2: the passive pad becomes sensor 1."""
    cfg = make_config()
    cfg.sensor.n_sensors = 2
    sim = Sim(build_scene(cfg))
    sim.step()
    out = sim.sample_tactile()
    assert out.shape == (2, 16, 3)
    assert out.dtype == np.float32
    assert flat_view(out).shape == (2, 48)


def test_default_taxel_order_is_row_major_from_cable_side_left():
    """Q2 default: driver index 0 at (x min, y max), counting along +x, then away from the cable."""
    assert len(TAXEL_ORDER) == 16
    assert sorted(TAXEL_ORDER) == list(range(16))
    assert TAXEL_ORDER[3 * 4 + 0] == 0  # cable-side row, -x column
    assert TAXEL_ORDER[3 * 4 + 3] == 3  # cable-side row, +x column
    assert TAXEL_ORDER[0 * 4 + 0] == 12  # tip-side row, -x column


def test_t3_press(bench_box):
    """T3: a flat 5 N box resting on the pad."""
    _, sim = bench_box
    out = sim.sample_tactile()[0].astype(np.float64)
    total = out.sum(axis=0)
    assert abs(total[2] - BOX_WEIGHT) <= 0.05 * BOX_WEIGHT, f"sum z = {total[2]:.4f} N"
    assert abs(total[0]) < 0.02 * BOX_WEIGHT, f"sum x = {total[0]:.4f} N"
    assert abs(total[1]) < 0.02 * BOX_WEIGHT, f"sum y = {total[1]:.4f} N"
    z = out[:, 2]
    assert np.all(np.abs(z - z.mean()) <= 0.15 * z.mean()), f"taxel normals {z}"


def test_t3_static_press_has_no_chatter(bench_box):
    """Contact-parameter target: no force chatter in a static press."""
    _, sim = bench_box
    totals = []
    for _ in range(30):
        sim.run(0.01)
        totals.append(float(sim.tactile[0, :, 2].sum()))
    assert np.std(totals) < 0.005 * BOX_WEIGHT, f"sum z std {np.std(totals):.5f} N"


def test_t5_shear(bench_box):
    """T5: slow sideways push below the friction limit, +x then +y in the sensor frame."""
    scene, sim = bench_box
    cfg = scene.cfg
    r_ws = bench_sensor_rotation(cfg)
    push = 2.0
    signs = (cfg.sensor.sign_x, cfg.sensor.sign_y)
    for axis in (0, 1):
        ramp_force(sim, scene.probe_body, push * r_ws[:, axis])
        total = sim.tactile[0].astype(np.float64).sum(axis=0)
        expected = signs[axis] * push
        assert abs(total[axis] - expected) <= 0.10 * push, f"axis {axis}: shear {total[axis]:.4f} N for a {push} N push"
        assert np.sign(total[axis]) == np.sign(expected)
        assert abs(total[1 - axis]) < 0.05 * push, f"axis {axis}: cross shear {total[1 - axis]:.4f} N"
        assert abs(total[2] - BOX_WEIGHT) <= 0.05 * BOX_WEIGHT
        sim.set_body_force(scene.probe_body, (0.0, 0.0, 0.0))
        sim.run(0.3)


def test_friction_pair_uses_the_larger_coefficient(bench_box):
    """MuJoCo combines a contact pair's friction by taking the larger value: skin 1.0, part 0.8."""
    scene, sim = bench_box
    cfg = scene.cfg
    mu_low, mu_high = sorted((cfg.contact.mu_part, cfg.contact.mu_skin))
    assert mu_high > mu_low
    r_ws = bench_sensor_rotation(cfg)
    half_height = sim.body_q()[scene.probe_body][2] - scene.pad_centre[2]

    def push(magnitude, hold):
        # push in the contact plane: the torque cancels the tipping moment of a force applied at the centre of mass
        force = magnitude * r_ws[:, 0]
        torque = -np.cross([0.0, 0.0, half_height], force)
        before = sim.body_q()[scene.probe_body][:3].copy()
        steps = round(0.3 / sim.dt)
        for i in range(steps):
            sim.set_body_force(scene.probe_body, force * (i + 1) / steps, torque * (i + 1) / steps)
            sim.step()
        sim.run(hold)
        slid = float(np.linalg.norm(sim.body_q()[scene.probe_body][:3] - before))
        total = sim.tactile[0].astype(np.float64).sum(axis=0)
        sim.set_body_force(scene.probe_body)
        sim.run(0.3)
        return slid, total

    # above sqrt(mu_low * mu_high) * W: holds only if the pair uses the larger coefficient
    held = (0.5 * (np.sqrt(mu_low * mu_high) + mu_high)) * BOX_WEIGHT
    slid, total = push(held, hold=0.3)
    assert slid < 0.5e-3, f"box slid {slid * 1e3:.3f} mm under a {held:.2f} N push"
    assert abs(total[0] - cfg.sensor.sign_x * held) <= 0.10 * held
    # above mu_high * W the box must slide
    slid, _ = push(1.1 * mu_high * BOX_WEIGHT, hold=0.1)
    assert slid > 2.0e-3, f"box slid only {slid * 1e3:.3f} mm above the friction limit"


def test_optional_outputs():
    """Raw-count emulation, quantisation and the realism layer keep the contract and are off by default."""
    cfg = make_config()
    assert not (cfg.sensor.emit_raw or cfg.sensor.quantise or cfg.sensor.realism)
    cfg.sensor.emit_raw = True
    cfg.sensor.quantise = True
    sim = Sim(build_bench(cfg, probe="box"))
    sim.run(0.5)
    out = sim.sample_tactile()
    assert out.shape == (1, 16, 3) and out.dtype == np.float32
    steps = out.astype(np.float64) / cfg.sensor.resolution
    assert np.allclose(steps, np.round(steps), atol=1.0e-3), "forces must be multiples of 0.1 gf"
    raw = sim.readout.to_raw(out)
    assert raw.shape == (1, 16, 3) and np.issubdtype(raw.dtype, np.integer)
    with open(cfg.sensor.raw_calib) as f:
        calib = json.load(f)
    assert calib["placeholder"] is True
    expected = np.rint(np.array(calib["baseline"]) + np.array(calib["gain"]) * out[0].astype(np.float64))
    np.testing.assert_array_equal(raw[0], expected.astype(raw.dtype))

    def realistic():
        cfg_r = make_config()
        cfg_r.sensor.realism = True
        sim_r = Sim(build_bench(cfg_r, probe="box"))
        sim_r.run(0.5)
        return sim_r.sample_tactile()

    first, second = realistic(), realistic()
    assert first.shape == (1, 16, 3) and first.dtype == np.float32
    # seeded: the 4 mN noise repeats. The two simulations themselves agree bit for bit on the CPU
    # and within about 1e-7 N on CUDA, hence the tolerance.
    np.testing.assert_allclose(first, second, rtol=0.0, atol=1.0e-5)
    assert float(first[..., 2].min()) >= 0.0
    assert abs(float(first[0, :, 2].sum()) - BOX_WEIGHT) > 1.0e-3  # the layer changes the ideal reading


def test_t4_locate(bench_spheres):
    """T4: a 3 mm sphere pressed on each taxel centre in turn lights up the predicted index."""
    scene, sim = bench_spheres
    order = scene.cfg.taxel_order
    press = 1.0
    hold_up = scene.probe_weight + 0.5  # keeps a probe retracted against its upper stop
    dofs = scene.probe_joint_qd
    sim.set_joint_force(dofs, hold_up)
    sim.run(0.05)
    assert float(np.abs(sim.tactile).max()) < 1.0e-3, "retracted probes must not touch the pad"
    for cell, dof in enumerate(dofs):
        steps = round(0.05 / sim.dt)
        for i in range(steps):  # lower the probe gently, then press with 1 N
            sim.set_joint_force(dof, hold_up + (i + 1) / steps * (scene.probe_weight - press - hold_up))
            sim.step()
        sim.run(0.25)
        z = sim.tactile[0, :, 2].astype(np.float64)
        sim.set_joint_force(dof, hold_up)
        sim.run(0.1)
        expected = order[cell]
        assert abs(z.sum() - press) <= 0.10 * press, f"cell {cell}: sum z = {z.sum():.3f} N for a {press} N press"
        assert int(np.argmax(z)) == expected, f"cell {cell}: lit index {int(np.argmax(z))}, expected {expected}"
        assert z[expected] > 0.70 * z.sum(), f"cell {cell}: pressed taxel carries {z[expected] / z.sum():.0%}"
    assert sim.readout.negative_z_count == 0, f"pulling normal force {sim.readout.min_z:.3f} N"


def test_bench_never_reads_a_pulling_force(bench_box):
    """No bench press or push produced a normal reading below -1e-3 N."""
    _, sim = bench_box
    assert sim.readout.negative_z_count == 0, f"pulling normal force {sim.readout.min_z:.3f} N"
