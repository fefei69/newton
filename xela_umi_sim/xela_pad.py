# SPDX-License-Identifier: Apache-2.0
"""XELA uSPa44 pad: taxel collision shapes and the ``(n_sensors, 16, 3)`` readout.

Each taxel is its own small box on the fingertip body. The contact force on that
box, rotated into the sensor frame, is the taxel's reading; no extra bodies or
joints are involved.

Sensor frame (Q2 default): origin at the centre of the skin surface, +z out of
the skin toward the opposite finger, +y toward the cable (wrist), +x along a
taxel row so that x, y, z is right-handed.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton
from newton.sensors import SensorContact

from .config import Config
from .sensor_model import SensorModel

logger = logging.getLogger("xela_umi_sim")

N_TAXELS = 16
GRID = 4
SOLREF_MODE_RAW = 1
"""Value of the ``mujoco:solref_mode`` shape attribute that makes SolverMuJoCo use ``mujoco:solref`` verbatim."""
SOLREF_MODE_FORCE_SPACE = 0
"""Value of ``mujoco:solref_mode`` that makes SolverMuJoCo treat the shape's ``ke``/``kd`` as N/m and N*s/m
per contact point (Newton contacts only; both shapes of a pair must use it)."""


@dataclass
class PadHandle:
    """Shapes and frame of one pad after it was added to a builder."""

    name: str
    body: int
    """Index of the body that carries the pad (-1 for the static world)."""
    xform: wp.transform
    """Sensor frame expressed in the body frame."""
    taxel_shapes: list[int] = field(default_factory=list)
    """Shape index of each taxel in sim-grid order ``k = row * 4 + col``."""
    plate_shape: int = -1
    sensing: bool = True
    """False for the passive pad of the second finger."""


def material_attributes(solref: tuple[float, float], solimp: tuple[float, ...], condim: int) -> dict:
    """Per-shape MuJoCo attributes that pin solref/solimp/condim to the configured raw values."""
    return {
        "mujoco:solref": wp.vec2(*solref),
        "mujoco:solref_mode": SOLREF_MODE_RAW,
        "mujoco:geom_solimp": tuple(float(v) for v in solimp),
        "mujoco:condim": int(condim),
    }


def contact_attributes(cfg: Config, kind: str) -> dict:
    """Per-shape MuJoCo attributes of one material for the configured contact model.

    Args:
        cfg: Package configuration.
        kind: ``"skin"``, ``"part"`` or ``"rigid"``.
    """
    con = cfg.contact
    if con.model == "mujoco":
        solref, solimp = getattr(con, f"{kind}_solref"), getattr(con, f"{kind}_solimp")
        return material_attributes(solref, solimp, con.condim)
    d = float(con.force_impedance)
    return {
        "mujoco:solref_mode": SOLREF_MODE_FORCE_SPACE,
        "mujoco:geom_solimp": (d, d, 0.001, 0.5, 2.0),
        "mujoco:condim": int(con.condim),
        # the skin decides the gains and the friction of every contact it takes part in
        "mujoco:geom_priority": 1 if kind == "skin" else 0,
    }


def contact_shape_cfg(
    cfg: Config, kind: str, mu: float, density: float = 0.0, visible: bool = True
) -> newton.ModelBuilder.ShapeConfig:
    """Shape configuration of one material for the configured contact model.

    Args:
        cfg: Package configuration.
        kind: ``"skin"``, ``"part"`` or ``"rigid"``.
        mu: Sliding friction coefficient.
        density: Density [kg/m^3]; 0 for shapes whose body has an explicit mass.
        visible: Whether the shape is drawn.
    """
    con = cfg.contact
    shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=density,
        mu=mu,
        mu_torsional=con.mu_torsional,
        mu_rolling=con.mu_rolling,
        gap=con.contact_gap,
        is_visible=visible,
    )
    if con.model == "mujoco":
        return shape_cfg
    soft = kind == "skin"
    shape_cfg.ke = con.skin_ke if soft else con.stiff_ke
    shape_cfg.kd = con.skin_kd if soft else con.stiff_kd
    shape_cfg.kf = con.skin_kf if soft else con.stiff_kf
    if con.model == "hydroelastic" and kind in ("skin", "part"):
        shape_cfg.is_hydroelastic = True
        shape_cfg.kh = con.skin_kh if soft else con.part_kh
        shape_cfg.sdf_max_resolution = con.sdf_max_resolution
        shape_cfg.sdf_narrow_band_range = (-con.sdf_band, con.sdf_band)
    return shape_cfg


def add_pad(
    builder: newton.ModelBuilder,
    body: int,
    xform: wp.transform,
    cfg: Config,
    name: str,
    sensing: bool = True,
) -> PadHandle:
    """Add a base plate and 16 taxel boxes to ``body``.

    Args:
        builder: Model builder; ``SolverMuJoCo.register_custom_attributes`` must have been called on it.
        body: Body that carries the pad, or -1 for the static world.
        xform: Sensor frame in the body frame (origin on the skin surface, +z out of the skin).
        cfg: Package configuration.
        name: Label prefix of the pad's shapes, e.g. ``"xela0"``.
        sensing: Whether this pad is read out as a sensor.

    Returns:
        Handle with the shape indices and the sensor frame.
    """
    pad, con = cfg.pad, cfg.contact
    plate_cfg = contact_shape_cfg(cfg, "rigid", cfg.finger.mu, density=pad.density)
    skin_cfg = contact_shape_cfg(cfg, "skin", con.mu_skin, density=pad.density)
    handle = PadHandle(name=name, body=body, xform=xform, sensing=sensing)

    plate_local = wp.transform((0.0, 0.0, -(pad.taxel_thickness + 0.5 * pad.plate_thickness)), wp.quat_identity())
    handle.plate_shape = builder.add_shape_box(
        body,
        xform=wp.transform_multiply(xform, plate_local),
        hx=0.5 * pad.plate_size_x,
        hy=0.5 * pad.plate_size_y,
        hz=0.5 * pad.plate_thickness,
        cfg=plate_cfg,
        color=pad.plate_color,
        label=f"{name}/plate",
        custom_attributes=contact_attributes(cfg, "rigid"),
    )

    centres = pad.taxel_centres
    half = 0.5 * pad.taxel_face
    for row in range(GRID):
        for col in range(GRID):
            local = wp.transform((centres[col], centres[row], -0.5 * pad.taxel_thickness), wp.quat_identity())
            shape = builder.add_shape_box(
                body,
                xform=wp.transform_multiply(xform, local),
                hx=half,
                hy=half,
                hz=0.5 * pad.taxel_thickness,
                cfg=skin_cfg,
                color=pad.taxel_color if sensing else pad.passive_taxel_color,
                label=f"{name}/taxel_{row}_{col}",
                custom_attributes=contact_attributes(cfg, "skin"),
            )
            handle.taxel_shapes.append(shape)
    return handle


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Rotation matrix of a quaternion given as ``(x, y, z, w)``."""
    x, y, z, w = (float(v) for v in q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ]
    )


def sensor_pose_world(pad: PadHandle, body_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World position and rotation ``R_ws`` (world from sensor) of a pad's sensor frame.

    Args:
        pad: Pad handle.
        body_q: Body transforms ``(body_count, 7)`` as position + ``(x, y, z, w)`` quaternion.
    """
    local = np.array(pad.xform, dtype=np.float64)
    r_bs = quat_to_matrix(local[3:7])
    if pad.body < 0:
        return local[:3].copy(), r_bs
    q = np.asarray(body_q[pad.body], dtype=np.float64)
    r_wb = quat_to_matrix(q[3:7])
    return q[:3] + r_wb @ local[:3], r_wb @ r_bs


class XelaReadout:
    """Turns per-taxel contact forces into the real driver's ``forces`` layout.

    Every call to :meth:`read` returns ``tactile_forces`` with shape
    ``(n_sensors, 16, 3)``, ``float32``, in newtons, in the sensor frame:
    index ``[..., 0]`` is x shear, ``[..., 1]`` y shear and ``[..., 2]`` the
    normal force, positive when the skin is pressed. Taxels follow
    ``cfg.taxel_order``, so ``out.reshape(n_sensors, 48)`` equals walking the
    driver's ``forces`` list.
    """

    def __init__(self, model: newton.Model, pads: list[PadHandle], cfg: Config):
        self.cfg = cfg
        self.pads = [p for p in pads if p.sensing]
        self.n_sensors = len(self.pads)
        if self.n_sensors != cfg.sensor.n_sensors:
            raise ValueError(f"expected {cfg.sensor.n_sensors} sensing pad(s), the scene has {self.n_sensors}")
        shapes = [s for pad in self.pads for s in pad.taxel_shapes]
        if len(shapes) != self.n_sensors * N_TAXELS:
            raise ValueError("every sensing pad needs exactly 16 taxel shapes")
        # A list of indices keeps the given order: row s * 16 + k is sensor s, sim cell k.
        self.sensor = SensorContact(model, sensing_shapes=shapes)
        self.order = np.asarray(cfg.taxel_order, dtype=np.int64)
        self.sign = np.array([cfg.sensor.sign_x, cfg.sensor.sign_y, -1.0])
        self.model = SensorModel(cfg) if cfg.sensor.realism else None

        self.samples = 0
        self.saturated_count = 0
        """Number of taxel readings whose normal force was clipped at ``fz_max``."""
        self.negative_z_count = 0
        """Number of taxel readings whose normal force was below ``-negative_z_tolerance`` (a bug)."""
        self.min_z = 0.0
        """Most negative normal reading seen before clipping [N]."""

        self._baseline = None
        self._gain = None
        if cfg.sensor.emit_raw:
            with open(cfg.sensor.raw_calib) as f:
                calib = json.load(f)
            self._baseline = np.asarray(calib["baseline"], dtype=np.float64).reshape(N_TAXELS, 3)
            self._gain = np.asarray(calib["gain"], dtype=np.float64).reshape(N_TAXELS, 3)

    @property
    def solver_observable_kinds(self):
        """Solver observables the readout needs (contact forces)."""
        return self.sensor.solver_observable_kinds

    def sensor_frames(self, state: newton.State) -> list[tuple[np.ndarray, np.ndarray]]:
        """World position and rotation of every sensor frame."""
        body_q = state.body_q.numpy()
        return [sensor_pose_world(pad, body_q) for pad in self.pads]

    def read(self, state: newton.State, contacts: newton.Contacts, observables) -> np.ndarray:
        """Sample the sensor(s).

        Args:
            state: State whose body poses give the sensor frame orientation.
            contacts: The contact buffer the solver step filled.
            observables: Solver observables of that step (must contain ``CONTACT_F``).

        Returns:
            ``tactile_forces``: array of shape ``(n_sensors, 16, 3)``, ``float32`` [N], sensor frame, driver order.
        """
        sc = self.cfg.sensor
        self.sensor.update(state, contacts, observables=observables)
        # Force ON each taxel shape, world frame, including friction.
        f_world = self.sensor.total_force.numpy().astype(np.float64).reshape(self.n_sensors, N_TAXELS, 3)
        body_q = state.body_q.numpy()

        ideal = np.empty((self.n_sensors, N_TAXELS, 3), dtype=np.float64)  # sim-grid order
        for s, pad in enumerate(self.pads):
            _, r_ws = sensor_pose_world(pad, body_q)
            f_s = f_world[s] @ r_ws  # rows are R_ws^T @ f_world: force on the skin in the sensor frame
            ideal[s] = f_s * self.sign  # pressing pushes the skin along -z; the sign makes a press read positive

        # a pulling normal force is a physics bug; check it on the solver's forces, before any noise is added
        z_ideal = ideal[..., 2]
        self.samples += 1
        self.min_z = min(self.min_z, float(z_ideal.min()))
        negative = int((z_ideal < -sc.negative_z_tolerance).sum())
        if negative:
            if self.negative_z_count == 0:
                logger.error(
                    "tactile bug: normal force %.4g N is below -%.1e N (pulling contact)",
                    z_ideal.min(),
                    sc.negative_z_tolerance,
                )
            self.negative_z_count += negative

        out = np.empty_like(ideal)
        for s in range(self.n_sensors):
            grid = ideal[s]
            if self.model is not None:
                grid = self.model.apply(grid.reshape(GRID, GRID, 3), s).reshape(N_TAXELS, 3)
            out[s, self.order] = grid
        z = out[..., 2]
        self.saturated_count += int((z > sc.fz_max).sum())
        np.clip(z, 0.0, sc.fz_max, out=z)

        if sc.quantise:
            out = np.round(out / sc.resolution) * sc.resolution
        out = out.astype(np.float32)
        assert out.shape == (self.n_sensors, N_TAXELS, 3) and out.dtype == np.float32
        return out

    def to_raw(self, forces: np.ndarray) -> np.ndarray:
        """Emulate raw counts: ``baseline + gain * force`` per taxel and axis (placeholder calibration)."""
        if self._baseline is None:
            raise RuntimeError("raw-count emulation is off; set cfg.sensor.emit_raw = True")
        raw = np.rint(self._baseline[None] + self._gain[None] * forces.astype(np.float64)).astype(np.int32)
        assert raw.shape == (self.n_sensors, N_TAXELS, 3)
        return raw


def flat_view(forces: np.ndarray) -> np.ndarray:
    """Policy view ``(n_sensors, 48)``: taxel-major, then x, y, z."""
    return forces.reshape(forces.shape[0], N_TAXELS * 3)


def cell_of_index(order: tuple[int, ...]) -> np.ndarray:
    """Inverse of ``taxel_order``: ``(row, col)`` of each driver index, shape ``(16, 2)``."""
    cells = np.zeros((N_TAXELS, 2), dtype=np.int64)
    for k, idx in enumerate(order):
        cells[idx] = (k // GRID, k % GRID)
    return cells
