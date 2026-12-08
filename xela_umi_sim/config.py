# SPDX-License-Identifier: Apache-2.0
"""Every tunable number of the WXAI + UMI gripper + XELA uSPa44 simulation.

Nothing else in the package hard-codes a physical dimension, gain, time or
scale: change a default here (or pass a modified :class:`Config`) instead of
editing code. Units are SI (m, kg, s, N, rad) unless a field name says otherwise.

The assumption tags (A1..A7) and open questions (Q1..Q5) refer to the handover
document; the README lists which defaults were relied on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PKG_DIR / "outputs"

GF_TO_N = 9.80665e-3
"""One gram-force in newtons."""

# --------------------------------------------------------------------------------------
# Taxel order (Q2)
# --------------------------------------------------------------------------------------
# The simulated pad is a 4 x 4 grid of cells ``(row, col)``:
#   row = index along sensor +y (row 0 is the tip-side row, row 3 the cable-side row)
#   col = index along sensor +x (col 0 is at -x)
# flattened as ``k = row * 4 + col``.  ``TAXEL_ORDER[k]`` is the index of that cell in
# the real driver's ``forces`` list, so ``out[TAXEL_ORDER[k]] = sim[k]``.
#
# Default (Q2, unconfirmed): the driver counts row-major from the cable-side-left corner
# as seen from the object side with the cable up, i.e. taxel 0 sits at (x min, y max),
# the index runs along +x first and then away from the cable.
TAXEL_ORDER: tuple[int, ...] = tuple((3 - row) * 4 + col for row in range(4) for col in range(4))


@dataclass
class TableCfg:
    """Static table (A5)."""

    top_size_x: float = 0.8
    """Short side of the top [m]."""
    top_size_y: float = 1.2
    """Long side of the top [m]."""
    height: float = 0.75
    """Height of the top surface above the floor [m]."""
    top_thickness: float = 0.04
    leg_size: float = 0.05
    leg_inset: float = 0.06
    mu: float = 0.6
    color: tuple[float, float, float] = (0.84, 0.78, 0.68)
    leg_color: tuple[float, float, float] = (0.35, 0.35, 0.38)
    floor_color: tuple[float, float, float] = (0.80, 0.82, 0.85)


@dataclass
class ArmCfg:
    """Trossen WidowX AI arm and its stock parallel-jaw gripper drive (A2, A5)."""

    mjcf: Path = PKG_DIR / "assets" / "trossen_wxai" / "wxai" / "wxai_base.xml"
    base_inset_from_long_edge: float = 0.15
    """Distance of the base axis from the long table edge [m] (A5)."""
    base_yaw: float = 0.0
    """Yaw of the base about world z [rad]; 0 faces +x, across the table."""

    arm_joint_names: tuple[str, ...] = ("joint_0", "joint_1", "joint_2", "joint_3", "joint_4", "joint_5")
    left_carriage_joint: str = "left_carriage_joint"
    right_carriage_joint: str = "right_carriage_joint"
    ee_body: str = "link_6"
    left_carriage_body: str = "carriage_left"
    right_carriage_body: str = "carriage_right"

    # Joint position-target gains [N*m/rad, N*m*s/rad]. ``None`` keeps the values of the
    # MJCF position actuators (kp 200/200/200/100/50/50, kv 10/10/10/5/5/5).
    arm_kp: tuple[float, ...] | None = None
    arm_kd: tuple[float, ...] | None = None
    integral_gain: float = 4.0
    """Outer-loop integral gain on the joint tracking error [1/s]; removes the static
    sag that the 300 g peg causes with the stock PD gains. 0 disables it."""
    velocity_feedforward: bool = True
    """Shift each position target by ``(kd / kp + feedforward_lead) * desired velocity``. The
    MJCF position actuators damp the absolute joint velocity, which alone makes the arm lag
    a moving target by ``kd / kp`` seconds (50-100 ms); the shift turns that into damping of
    the velocity error."""
    feedforward_lead: float = 0.01
    """Extra lead [s] that compensates the one-control-period delay of the target interpolation."""
    integral_limit: float = 0.05
    """Clamp on the integral correction per joint [rad]."""
    integral_max_speed: float = 0.02
    """The integrator runs only while the commanded joint speed is below this [rad/s], or while
    the arm carries the part through free space. Integrating the tracking lag of an unloaded
    move leaves a bias that would drag the gripper after it has closed on the part."""

    # Gripper drive. The MJCF has one position actuator on the left carriage and a joint
    # equality that makes the right carriage follow. The stock kp (1000 N/m) cannot reach
    # a 10 N pad force on a 20 mm part inside the 0..44 mm control range, so it is raised.
    gripper_kp: float = 4000.0
    gripper_kd: float = 120.0
    carriage_coupling_solref: tuple[float, float] = (0.004, 1.0)
    """solref of the carriage equality (stiffer than MuJoCo's default 0.02 s so that the
    driven and the following finger stay within ~0.1 mm under grip load)."""

    seed_q: tuple[float, ...] = (0.0, 1.55, 1.3, -1.3, 0.0, 0.0)
    """IK seed for a gripper-down pose above the table [rad]."""
    color: tuple[float, float, float] | None = (0.80, 0.81, 0.83)
    """Display colour of the arm's visual meshes: light grey, so the links show their form against
    the light scene (``None`` keeps the MJCF's near-black, the real arm's colour, which renders as
    a silhouette in the ray-traced camera route)."""
    smooth_shading_angle_deg: float | None = 35.0
    """Give the arm's visual meshes per-vertex normals so curved surfaces shade smoothly; edges
    sharper than this angle stay crisp. The STL files carry no normals, so without this every
    triangle is shaded flat. ``None`` leaves the meshes as loaded. Display only."""


@dataclass
class FingerCfg:
    """Procedural UMI-style fin-ray finger, rigid in v1 (A2, Q3). Placeholder outline."""

    length: float = 0.075
    width: float = 0.024
    root_x: float = 0.005
    """Start of the finger along the carriage +x axis [m]."""
    base_depth: float = 0.030
    """Depth (thickness toward the outside) of the finger at its root [m]."""
    tip_depth: float = 0.006
    """Depth of the finger at its tip [m]."""
    beam_thickness: float = 0.003
    rib_thickness: float = 0.002
    rib_fractions: tuple[float, ...] = (0.30, 0.52, 0.74)
    """Positions of the cross ribs along the finger, as fractions of its length."""
    base_block_length: float = 0.008
    density: float = 1200.0
    """Printed-polymer density [kg/m^3]; gives each finger about 25 g."""
    mu: float = 0.6
    min_opening: float = 0.0005
    """Distance between the two skin surfaces when the carriages are at 0 [m]; keeps the
    pads from touching each other when the gripper closes on nothing."""
    color: tuple[float, float, float] = (0.92, 0.55, 0.12)
    remove_stock_fingers: bool = True


@dataclass
class PadCfg:
    """XELA uSPa44 pad geometry (Tactile pad modeling section)."""

    plate_size_x: float = 0.0226
    """Plate size along sensor x (across the finger) [m]."""
    plate_size_y: float = 0.0246
    """Plate size along sensor y (along the finger, toward the cable) [m]."""
    plate_thickness: float = 0.003
    taxel_face: float = 0.0045
    taxel_thickness: float = 0.001
    taxel_pitch: float = 0.0047
    """Centre-to-centre taxel spacing [m] (uSkin flat; confirm for the uSPa44)."""
    centre_from_tip: float = 0.012
    """Distance of the pad centre from the fingertip [m] (Q3)."""
    density: float = 1100.0
    plate_color: tuple[float, float, float] = (0.12, 0.12, 0.14)
    taxel_color: tuple[float, float, float] = (0.80, 0.82, 0.86)
    passive_taxel_color: tuple[float, float, float] = (0.45, 0.46, 0.50)

    @property
    def taxel_centres(self) -> tuple[float, ...]:
        """Taxel centre coordinates along one pad axis [m]: -7.05, -2.35, +2.35, +7.05 mm."""
        return tuple((i - 1.5) * self.taxel_pitch for i in range(4))

    @property
    def skin_height(self) -> float:
        """Height of the skin surface (taxel tops) above the finger's inner face [m]."""
        return self.plate_thickness + self.taxel_thickness


@dataclass
class SensorCfg:
    """Output contract of the simulated sensor (Sensor output contract section)."""

    n_sensors: int = 1
    """1 (matches the lab hardware, A1/Q5) or 2 (second pad mirrored on the other finger)."""
    sensing_finger: str = "left"
    """Finger that carries sensor 0. With ``n_sensors == 2`` the other finger carries sensor 1."""
    tactile_hz: float = 100.0
    max_tactile_hz: float = 500.0
    sign_x: float = 1.0
    """+1 or -1; flips reported x shear (Q2, confirm with the poke test)."""
    sign_y: float = 1.0
    """+1 or -1; flips reported y shear (Q2, confirm with the poke test)."""
    fz_max: float = 1500.0 * GF_TO_N
    """Per-taxel normal saturation [N] (1,500 gf, about 14.7 N)."""
    negative_z_tolerance: float = 1.0e-3
    """A normal reading below ``-tolerance`` [N] is logged as a bug."""
    quantise: bool = False
    """Round the forces to the sensor resolution (off by default)."""
    resolution: float = 0.1 * GF_TO_N
    """Force resolution [N] (0.1 gf)."""
    emit_raw: bool = False
    """Also produce ``tactile_raw`` integer counts = baseline + gain * force (off by default, Q1)."""
    raw_calib: Path = PKG_DIR / "calib" / "xela_raw_calib.json"
    realism: bool = False
    """Apply the optional realism layer of ``sensor_model.py`` (off by default)."""
    crosstalk: float = 0.08
    """Fraction of a taxel's reading that leaks into each 4-neighbour (realism layer)."""
    noise_std: float = 0.004
    """Gaussian noise per reading [N] (realism layer)."""
    gain_std: float = 0.03
    """Standard deviation of the per-taxel gain error (realism layer)."""
    offset_std: float = 0.003
    """Standard deviation of the per-taxel offset [N] (realism layer)."""


@dataclass
class ContactCfg:
    """MuJoCo-path contact and solver parameters (A7)."""

    dt: float = 1.0e-3
    """Physics timestep [s]."""
    solver: str = "newton"
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 10.0
    iterations: int = 100
    ls_iterations: int = 50
    nconmax: int = 600
    njmax: int = 2400
    contact_gap: float = 1.0e-3
    """Extra contact detection distance per shape [m]. Newton's default (0.1 m) would make
    every nearby pair a contact candidate; contacts only carry force once they touch."""

    # Raw MuJoCo solref (timeconst [s], dampratio) and solimp per material.
    # MuJoCo mixes the two geoms of a pair with equal weight, so a skin-on-part contact
    # uses the mean of the skin and part values below.
    skin_solref: tuple[float, float] = (0.01, 2.6)
    skin_solimp: tuple[float, float, float, float, float] = (0.5, 0.95, 0.001, 0.5, 2.0)
    part_solref: tuple[float, float] = (0.01, 1.0)
    part_solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)
    rigid_solref: tuple[float, float] = (0.01, 1.0)
    rigid_solimp: tuple[float, float, float, float, float] = (0.9, 0.95, 0.001, 0.5, 2.0)

    mu_skin: float = 1.0
    """Friction of the taxels and of the passive pad."""
    mu_part: float = 0.8
    """Friction of the peg, hex prism and fixture."""
    mu_torsional: float = 0.005
    mu_rolling: float = 0.0001
    condim: int = 3

    model: str = "mujoco"
    """Contact model.

    * ``"mujoco"`` (default, the validated one): MuJoCo detects the contacts and every material pins
      the raw ``solref``/``solimp`` values above.
    * ``"newton"``: Newton's collision pipeline. Stiffness is given in N/m per contact point and the
      solver compensates for the masses behind the contact; friction has its own gain.
    * ``"hydroelastic"``: as ``"newton"``, plus pressure-field contact between the skin and the parts.
      Needs CUDA. Experimental.

    The two Newton modes are a contact study (``contact_study.py``); the demo and the tests were
    tuned and validated with ``"mujoco"`` only.
    """

    # --- Newton contact modes: gains per contact point, in force units.
    skin_ke: float = 160.0
    """Skin stiffness per contact point [N/m]. A flat part makes about four contact points per taxel."""
    skin_kd: float = 2.5
    """Skin damping per contact point [N*s/m]."""
    skin_kf: float = 1.0e4
    """Skin friction gain per contact point [N*s/m]: below the friction limit the contact creeps at force / kf."""
    stiff_ke: float = 2.0e4
    """Stiffness per contact point of everything that is not skin [N/m]."""
    stiff_kd: float = 80.0
    stiff_kf: float = 1.0e4
    force_impedance: float = 0.95
    """Constant MuJoCo impedance of the Newton modes; a constant keeps force against depth linear."""

    # --- hydroelastic mode
    skin_kh: float = 3.0e7
    """Skin pressure per metre of depth [N/m^3]."""
    part_kh: float = 1.0e10
    """Pressure per metre of depth of the parts [N/m^3]; far stiffer than the skin, so the skin does the yielding."""
    sdf_max_resolution: int = 64
    """Cells along the longest edge of each shape's distance field."""
    sdf_band: float = 0.004
    """Half-width of the band around each surface in which the distance field is stored [m]."""
    hydro_anchor_contact: bool = True
    """Add a contact at the centre of pressure of each patch, which keeps the patch's moment."""
    hydro_normal_matching: bool = True
    """Rotate the reduced contacts' normals so that their sum points along the patch's total force."""
    hydro_reduce_contacts: bool = True
    """Reduce each patch to a representative set of contacts (False passes every surface triangle on)."""

    @property
    def use_mujoco_contacts(self) -> bool:
        """Whether MuJoCo (True) or Newton's pipeline (False) detects the contacts."""
        return self.model == "mujoco"


@dataclass
class PartsCfg:
    """Assembly parts built from primitives (A6)."""

    peg_size: tuple[float, float, float] = (0.020, 0.020, 0.060)
    peg_mass: float = 0.300
    peg_xy: tuple[float, float] = (0.26, -0.07)
    """Peg position relative to the arm base axis [m]."""
    peg_color: tuple[float, float, float] = (0.85, 0.25, 0.20)

    hole_size: float = 0.021
    fixture_outer: float = 0.060
    fixture_height: float = 0.031
    fixture_xy: tuple[float, float] = (0.26, 0.07)
    """Fixture (hole centre) position relative to the arm base axis [m]."""
    fixture_color: tuple[float, float, float] = (0.25, 0.45, 0.75)

    hex_across_flats: float = 0.024
    hex_height: float = 0.040
    hex_mass: float = 0.120
    hex_color: tuple[float, float, float] = (0.30, 0.70, 0.35)


@dataclass
class GripperCfg:
    """Gripper command and grip-force regulation (Q4)."""

    opening_min: float = 0.0
    opening_max: float = 0.080
    """Commanded opening range between the two skin surfaces [m]."""
    open_width: float = 0.050
    """Opening used for approach and release [m]."""
    grip_force: float = 10.0
    """Target normal force on the sensing pad [N]."""
    close_ramp_time: float = 0.5
    """Time for the close command to ramp from ``open_width`` to ``close_command`` [s]."""
    close_command: float = 0.0
    """Opening the close ramp would reach if nothing stopped it [m]."""
    force_servo_gain: float = 0.005
    """Integral gain of the grip-force trim while closing/settling [m/(N*s)]."""
    force_tolerance: float = 0.5
    """Grip counts as established when the pad force is within this of the target [N]."""


@dataclass
class DemoCfg:
    """Scripted peg pick-and-insert (Demo task and video spec). Phase order is fixed."""

    phase_names: tuple[str, ...] = (
        "home",
        "pre-grasp",
        "descend",
        "close",
        "settle",
        "lift",
        "static hold",
        "transport",
        "edge contact",
        "insert",
        "release",
        "retreat",
    )
    phase_durations: tuple[float, ...] = (1.0, 1.5, 1.0, 0.5, 0.5, 1.0, 1.5, 2.0, 1.0, 2.5, 0.5, 1.0)
    """Nominal duration of each phase [s]. The insert entry is a search limit: that phase ends as
    soon as the tactile stop has fired and ``bottom_settle_time`` has passed."""
    phase_timeout_extra: float = 1.0
    """A phase may overrun its nominal duration by this long while waiting for its success check [s]."""

    home_tcp_offset: tuple[float, float, float] = (0.26, 0.0, 0.14)
    """Home position of the tool centre point relative to the arm base [m]. With the gripper
    pointing straight down the WXAI reaches at most about 0.17 m above its base plane (the
    wrist pitch joint sits at its -90 deg limit there), so every waypoint stays below that."""
    pregrasp_height: float = 0.080
    """Height of the pre-grasp pose above the grasp pose [m]."""
    grasp_top_overlap: float = 0.003
    """Height of the peg's top edge above the pad centre at the grasp [m]. With 3 mm the
    edge lies inside the third taxel row, so three rows touch the peg and the cable-side row stays clear."""
    lift_height: float = 0.100
    hover_above_rim: float = 0.020
    """Clearance between the peg's bottom and the fixture top at the end of the transport [m]."""
    edge_offset: float = 0.0015
    """Side offset during the edge-contact phase [m], along the gripper closing axis."""
    edge_press: float = 0.0015
    """How far below the rim the edge-contact descent is commanded [m]."""
    edge_clear: float = 0.001
    """Height the peg is raised above the rim while the offset is removed [m]."""
    insert_depth: float = 0.030
    """Minimum depth of the part's bottom below the rim for it to count as inserted [m]. The
    descent itself has no target depth; it ends on the tactile stop below."""
    insert_clear_time: float = 0.5
    """Time to lift the part off the rim and remove the side offset before the descent [s]."""
    insert_speed: float = 0.025
    """Speed of the guarded descent into the hole [m/s]."""
    insert_max_depth: float = 0.040
    """Commanded depth below the rim at which the guarded descent gives up [m]. The fingertips
    are still 5 mm above the fixture there."""
    bottom_shear_rise: float = 1.0
    """Tactile stop: the descent ends when the sensing pad's shear has swung upward by this much
    [N] from its value while the part hung free at the start of the descent. A part that lands on
    the bottom of the hole stops loading the fingers with its weight (1.47 N per pad for the peg)
    and then pushes them up; friction against the hole's walls alone stays well below this."""
    bottom_debounce_samples: int = 2
    """Consecutive tactile samples that must exceed the threshold before the stop fires."""
    bottom_baseline_samples: int = 5
    """Tactile samples averaged for the free-hanging shear baseline."""
    bottom_settle_time: float = 0.3
    """Dwell after the tactile stop before the gripper opens [s]."""
    retreat_height: float = 0.080
    retreat_back: float = 0.030
    """Distance the gripper moves back toward the arm during the retreat [m]."""

    part_pose_feedback: bool = True
    """Before the insertion, shift the tool targets by the measured offset between the tool
    centre point and the part centre. The simulation's ground-truth part pose stands in for
    perception here; joint friction leaves the stock-gain arm a few tenths of a millimetre off
    target, which matters against a 0.5 mm clearance."""
    alignment_blend_fraction: float = 0.5
    """Fraction of the edge-contact descent over which that shift is blended in (the part reaches
    the rim at about 0.8 of the descent)."""
    control_hz: float = 100.0
    ik_iterations: int = 12
    position_tolerance: float = 0.0015
    """Tool position error accepted by the phase success checks [m]."""
    lift_success_height: float = 0.050
    """The peg must be at least this far above its start height after the lift [m]."""
    inserted_tolerance: float = 0.004
    """Accepted error of the peg's final height / lateral position in the hole [m]."""
    seed: int = 0


@dataclass
class NutCfg:
    """Nut-threading task: pick an M16 nut, set it on a fixed bolt, turn it down with regrasps and stop
    when the pad feels it go tight. Scripted and tactile-triggered. Uses ``contact.model = "newton"``."""

    thread: str = "mesh"
    """``"mesh"``: real thread geometry from mesh distance fields (CUDA only). ``"none"``: a solid nut on a
    plain post with a spring standing in for the seat, for developing the motion on the CPU."""
    size: str = "m16_loose"
    """Factory nut/bolt pair (NVIDIA IsaacGymEnvs ``factory_nut_bolt`` meshes)."""
    asset_dir: str | None = None
    """Folder with the Factory OBJ files; ``None`` downloads them into Newton's cache."""
    pitch: float = 0.002
    """Thread pitch [m] (M16)."""
    nut_mass: float = 0.033
    nut_across_flats: float = 0.024
    nut_height: float = 0.013
    nut_color: tuple[float, float, float] = (0.55, 0.57, 0.62)
    bolt_color: tuple[float, float, float] = (0.42, 0.44, 0.50)
    collar_color: tuple[float, float, float] = (0.25, 0.45, 0.75)
    thread_mu: float = 0.15
    """Friction in the thread. Below about pitch / (pi * diameter) = 0.04 a nut runs down on its own."""
    thread_ke: float = 1.0e7
    thread_kd: float = 1.0e4
    thread_gap: float = 0.005
    sdf_resolution: int = 512
    sdf_band: float = 0.005
    sdf_cache_dir: str | None = None

    stand_xy: tuple[float, float] = (0.26, -0.07)
    """Pick stand position relative to the arm base axis [m]."""
    stand_size: tuple[float, float, float] = (0.030, 0.030, 0.015)
    bolt_xy: tuple[float, float] = (0.27, 0.04)
    """Bolt axis relative to the arm base axis [m]."""
    bolt_top: float = 0.041
    """Height of the bolt's upper end above its base [m]."""
    bolt_head: float = 0.016
    """Height of the bolt's unthreaded base [m]."""
    bolt_radius: float = 0.008
    seat_height: float = 0.035
    """Top of the collar above the bolt's base [m]: where the nut lands and goes tight."""
    collar_radius: float = 0.0115
    """Radius of the round washer the nut seats on [m]: inside the 12 mm at which the pads grip the flats, so the
    fingertips, which reach about 0.4 mm below the nut, pass beside it. A square ring reaching 13.5 mm put the
    fingertips on it, the tool could not follow the nut down, and the tight signal fired 0.4 mm early."""

    grasp_above_bottom: float = 0.0123
    """Pad centre above the nut's lower face in the grasp [m]: keeps the fingertips above that face."""
    approach_height: float = 0.050
    lift_height: float = 0.050
    place_clearance: float = 0.004
    """Gap between the nut and the bolt's upper end before the guarded lowering [m]."""
    lower_speed: float = 0.004
    lower_max: float = 0.012
    land_push: float = 0.4
    """Axial force on the sensing pad that counts as landed on the bolt [N]."""
    push_target: float = 0.5
    """Axial force on the sensing pad kept while turning [N]: the tool follows the nut down the thread."""
    feed_gain: float = 0.004
    """Tool speed along the bolt per newton of axial force error [m/(s*N)]."""
    feed_max: float = 0.004
    stroke_deg: float = 300.0
    """Turn per grasp [deg]. A multiple of 60 deg, so the flats line up again for the regrasp."""
    stroke_time: float = 3.0
    return_time: float = 1.5
    release_opening: float = 0.034
    """Opening for the return stroke [m]: clears the nut's corners (27.7 mm across)."""
    tight_shear: float = 4.0
    """Shear across the finger on the sensing pad that counts as tight [N] (about 0.1 N m on an M16 nut)."""
    tight_samples: int = 2
    tactile_stop: bool = True
    """False: ignore the tight signal and stop after ``blind_turn_deg`` instead (the comparison case)."""
    torque_up: bool = True
    """After the tight signal, squeeze harder and turn on until the shear reaches ``torque_target_shear``,
    hold it for ``torque_hold``, then ease off. Off: let go as soon as the nut is felt tight."""
    torque_grip_force: float = 35.0
    """Grip force while torquing [N]. Measured on the stand-in: the pads start to creep on the flats once the
    shear passes about 0.5 of the grip force, and slip outright near 0.7."""
    torque_target_shear: float = 15.0
    """Shear across the finger to reach and hold [N] (about 0.4 N m on the nut)."""
    torque_hold: float = 1.0
    """How long the target shear is held [s]."""
    torque_gain: float = 0.03
    """Tool turning speed per newton of shear error while torquing [rad/(s*N)]."""
    torque_max_rate: float = 0.3
    torque_ki: float = 0.05
    """Integral gain of the shear servo [rad/(s*N*s)]: the seated nut still settles about 10 deg/s under load,
    which a proportional servo alone follows only with a lasting shortfall. At 0.15 the wind-up drove the nut
    54 deg further into its seat before the shear built (one GPU run); at 0.05, 9 to 14 deg."""
    torque_integral_max: float = 4.0
    """Limit of the servo's integral term [N*s]."""
    """Fastest tool turning while torquing [rad/s]."""
    torque_squeeze_time: float = 0.4
    """Time to raise the grip force to ``torque_grip_force`` before turning on [s]."""
    torque_wind_timeout: float = 6.0
    torque_max_wind_deg: float = 150.0
    """Furthest the tool may turn while winding up and holding [deg]. After the tight signal the nut still
    turns 10 to 60 deg before the shear reaches the target (the thread contacts are soft); far beyond that the
    pads would be slipping, so the tool holds its angle instead of turning on."""
    torque_impratio: float = 100.0
    """MuJoCo ``impratio`` while torquing. At the task's 10 the soft friction model lets the pads creep about
    2 deg/s on the flats under a 0.3 N m twist, so a large shear cannot be held; at 100, about 0.3 deg/s.
    Using 100 for the whole task instead made the arm-held nut jam near the seat."""
    torque_feedforward_tau: float = 0.15
    """Time constant with which the arm's velocity feedforward follows its new value during the torque phase [s]."""
    torque_relax_time: float = 0.6
    """Time to bring the shear back to zero at full grip before letting go [s]."""
    torque_ungrip_time: float = 0.3
    """Time to bring the grip back to ``gripper.grip_force`` after the shear is off [s]."""
    """Time to bring the shear and the grip force back down before letting go [s]."""
    blind_turn_deg: float = 800.0
    """Tool rotation of the comparison case [deg]."""
    max_strokes: int = 8
    retreat_height: float = 0.060
    virtual_seat_turns: float = 2.4
    """``thread = "none"`` only: turns after which the stand-in spring starts to resist."""
    virtual_seat_stiffness: float = 10.0
    """``thread = "none"`` only: torque per radian past that point [N m/rad]."""
    virtual_seat_damping: float = 0.01
    """``thread = "none"`` only: torque per radian per second of tightening spin past that point [N m s/rad]."""
    phase_names: tuple[str, ...] = (
        "home", "pre-grasp", "descend", "close", "lift", "transport", "lower",
        "turn", "release", "return", "regrasp", "torque", "tight", "retreat",
    )  # fmt: skip


@dataclass
class CapCfg:
    """Cap task: close a cap whose fastening is hidden. It may screw on (right- or left-hand thread), lock with a
    twist (clockwise or counter-clockwise) or snap on. Every cap has the same grip, skirt, mass and landing height,
    and every base the same visible neck, so nothing tells the types apart until the cap is pushed or turned.

    The twist-lock is contact geometry (lugs in L-shaped slots). The thread and the snap are force laws applied to
    the cap every step (``cap_mechanism.py``), like the nut task's CPU stand-in; the pad still reads the solver's
    contact forces between the fingers and the cap. Runs on the CPU with ``contact.model = "newton"``.
    """

    # --- the cap (the same for every type)
    grip_across_flats: float = 0.024
    grip_height: float = 0.013
    mass: float = 0.040
    skirt_radius: float = 0.011
    """Outer radius of the skirt below the grip [m]: inside the 12 mm at which the pads grip the flats."""
    skirt_depth: float = 0.003
    """How far the skirt reaches below the grip [m]. Drawn only; a twist-lock cap's lugs sit inside it."""
    color: tuple[float, float, float] = (0.85, 0.47, 0.20)
    grip_mu: float = 0.8

    # --- pick stand
    stand_xy: tuple[float, float] = (0.26, -0.07)
    """Pick stand position relative to the arm base axis [m]."""
    stand_size: tuple[float, float, float] = (0.030, 0.030, 0.015)
    stand_post_radius: float = 0.006
    """Post the cap rests on: narrower than the lugs, so a twist-lock cap stands on its grip like the others."""
    stand_post_height: float = 0.005

    # --- base
    base_xy: tuple[float, float] = (0.27, 0.04)
    """Base axis relative to the arm base axis [m]."""
    seat_height: float = 0.035
    """Top of the neck above the table [m]: where a closed cap's grip face rests."""
    neck_radius: float = 0.0085
    block_radius: float = 0.016
    block_below_seat: float = 0.008
    """Depth of the base block's top below the seat [m]: clear of the fingertips when the cap is closed."""
    land_height: float = 0.003
    """Height above the seat at which every cap first rests on its base [m]: the thread's start, the rim of
    a twist-lock, the lip of a snap. Closing the cap takes it down by this much."""
    base_color: tuple[float, float, float] = (0.25, 0.45, 0.75)
    stand_color: tuple[float, float, float] = (0.35, 0.35, 0.38)

    # --- coded mechanisms (thread and snap)
    engage_radius: float = 0.002
    """Off-axis distance within which the coded mechanisms and the centring act on the cap [m]."""
    radial_ke: float = 2.0e4
    """Centring stiffness of a seated or engaged coded mechanism [N/m]."""
    radial_kd: float = 20.0
    tilt_ke: float = 1.0
    """Stiffness keeping a cap upright while its skirt is over the neck [N m/rad]: a 1 N knock on the grip's edge
    tilts it about 0.7 deg."""
    tilt_kd: float = 1.4e-3
    axial_ke: float = 2.0e4
    """Stiffness of the coded supports along the axis [N/m] (thread flank, snap ramp floor)."""
    axial_kd: float = 20.0
    pitch: float = 0.002
    """Thread pitch [m]: 1.5 turns from landing to seat."""
    thread_engage_deg: float = 20.0
    """Turn in the closing direction after which the thread holds the cap both ways [deg]."""
    thread_drag: float = 0.006
    """Running torque of the thread [N m]."""
    thread_drag_speed: float = 0.3
    """Spin at which the running torque is reached [rad/s] (it fades to zero at rest)."""
    seat_stiffness: float = 10.0
    """Torque per radian of closing turn past the seat [N m/rad] (as the nut's stand-in)."""
    seat_damping: float = 0.01
    seat_max_torque: float = 1.0
    click_depth: float = 0.0022
    """Snap: depth below the landing height at which the latch passes the lip [m]."""
    snap_preload: float = 1.0
    """Snap: resisting force as the latch starts up the ramp [N]."""
    snap_peak_range: tuple[float, float] = (5.0, 8.0)
    """Snap: range of the force needed to snap it on [N] (drawn per episode)."""
    snap_pull_in: float = 0.5
    """Snap: force with which the latch pulls the cap onto the seat after the click [N]."""
    snap_release_force: float = 30.0
    """Snap: pull that tears a snapped cap off [N]."""

    # --- twist-lock (contact geometry)
    lugs: int = 3
    lug_inner_radius: float = 0.0075
    lug_outer_radius: float = 0.0100
    lug_width: float = 0.0025
    lug_height: float = 0.0015
    core_radius: float = 0.0068
    teeth_outer_radius: float = 0.0085
    slot_width: float = 0.004
    lock_deg: float = 30.0
    """Turn from the slot to the end stop [deg]."""
    rim_thickness: float = 0.001
    """Thickness of the rim over the groove [m]; a locked lug sits 0.5 mm under it."""
    teeth_depth: float = 0.004
    """How far the teeth reach below the seat [m]."""
    tooth_segment_deg: float = 6.0
    seam_overlap: float = 0.0003
    """Overlap of neighbouring slot-ring boxes [m]; without it a sliding lug catches on the seams."""
    lock_mu: float = 0.3
    lock_ke: float = 1.0e6
    """Stiffness of the lug and slot contacts [N/m per contact point]. On the bench, 2e4 to 1e7 all hold the cap
    within 0.1 mm of the rim under a 7 N push."""
    lock_kd: float = 1.0e3

    # robot skills (the grip is the nut's hexagon, so the grasp and follow settings are the nut task's)
    grasp_above_bottom: float = 0.0123
    """Height of the tool centre point above the cap's grip face when grasping [m]."""
    approach_height: float = 0.050
    lift_height: float = 0.050
    place_clearance: float = 0.005
    """Height of the cap's lugs or grip face above the landing height after the carry [m]."""
    lower_speed: float = 0.004
    lower_max: float = 0.015
    land_push: float = 0.4
    """Axial force on the pad that counts as landed [N]."""
    follow_push: float = 1.0
    """Axial force the tool keeps on the cap while turning it [N]."""
    feed_gain: float = 0.004
    """Tool feed per unit axial-force error [m/s per N]."""
    feed_max: float = 0.004
    follow_slack: float = 0.001
    """Largest lead of the commanded tool height over the measured one while following [m]."""
    force_slack: float = 0.010
    """The same for the push and the pull tests: the arm yields about 1.5 N per mm of lead."""
    force_grip: float = 20.0
    """Grip force during the push and the pull tests [N]; at 10 N the cap slips through the fingers."""
    release_opening: float = 0.034
    turn_rate_deg: float = 60.0
    """Tool turning speed [deg/s]."""
    wrist_limit_deg: float = 170.0
    """Largest tool yaw either way [deg]."""
    hard_stop_shear: float = 4.0
    """Shear across the finger, in the turning direction, that counts as a hard stop or as tight [N]."""
    stop_samples: int = 2
    lost_support: float = 0.3
    """While turning, the support counts as lost when the axial reading falls below its recent level by
    (1 - lost_support) times the follow force."""
    push_max: float = 10.0
    """Largest axial force of the push test [N]."""
    push_ramp_time: float = 1.5
    pull_force: float = 3.0
    pull_max_lift: float = 0.002
    """The pull test stops raising the tool after this lift [m]; a fastened cap lets it rise about 0.4 mm."""
    retreat_height: float = 0.060

    phase_names: tuple[str, ...] = (
        "home", "move", "grasp", "release", "lower", "push", "twist", "pull", "torque", "retreat", "done",
    )  # fmt: skip


@dataclass
class VideoCfg:
    """Video layout (Demo task and video spec)."""

    fps: int = 30
    sim_width: int = 960
    sim_height: int = 720
    panel_width: int = 640
    map_height: int = 400
    plot_height: int = 320
    camera_pos_offset: tuple[float, float, float] = (0.90, -0.60, 0.50)
    """Camera position relative to the arm base [m]: front quarter view, far enough back that the
    whole arm stays in frame in every phase (the close-up inset shows the fingertips)."""
    camera_target_offset: tuple[float, float, float] = (0.17, 0.0, 0.16)
    camera_fov_deg: float = 34.0
    inset: bool = True
    """Draw a close-up inset of the fingertips in the corner of the sim view."""
    inset_size: int = 300
    inset_fov_deg: float = 22.0
    inset_eye_offset: tuple[float, float, float] = (0.22, 0.0, 0.03)
    inset_follow_yaw: bool = False
    """Turn the close-up camera with the tool about the vertical, so that it keeps looking between the
    fingers when the tool yaws (nut task)."""
    """Position of the close-up camera relative to the tool centre point [m]; it looks at the
    tool centre point from the far side of the gripper, so both fingertips and the part are visible."""
    normal_scale: float = 3.0
    """Colour scale of the taxel map [N per taxel] (fixed, never auto-scaled)."""
    shear_scale: float = 0.2
    """Shear [N] that makes an arrow one cell long (fixed)."""
    plot_normal_max: float = 16.0
    """Top of the total-normal axis of the time series [N]."""
    plot_shear_max: float = 4.0
    """Top of the total-shear axis of the time series [N]."""
    crf: int = 20
    renderer: str = "auto"
    """"auto" tries ViewerGL(headless=True) and falls back to the ray-traced SensorCamera;
    "gl" or "camera" force one route. "rtx" selects the path-traced ViewerRTX (needs an RTX-capable
    GPU and Newton's ``rtx`` extra); "auto" never picks it."""
    background: tuple[int, int, int] = (236, 239, 243)

    # Settings of the ray-traced SensorCamera route (the GL viewer has its own lighting and MSAA).
    anti_aliasing: str = "msaa"
    """"msaa" (silhouettes anti-aliased, shading once per surface), "ssaa" (every ray shaded, best
    and slowest) or "none" (one ray per pixel, jagged edges)."""
    samples: int = 4
    """Rays per pixel when anti-aliasing is on."""
    light_direction: tuple[float, float, float] = (-0.6, 0.0, -1.0)
    """Direction the single directional light travels in (world frame). It comes from in front of
    the arm, so the arm's shadow falls back toward the base and not on the peg and fixture."""
    light_color: tuple[float, float, float] = (0.95, 0.93, 0.88)
    ambient_sky: tuple[float, float, float] = (0.50, 0.52, 0.56)
    """Ambient light on upward-facing surfaces (the renderer's default 0.2 leaves shadowed sides nearly black)."""
    ambient_ground: tuple[float, float, float] = (0.22, 0.21, 0.20)
    """Ambient light on downward-facing surfaces."""
    checker_floor: bool = False
    """Checkerboard texture on the floor (camera route only). Off: a plain light floor reads cleaner."""

    # Settings of the path-traced ViewerRTX route.
    rtx_environment: str = "default"
    """Lighting preset of ``newton.viewer.ViewerRTX``: "default", "studio" or "none"."""
    rtx_linear_colors: bool = True
    """Convert the configured display (sRGB) colours to linear albedo for the path tracer. Without it
    every colour renders washed out."""
    rtx_subframes: int = 4
    """Renders per captured image. The renderer accumulates over time, so more renders give a cleaner image."""
    rtx_warmup_frames: int = 48
    """Renders before the first image and after every camera cut, to flush the accumulated history."""
    rtx_cut_distance: float = 0.05
    """Camera jump that counts as a cut [m]."""
    rtx_render_settings: dict = field(default_factory=dict)
    """Extra ``omni:rtx:*`` render settings, ``{name: (usd_type, value)}``, passed to the viewer unchanged."""


@dataclass
class Config:
    """Top-level configuration; every sub-config has working defaults."""

    table: TableCfg = field(default_factory=TableCfg)
    arm: ArmCfg = field(default_factory=ArmCfg)
    finger: FingerCfg = field(default_factory=FingerCfg)
    pad: PadCfg = field(default_factory=PadCfg)
    sensor: SensorCfg = field(default_factory=SensorCfg)
    contact: ContactCfg = field(default_factory=ContactCfg)
    parts: PartsCfg = field(default_factory=PartsCfg)
    gripper: GripperCfg = field(default_factory=GripperCfg)
    demo: DemoCfg = field(default_factory=DemoCfg)
    nut: NutCfg = field(default_factory=NutCfg)
    cap: CapCfg = field(default_factory=CapCfg)
    video: VideoCfg = field(default_factory=VideoCfg)
    taxel_order: tuple[int, ...] = TAXEL_ORDER
    device: str | None = None
    """Warp device; ``None`` uses CUDA when available and the CPU otherwise."""

    def validate(self) -> None:
        """Check the settings that the output contract depends on."""
        if self.contact.model not in ("mujoco", "newton", "hydroelastic"):
            raise ValueError(f"unknown contact model {self.contact.model!r}")
        if self.sensor.n_sensors not in (1, 2):
            raise ValueError(f"n_sensors must be 1 or 2, got {self.sensor.n_sensors}")
        if self.sensor.sensing_finger not in ("left", "right"):
            raise ValueError(f"sensing_finger must be 'left' or 'right', got {self.sensor.sensing_finger!r}")
        if sorted(self.taxel_order) != list(range(16)):
            raise ValueError("taxel_order must be a permutation of 0..15")
        if not 0.0 < self.sensor.tactile_hz <= self.sensor.max_tactile_hz:
            raise ValueError(f"tactile_hz must be in (0, {self.sensor.max_tactile_hz}] Hz")
        if abs(self.sensor.sign_x) != 1.0 or abs(self.sensor.sign_y) != 1.0:
            raise ValueError("sign_x and sign_y must be +1 or -1")
        steps = 1.0 / (self.sensor.tactile_hz * self.contact.dt)
        if abs(steps - round(steps)) > 1.0e-6:
            raise ValueError("1 / tactile_hz must be a whole number of physics steps (fixed sim-time grid)")
        steps = 1.0 / (self.demo.control_hz * self.contact.dt)
        if abs(steps - round(steps)) > 1.0e-6:
            raise ValueError("1 / control_hz must be a whole number of physics steps")
        if len(self.demo.phase_names) != len(self.demo.phase_durations):
            raise ValueError("phase_names and phase_durations must have the same length")
        dc = self.demo
        search = dc.insert_clear_time + (dc.insert_max_depth + dc.edge_clear) / dc.insert_speed + dc.bottom_settle_time
        if dc.phase_durations[dc.phase_names.index("insert")] < search:
            raise ValueError(f"the insert phase needs at least {search:.2f} s to reach insert_max_depth")

    @property
    def tactile_every(self) -> int:
        """Physics steps between two tactile samples."""
        return round(1.0 / (self.sensor.tactile_hz * self.contact.dt))

    @property
    def control_every(self) -> int:
        """Physics steps between two controller updates."""
        return round(1.0 / (self.demo.control_hz * self.contact.dt))

    @property
    def base_position(self) -> tuple[float, float, float]:
        """World position of the arm base (on the table top)."""
        return (-0.5 * self.table.top_size_x + self.arm.base_inset_from_long_edge, 0.0, self.table.height)


def default_config() -> Config:
    """Return a fresh configuration with all defaults."""
    return Config()
