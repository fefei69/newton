# Trossen WidowX AI (WXAI) model: source and licence

| | |
|---|---|
| Source repository | https://github.com/TrossenRobotics/trossen_arm_mujoco |
| Source commit | `77aba5d32654f17945f139e63310e7a3ac2cd4ab` (2026-02-10, "update the docs (#12)") |
| Retrieved | 2026-11-25 |
| Licence | BSD 3-Clause, Copyright (c) 2025, Trossen Robotics. Full text in `LICENSE` next to this file. |

Files copied, byte-for-byte unmodified:

- `trossen_arm_mujoco/assets/wxai/wxai_base.xml` -> `wxai/wxai_base.xml` (6-DOF arm with the stock parallel-jaw gripper)
- the eleven meshes that file references, `trossen_arm_mujoco/assets/meshes/*.stl` -> `meshes/`
  (`base_link`, `link_1` .. `link_6`, `carriage_left`, `carriage_right`, `gripper_left`, `gripper_right`)

The directory layout is kept (`wxai/` next to `meshes/`) so that the MJCF's `meshdir="../meshes"` resolves without
editing the file. Upstream derived the MJCF from the URDFs in `TrossenRobotics/trossen_arm_description`.

Everything the simulation changes about the robot is done at load time in `xela_umi_sim/scene.py`, not in these
files: the stock finger collision boxes and finger meshes are switched off, the UMI fingers and pads are added to
the carriage bodies, and the gripper gain and carriage-coupling stiffness are overridden from `config.py`.
