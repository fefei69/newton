# SPDX-License-Identifier: Apache-2.0
"""The cap task as tools for an agent: one episode, driven one skill at a time.

An agent (Claude through the API, or a Claude Code session through MCP) closes a cap of unknown type by calling
these tools. Each tool runs one robot skill (:mod:`xela_umi_sim.cap_skills`) to its own stop condition and returns
what the robot felt, as JSON. The agent never sees the cap's pose, its class or the verifier's verdict; the
harness scores the episode after :meth:`CapToolbox.finish`.

:data:`TOOL_SPECS` are the tool definitions (name, description, JSON schema), shared by the API harness and the
MCP server. :data:`TASK_PROMPT` is the task as the agent reads it.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from ..cap_hidden import CLASSES
from ..cap_skills import (
    EaseOff,
    LowerUntilContact,
    PullTest,
    Push,
    Regrasp,
    Release,
    Twist,
    carry_to_base,
    pick,
    retreat,
)
from ..cap_task import CapSession

TASK_PROMPT = """\
You control a robot arm with a two-finger gripper. One fingertip carries a tactile pad. Your job: put a plastic \
cap onto its base and close it. The cap waits on a pick stand; the base is fixed on the table.

The cap is one of five kinds, and they all look the same:
- thread-cw: a right-hand thread, closed by turning clockwise (seen from above). About 1.5 turns from where it \
first rests on the thread to the seat; it then goes tight.
- thread-ccw: a left-hand thread, closed by turning counter-clockwise.
- twist-cw: a twist-lock (bayonet). Three lugs under the cap must drop about 3 mm into slots in the base; then a \
short turn clockwise slides them under a rim to an end stop.
- twist-ccw: the same, locking counter-clockwise.
- snap: pushed straight down, it clicks over a latch at a few newtons.

You cannot see the cap or the base. You only have the tools, and each tells you what the robot felt: forces on \
the pad, how far the tool moved, how far it turned and why it stopped. Find out which kind the cap is from what \
you feel, close it, check it, and call finish. A cap counts as closed only if it ends on the seat, fully \
fastened (a thread tightened, a twist-lock turned to its stop, a snap clicked), and you have let go of it.

Things to know:
- The wrist turns at most 170 deg either way from its start. To turn further, regrasp: it lets go, turns the \
tool back by a multiple of 60 deg (the grip is a hexagon) and grasps again.
- Turning a thread the wrong way does nothing; turning it the right way draws it down 2 mm per turn.
- Every tool reports the simulated time and how many calls you have left. Be economical, but do not guess: \
a wrong move can undo a closed cap.
"""

_DIRECTION = {"type": "string", "enum": ["cw", "ccw"], "description": "Turning direction seen from above."}

TOOL_SPECS: list[dict] = [
    {
        "name": "pick_up_cap",
        "description": "Move to the pick stand, grasp the cap and lift it. Call this first.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "move_over_base",
        "description": "Carry the held cap to just above the base, tool yaw back to 0 deg.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "lower_until_contact",
        "description": (
            "Lower the held cap along the base axis until the pad feels it land. Reports the travel and the "
            "estimated height of the cap above the seat (about 3 mm when it rests on the base's top, about 0 when "
            "it is all the way down)."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "push",
        "description": (
            "Press the cap straight down with a force ramping up to max_force_n, and stop early if it clicks "
            "(the resistance suddenly gives way). Then let go and grasp again to re-zero the force reading."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "max_force_n": {"type": "number", "description": "Largest push [N], 2 to 10. Default 10."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "twist",
        "description": (
            "Turn the held cap while pressing it down gently (1 N). Stops at the first of: a hard stop (the "
            "shear on the pad reaches 4 N), a drop (the cap loses its support and sinks; only with "
            "stop_on_drop), the angle max_deg, the wrist limit, or a timeout (the turn took too long). Reports "
            "how far it turned, how far the tool went down while turning (a thread advances about 2 mm per "
            "turn), the peak shear, why it stopped, and how often it paused to check for a drop."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "direction": _DIRECTION,
                "max_deg": {"type": "number", "description": "Largest turn [deg], 1 to 340."},
                "stop_on_drop": {"type": "boolean", "description": "Stop if the cap drops. Default true."},
            },
            "required": ["direction", "max_deg"],
            "additionalProperties": False,
        },
    },
    {
        "name": "regrasp",
        "description": (
            "Let go, turn the tool back by a multiple of 60 deg so that the next turn in `direction` has the "
            "most room, and grasp the cap again. The cap stays where it is."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"direction": _DIRECTION},
            "required": ["direction"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pull_test",
        "description": (
            "Raise the tool to pull up on the cap with force_n, then lower it back to where it started and ease "
            "off. A cap that holds lets the tool rise less than about 1 mm and resists with the full pull; a "
            "loose one comes up with the tool (the test stops at 2 mm) and is set back down. A cap on its thread "
            "holds even before it is tight."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"force_n": {"type": "number", "description": "Pull [N], 2 to 4. Default 3."}},
            "additionalProperties": False,
        },
    },
    {
        "name": "get_state",
        "description": "What the robot knows right now: tool yaw, wrist room, grip and pad forces, time used.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "finish",
        "description": (
            "Let go of the cap, move the tool away and end the episode. State which kind you think the cap "
            "is. No tool works after this."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "cap_kind": {"type": "string", "enum": [*CLASSES, "unknown"]},
                "reason": {"type": "string", "description": "One or two sentences: what you felt that says so."},
            },
            "required": ["cap_kind", "reason"],
            "additionalProperties": False,
        },
    },
]
TOOL_NAMES = tuple(spec["name"] for spec in TOOL_SPECS)
SPECS_BY_NAME = {spec["name"]: spec for spec in TOOL_SPECS}


def _rounded(value):
    """Floats to 3 decimals, through lists and dicts: the agent reads every digit."""
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return value


class ToolError(ValueError):
    """A tool call that cannot run; the message is for the agent."""


class CapToolbox:
    """One cap episode behind the tools of :data:`TOOL_SPECS`.

    Args:
        cap: Class label of the hidden cap (``"thread-cw"``, ...).
        seed: Seed of its hidden slot angle and snap force.
        cfg: Configuration; defaults to the cap task's.
        max_calls: Tool calls allowed, :meth:`finish` included.
        max_sim_time: Simulated time allowed [s].
        record_frames: Keep the body poses for a video.
    """

    def __init__(self, cap: str, seed: int = 0, cfg=None, max_calls: int = 40, max_sim_time: float = 150.0,
                 record_frames: bool = False):  # fmt: skip
        from ..cap_hidden import spec_for  # noqa: PLC0415
        from ..cap_scene import cap_config  # noqa: PLC0415

        self.cfg = cfg or cap_config()
        self.spec = spec_for(cap, self.cfg, seed)
        self.seed = seed
        self.session = CapSession(self.spec, self.cfg, record_frames=record_frames, max_time=max_sim_time + 30.0)
        self.max_calls = max_calls
        self.max_sim_time = max_sim_time
        self.calls: list[dict] = []
        self.holding = False
        self.over_base = False
        self.lowered = False
        self.done = False
        self.answer: dict | None = None
        self.wall0 = time.perf_counter()

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict | None = None) -> dict:
        """Run tool ``name`` with ``args`` and return its JSON-able result (errors included, as ``{"error": ...}``)."""
        args = dict(args or {})
        record = {"tool": name, "args": args, "t": round(self.session.sim.time, 3)}
        try:
            if self.done:
                raise ToolError("the episode is over")
            if name not in TOOL_NAMES:
                raise ToolError(f"unknown tool {name!r}")
            if len(self.calls) >= self.max_calls and name != "finish":
                raise ToolError("no tool calls left: call finish")
            if self.session.sim.time >= self.max_sim_time and name != "finish":
                raise ToolError("out of time: call finish")
            schema = SPECS_BY_NAME[name]["input_schema"]
            unknown = set(args) - set(schema["properties"])
            missing = set(schema.get("required", ())) - set(args)
            if unknown or missing:
                raise ToolError(f"arguments: unknown {sorted(unknown)}, missing {sorted(missing)}")
            result = getattr(self, f"_{name}")(**args)
        except ToolError as error:
            result = {"error": str(error)}
        except Exception as error:  # a skill failed: report it, keep the episode and its log alive
            result = {"error": f"the robot failed: {type(error).__name__}: {error}"}
        self.calls.append({**record, "result": result})
        if not self.done:
            result["sim_time_s"] = round(self.session.sim.time, 2)
            result["calls_left"] = self.max_calls - len(self.calls)
        return result

    def _skill(self, skill) -> dict:
        report = self.session.run(skill)
        out = {k: _rounded(v) for k, v in report.items() if k not in ("skill", "t_start", "steps")}
        return out

    @staticmethod
    def _number(value, name: str, lo: float, hi: float) -> float:
        if not isinstance(value, int | float) or isinstance(value, bool) or not lo <= value <= hi:
            raise ToolError(f"{name} must be a number from {lo:g} to {hi:g}")
        return float(value)

    @staticmethod
    def _direction(value) -> int:
        if value not in ("cw", "ccw"):
            raise ToolError("direction must be 'cw' or 'ccw'")
        return -1 if value == "cw" else 1

    def _need_cap_on_base(self) -> None:
        if not self.holding:
            raise ToolError("the robot is not holding the cap")
        if not self.lowered:
            raise ToolError("the cap is not on the base yet: move_over_base, then lower_until_contact")

    # ------------------------------------------------------------------ tools
    def _pick_up_cap(self) -> dict:
        if self.holding or self.session.reports:
            raise ToolError("the cap has already been picked up")
        report = self.session.run(pick(self.session.robot))
        self.holding = bool(report["ok"])
        return {"ok": report["ok"], "pad_force_n": round(self.session.robot.pad_force(), 2)}

    def _move_over_base(self) -> dict:
        if not self.holding:
            raise ToolError("the robot is not holding the cap")
        if self.over_base:
            raise ToolError("already over the base")
        out = self._skill(carry_to_base(self.session.robot))
        self.over_base = True
        return out

    def _lower_until_contact(self) -> dict:
        if not self.holding or not self.over_base:
            raise ToolError("hold the cap over the base first")
        if self.lowered:
            raise ToolError("the cap has already been lowered")
        out = self._skill(LowerUntilContact())
        self.lowered = bool(out.get("landed"))
        return out

    def _push(self, max_force_n: float = 10.0) -> dict:
        self._need_cap_on_base()
        return self._skill(Push(self._number(max_force_n, "max_force_n", 2.0, 10.0)))

    def _twist(self, direction: str, max_deg: float, stop_on_drop: bool = True) -> dict:
        self._need_cap_on_base()
        d = self._direction(direction)
        out = self._skill(Twist(d, self._number(max_deg, "max_deg", 1.0, 340.0), stop_on_drop=bool(stop_on_drop)))
        out.update(self._wrist_room())
        return out

    def _regrasp(self, direction: str) -> dict:
        self._need_cap_on_base()
        out = self._skill(Regrasp(self._direction(direction)))
        self.holding = bool(self.session.robot.holding())
        out.update(self._wrist_room())
        return out

    def _pull_test(self, force_n: float = 3.0) -> dict:
        self._need_cap_on_base()
        return self._skill(PullTest(self._number(force_n, "force_n", 2.0, 4.0)))

    def _get_state(self) -> dict:
        r = self.session.robot
        return {
            "holding": r.holding(),
            "tool_yaw_deg": round(math.degrees(r.tool_yaw()), 1),
            **self._wrist_room(),
            "pad_normal_force_n": round(r.pad_force(), 2),
            "axial_force_n": round(r.axial_push(), 2),
            "shear_across_finger_n": round(r.torque_shear(), 2),
            **({"estimated_height_above_seat_mm": round(1e3 * r.height_above_seat(), 2)} if self.lowered else {}),
        }

    def _finish(self, cap_kind: str, reason: str) -> dict:
        if cap_kind not in (*CLASSES, "unknown"):
            raise ToolError(f"cap_kind must be one of {[*CLASSES, 'unknown']}")
        r = self.session.robot
        if self.holding:
            self.session.run(EaseOff())
            self.session.run(Release())
            self.session.run(retreat(r))
        self.done = True
        self.answer = {"cap_kind": cap_kind, "reason": str(reason)}
        return {"ok": True, "message": "Episode over. The harness scores it."}

    def _wrist_room(self) -> dict:
        r = self.session.robot
        limit = r.cc.wrist_limit_deg
        yaw = math.degrees(r.yaw)
        return {"wrist_room_cw_deg": round(limit + yaw, 1), "wrist_room_ccw_deg": round(limit - yaw, 1)}

    # ------------------------------------------------------------------ scoring
    def result(self) -> dict:
        """Score the episode from ground truth (for the harness, never for the agent)."""
        verdict = self.session.verdict()
        answer = self.answer or {"cap_kind": None, "reason": None}
        return {
            "class": self.spec.label,
            "seed": self.seed,
            "closed": bool(verdict["closed"]) and self.done,
            "finished": self.done,
            "answer": answer,
            "answer_correct": answer["cap_kind"] == self.spec.label,
            "verdict": verdict,
            "tool_calls": len(self.calls),
            "simulated_time": round(self.session.sim.time, 2),
            "wall_time": round(time.perf_counter() - self.wall0, 1),
        }

    def save(self, path: Path, extra: dict | None = None) -> None:
        """Write the calls and the score as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"result": self.result(), "calls": self.calls, **(extra or {})}, f, indent=2, default=str)
