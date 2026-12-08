# SPDX-License-Identifier: Apache-2.0
"""Tests of the agent layer of the cap task (``xela_umi_sim/agent``). None of them calls the Claude API.

* The tools answer only from robot-side signals, validate their input, and enforce the order of the task.
* The scripted policy, played through the tools and the harness loop, closes a cap.
* The MCP server lists the tools over stdio, and the Claude Code command is restricted to them.
"""

from __future__ import annotations

import ast
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
import warp as wp

from xela_umi_sim.agent.api_agent import run_episode, scripted_caller, validate
from xela_umi_sim.agent.cap_tools import TOOL_NAMES, TOOL_SPECS, CapToolbox
from xela_umi_sim.agent.claude_code_agent import build_command
from xela_umi_sim.cap_scene import cap_config

wp.config.quiet = True

AGENT = Path(__file__).resolve().parents[1] / "agent"
REPO = AGENT.parents[1]
HIDDEN = {"sim", "scene", "spec", "verdict", "mechanism", "cap_body", "land_z", "seat_z", "cap_q"}


def _config():
    cfg = cap_config()
    cfg.device = os.environ.get("XELA_SIM_DEVICE") or None
    return cfg


def test_tools_do_not_read_the_hidden_state():
    """The method behind each tool touches no attribute that would reveal the cap, the scene or the score."""
    tree = ast.parse((AGENT / "cap_tools.py").read_text())
    box = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CapToolbox")
    methods = {f.name: f for f in box.body if isinstance(f, ast.FunctionDef)}
    for name in [*(f"_{tool}" for tool in TOOL_NAMES), "_skill", "_wrist_room", "_need_cap_on_base"]:
        touched = {n.attr for n in ast.walk(methods[name]) if isinstance(n, ast.Attribute)}
        assert not touched & HIDDEN, f"{name} reads {sorted(touched & HIDDEN)}"


def test_tool_specs():
    assert len(set(TOOL_NAMES)) == len(TOOL_NAMES)
    for spec in TOOL_SPECS:
        schema = spec["input_schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema.get("required", ())) <= set(schema["properties"])
        assert spec["description"]


def test_validate():
    assert validate("twist", {"direction": "cw", "max_deg": 90}) is None
    assert validate("twist", {"direction": "cw", "max_deg": 90, "stop_on_drop": False}) is None
    assert "missing" in validate("twist", {"direction": "cw"})
    assert "unknown argument" in validate("twist", {"direction": "cw", "max_deg": 90, "speed": 1})
    assert "one of" in validate("twist", {"direction": "up", "max_deg": 90})
    assert "number" in validate("twist", {"direction": "cw", "max_deg": "90"})
    assert "number" in validate("push", {"max_force_n": True})
    assert "unknown tool" in validate("open_cap", {})
    assert validate("finish", {"cap_kind": "snap", "reason": "it clicked"}) is None


def test_tool_order_is_enforced():
    box = CapToolbox("snap", seed=2, cfg=_config(), max_calls=6)
    assert "error" in box.call("twist", {"direction": "cw", "max_deg": 30})  # nothing held yet
    assert "error" in box.call("push", {"max_force_n": 40})  # out of range, and nothing held
    state = box.call("get_state")
    assert state["holding"] is False and "estimated_height_above_seat_mm" not in state
    assert state["calls_left"] == 3
    for _ in range(3):
        assert "error" not in box.call("get_state")
    assert box.call("get_state")["error"].startswith("no tool calls left")
    assert box.call("finish", {"cap_kind": "unknown", "reason": "test"})["ok"]
    assert box.call("get_state")["error"] == "the episode is over"
    result = box.result()
    assert result["finished"] and not result["closed"] and result["answer"]["cap_kind"] == "unknown"


def test_scripted_policy_closes_a_snap_cap():
    """The expert's decision tree, played through the tools and the harness loop, closes and names the cap."""
    box = CapToolbox("snap", seed=2, cfg=_config())
    messages = run_episode(box, scripted_caller(), log=lambda _line: None)
    result = box.result()
    assert result["closed"], result["verdict"]
    assert result["answer_correct"], result["answer"]
    assert messages[-1]["role"] == "user"  # the result of finish
    pull = next(c for c in box.calls if c["tool"] == "pull_test")
    assert pull["result"]["held"], pull


def test_mcp_server_lists_the_tools():
    pytest.importorskip("mcp")
    from mcp import ClientSession  # noqa: PLC0415
    from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: PLC0415

    async def listing():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "xela_umi_sim.agent.mcp_server", "--cap", "snap"],
            env={**os.environ, "PYTHONPATH": str(REPO)},
        )
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            init = await session.initialize()
            tools = await session.list_tools()
            return init.instructions, {t.name: t for t in tools.tools}

    instructions, tools = asyncio.run(listing())
    assert set(tools) == set(TOOL_NAMES)
    assert "five kinds" in instructions
    text = json.dumps({name: tool.description for name, tool in tools.items()}) + instructions
    assert "snap" in text  # named as a possibility in the task ...
    assert "--cap" not in text  # ... but the server's own settings never reach the client


def test_claude_code_command_is_restricted(tmp_path):
    command, config = build_command("twist-cw", 3, tmp_path / "log.json", "claude-opus-5-5", 2.0, 40)
    flag = {command[i]: command[i + 1] for i in range(1, len(command) - 1) if command[i].startswith("--")}
    assert flag["--tools"] == ""
    assert flag["--allowedTools"] == "mcp__cap"
    assert flag["--permission-mode"] == "dontAsk"
    assert "--strict-mcp-config" in command and "--no-session-persistence" in command
    assert set(config["mcpServers"]) == {"cap"}
    assert "twist-cw" not in command[2]  # the first message does not name the cap
