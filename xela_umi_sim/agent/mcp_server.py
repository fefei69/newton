# SPDX-License-Identifier: Apache-2.0
"""MCP server (stdio) for one cap episode: the tools of :mod:`xela_umi_sim.agent.cap_tools`.

    python -m xela_umi_sim.agent.mcp_server --cap twist-ccw --seed 2 --log xela_umi_sim/outputs/agent/ep.json

The cap's class and seed are set here, by the harness, and are never sent to the client. The episode log (every
call, the agent's answer and the score) is written to ``--log`` when the agent calls ``finish`` and again when
the server exits. The simulation is built on the first tool call. Nothing may print to stdout, which carries the
protocol: Warp logs warnings only, and the imports and every tool call run with stdout sent to stderr.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import json
import sys
from pathlib import Path
from typing import Literal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# stdout carries the protocol: Warp's banner and anything else printed while importing goes to stderr
with contextlib.redirect_stdout(sys.stderr):
    import warp as wp

    wp.config.quiet = True
    wp.config.log_level = wp.LOG_WARNING
    from mcp.server.mcpserver import MCPServer

    from xela_umi_sim.agent.cap_tools import SPECS_BY_NAME, TASK_PROMPT, CapToolbox
    from xela_umi_sim.cap_scene import cap_config


def build_server(cap: str, seed: int, log: Path | None, max_calls: int = 40, device: str | None = None) -> MCPServer:
    """MCP server whose tools drive one episode with the hidden cap ``cap``."""
    state: dict = {"box": None}

    def box() -> CapToolbox:
        if state["box"] is None:
            cfg = cap_config()
            cfg.device = device
            state["box"] = CapToolbox(cap, seed, cfg, max_calls=max_calls)
        return state["box"]

    def save() -> None:
        if log is not None and state["box"] is not None:
            state["box"].save(log, {"route": "mcp"})

    atexit.register(save)

    def call(name: str, **args) -> str:
        with contextlib.redirect_stdout(sys.stderr):
            result = box().call(name, {k: v for k, v in args.items() if v is not None})
        if name == "finish":
            save()
        return json.dumps(result)

    server = MCPServer(name="cap", instructions=TASK_PROMPT)

    def doc(name: str) -> str:
        return SPECS_BY_NAME[name]["description"]

    @server.tool(description=doc("pick_up_cap"))
    def pick_up_cap() -> str:
        return call("pick_up_cap")

    @server.tool(description=doc("move_over_base"))
    def move_over_base() -> str:
        return call("move_over_base")

    @server.tool(description=doc("lower_until_contact"))
    def lower_until_contact() -> str:
        return call("lower_until_contact")

    @server.tool(description=doc("push"))
    def push(max_force_n: float | None = None) -> str:
        """max_force_n: largest push [N], 2 to 10 (default 10)."""
        return call("push", max_force_n=max_force_n)

    @server.tool(description=doc("twist"))
    def twist(direction: Literal["cw", "ccw"], max_deg: float, stop_on_drop: bool | None = None) -> str:
        """direction: seen from above. max_deg: largest turn, 1 to 340. stop_on_drop: default true."""
        return call("twist", direction=direction, max_deg=max_deg, stop_on_drop=stop_on_drop)

    @server.tool(description=doc("regrasp"))
    def regrasp(direction: Literal["cw", "ccw"]) -> str:
        return call("regrasp", direction=direction)

    @server.tool(description=doc("pull_test"))
    def pull_test(force_n: float | None = None) -> str:
        """force_n: pull [N], 2 to 4 (default 3)."""
        return call("pull_test", force_n=force_n)

    @server.tool(description=doc("get_state"))
    def get_state() -> str:
        return call("get_state")

    @server.tool(description=doc("finish"))
    def finish(
        cap_kind: Literal["thread-cw", "thread-ccw", "twist-cw", "twist-ccw", "snap", "unknown"], reason: str
    ) -> str:
        return call("finish", cap_kind=cap_kind, reason=reason)

    return server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", required=True, help="Hidden class of the cap.")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--log", type=Path, default=None, help="Where to write the episode log (JSON).")
    parser.add_argument("--max-calls", type=int, default=40)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    build_server(args.cap, args.seed, args.log, args.max_calls, args.device).run("stdio")


if __name__ == "__main__":
    main()
