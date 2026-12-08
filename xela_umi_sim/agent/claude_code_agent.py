# SPDX-License-Identifier: Apache-2.0
"""Claude closes a cap of unknown type in a fresh, restricted Claude Code session, through the MCP server.

    python -m xela_umi_sim.agent.claude_code_agent --cap twist-ccw --seed 2
    python -m xela_umi_sim.agent.claude_code_agent --cap snap --print-command   # show the command, run nothing

The session gets the cap tools and nothing else: no built-in tools (``--tools ""``), no MCP servers but the cap
server (``--strict-mcp-config``), every cap tool allowed and anything else refused without asking
(``--allowedTools mcp__cap --permission-mode dontAsk``), no skills or slash commands, no saved session, no project or local settings. It runs
in a new empty folder outside the repository, so it finds no project memory, CLAUDE.md or AGENTS.md. The cap's class and seed
reach only the MCP server, on its command line; the session has no tool that could read them.

The MCP server writes the episode log (calls, answer, score) when Claude calls ``finish``; this script adds
Claude Code's stream of events beside it and prints the score.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xela_umi_sim.agent.cap_tools import TASK_PROMPT

REPO = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO / "xela_umi_sim" / "outputs" / "agent"
SYSTEM_PROMPT = TASK_PROMPT + (
    "\nThe robot's tools are those of the `cap` MCP server. Use only them: act, read what each tool reports, and "
    "decide the next step from it.\n"
)
# a tool runs one skill to its stop, which can take minutes of CPU; the server imports the simulator on start
TIMEOUTS = {"MCP_TOOL_TIMEOUT": "900000", "MCP_TIMEOUT": "120000"}
FIRST_MESSAGE = "The cap is on its pick stand. Close it on the base, then call finish."


def build_command(cap: str, seed: int, log: Path, model: str, budget: float, max_calls: int,
                  python: str = sys.executable) -> tuple[list[str], dict]:  # fmt: skip
    """The ``claude`` command line for one episode, and its MCP config."""
    server = [python, "-m", "xela_umi_sim.agent.mcp_server", "--cap", cap, "--seed", str(seed)]
    server += ["--log", str(log), "--max-calls", str(max_calls)]
    config = {"mcpServers": {"cap": {"command": server[0], "args": server[1:], "env": {"PYTHONPATH": str(REPO)}}}}
    command = [
        "claude",
        "-p",
        FIRST_MESSAGE,
        "--model",
        model,
        "--system-prompt",
        SYSTEM_PROMPT,
        "--mcp-config",
        json.dumps(config),
        "--strict-mcp-config",
        "--tools",
        "",
        "--allowedTools",
        "mcp__cap",
        "--permission-mode",
        "dontAsk",
        "--disable-slash-commands",
        "--setting-sources",
        "user",
        "--no-session-persistence",
        "--max-budget-usd",
        f"{budget:g}",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    return command, config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", required=True, help="Hidden class of the cap.")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--budget-usd", type=float, default=5.0, help="Claude Code's --max-budget-usd.")
    parser.add_argument("--max-calls", type=int, default=40, help="Tool calls allowed per episode.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--print-command", action="store_true", help="Print the command and exit.")
    args = parser.parse_args(argv)

    tag = f"{args.cap}_s{args.seed}_claude-code"
    log = (args.output_dir / f"{tag}.json").resolve()
    command, _ = build_command(args.cap, args.seed, log, args.model, args.budget_usd, args.max_calls)
    if args.print_command:
        timeouts = " ".join(f"{k}={v}" for k, v in TIMEOUTS.items())
        print(f"cd $(mktemp -d) && {timeouts} " + shlex.join(command))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="cap-agent-")
    events_path = args.output_dir / f"{tag}_events.jsonl"
    print(f"cap {args.cap} seed {args.seed}, Claude Code ({args.model}); events -> {events_path}")
    with open(events_path, "w") as events:
        env = {**os.environ, **TIMEOUTS}
        process = subprocess.Popen(command, cwd=workdir, stdout=subprocess.PIPE, text=True, env=env)
        for line in process.stdout:
            events.write(line)
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            for block in event.get("message", {}).get("content", []) if isinstance(event.get("message"), dict) else []:
                if block.get("type") == "text" and block["text"].strip():
                    print(f"  claude: {block['text'].strip()}")
                elif block.get("type") == "tool_use":
                    print(f"  {block['name'].removeprefix('mcp__cap__')}({json.dumps(block.get('input', {}))})")
            if event.get("type") == "result":
                print(f"  session: {event.get('subtype')}, {event.get('num_turns')} turns, "
                      f"${event.get('total_cost_usd', 0):.2f}")  # fmt: skip
        process.wait()
    if not log.exists():
        print("no episode log: the MCP server never started an episode")
        return 1
    result = json.loads(log.read_text())["result"]
    print(f"closed {result['closed']} (answer {result['answer']['cap_kind']}, correct {result['answer_correct']}); "
          f"{result['tool_calls']} calls, {result['simulated_time']:.1f} s simulated")  # fmt: skip
    return 0 if result["closed"] else 1


if __name__ == "__main__":
    sys.exit(main())
