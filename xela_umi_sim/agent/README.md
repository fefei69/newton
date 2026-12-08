# Claude closes the cap

The cap task (`../README.md`, "Cap task") as an agent's job: Claude picks up a cap of unknown type, works out
from touch alone which of the five kinds it is, closes it, and says what it found. Claude never sees the cap, the
scene or the verifier. It calls the robot's skills as tools, and each tool returns what the robot felt.

| File | What it is |
|---|---|
| `cap_tools.py` | The tools: one episode (`CapToolbox`), the tool definitions (`TOOL_SPECS`) and the task as Claude reads it (`TASK_PROMPT`). Each tool runs one skill of `cap_skills.py` to its own stop. |
| `api_agent.py` | Claude through the Claude API: a hand-written tool loop (streamed requests, adaptive thinking), and `--policy scripted`, the expert's decision tree played through the same tools without the API. |
| `mcp_server.py` | The same tools as an MCP server (stdio), one episode per server process. |
| `claude_code_agent.py` | Claude in a fresh Claude Code session restricted to that server. |

Both routes write `xela_umi_sim/outputs/agent/<cap>_s<seed>_<route>.json`: every tool call and its result,
Claude's answer, and the score (closed, answer correct, calls, simulated time). The API route also saves the
conversation and the token use; the Claude Code route saves its stream of events beside it.

## The tools

| Tool | Does | Reports |
|---|---|---|
| `pick_up_cap` | grasp the cap on its stand and lift it | |
| `move_over_base` | carry it above the base | |
| `lower_until_contact` | lower until the pad feels the landing | travel, estimated height above the seat |
| `push(max_force_n)` | press down up to a force, stop on a click; then let go and grasp again | peak force, clicked, travel |
| `twist(direction, max_deg, stop_on_drop)` | turn while pressing 1 N, until a hard stop, a drop, the angle or the wrist limit | turned, descent, peak shear, why it stopped, wrist room |
| `regrasp(direction)` | let go, turn the tool back by a multiple of 60 deg, grasp again | wrist room |
| `pull_test(force_n)` | pull up and see whether the cap comes | lift, peak pull, held |
| `get_state` | | yaw, wrist room, forces |
| `finish(cap_kind, reason)` | let go, retreat, end the episode | |

Every result also gives the simulated time and the tool calls left (40 by default). The order is enforced:
nothing works on the base before the cap has landed on it, and nothing works after `finish`.

## Running it

Scripted policy, no API (checks the tools; one episode takes about 2 min of CPU):

```bash
uv run python -m xela_umi_sim.agent.api_agent --cap twist-ccw --seed 2 --policy scripted
```

Claude through the API (needs the `anthropic` package and credentials):

```bash
uv pip install -r xela_umi_sim/agent/requirements.txt
ant auth login   # or set ANTHROPIC_API_KEY
uv run python -m xela_umi_sim.agent.api_agent --cap twist-ccw --seed 2
```

If Claude Code warns that its own `/login` is expiring or has ended, run `/login` there before going on;
otherwise Claude Code can switch to this sign-in without asking, which sends the conversation so far to the
Console organization and bills it.

Claude in Claude Code (uses your Claude Code sign-in; `--budget-usd` caps one episode, 5 by default):

```bash
uv run python -m xela_umi_sim.agent.claude_code_agent --cap twist-ccw --seed 2
uv run python -m xela_umi_sim.agent.claude_code_agent --cap snap --print-command   # the command only
```

The session gets no built-in tools (`--tools ""`), no MCP server but the cap server (`--strict-mcp-config`),
every cap tool allowed and everything else refused without a prompt (`--allowedTools mcp__cap
--permission-mode dontAsk`), no skills, no project or local settings, and no saved session. It runs in a new
empty folder outside the repository, so it finds no memory, CLAUDE.md or AGENTS.md. User settings still load
(`--setting-sources user`). The cap's class and seed reach only the MCP server's command line.

## What keeps the answer hidden

- The tools return only robot-side signals: pad forces, the tool's pose from the joints, the skills' own
  estimates. `xela_umi_sim/tests/test_cap_task.py` checks that the skills never read the hidden modules.
- The class is chosen by the harness, and the verifier runs only after `finish`, in the harness.
- In the Claude Code route the session has no tool that reads files or runs commands.

## What has been checked

- `tests/test_cap_agent.py` (7 tests, about 2 min on the CPU): the tools touch no hidden attribute, inputs are
  validated, the order and the call budget are enforced, the scripted policy closes a snap cap through the
  harness loop, the MCP server lists exactly these tools over stdio, and the Claude Code command is restricted.
- The scripted policy through the tools closes all five classes at seed 2 and names each correctly, in 6 to
  11 calls and 16 to 33 s of simulated time (1.7 to 2.6 min of CPU per episode).
- A whole episode through the MCP server over stdio (the scripted policy as the client, thread-ccw): closed,
  answer correct, log read back as `claude_code_agent.py` reads it. The longest call took 28 s of wall time.
- Orders the expert never uses: after a loose cap's pull test, a wrong-way twist shows the same 0.16 mm descent
  as a fresh probe (no fake thread signature); pulls of 2 and 4 N and a 2 N push behave as described.
- The API request was built offline against the installed SDK (a mock transport answered 400): the parameters
  are accepted and an API error comes back as an exception, not as a silent stop.
- **Claude, API route, all five classes** (2026-12-08, `claude-opus-5-5`, effort high, seed 2, one episode each):

  | Cap | Closed | Answer | Tool calls | Simulated | Wall | Output tokens | Cache read / written |
  |---|---|---|---|---|---|---|---|
  | snap | yes | snap | 11 | 25.5 s | 2.7 min | 2.4k | 35k / 5.7k |
  | thread-cw | yes | thread-cw | 11 | 28.8 s | 2.8 min | 1.4k | 35k / 2.3k |
  | thread-ccw | yes | thread-ccw | 12 | 31.0 s | 3.2 min | 2.1k | 43k / 2.9k |
  | twist-cw | yes | twist-cw | 7 | 16.5 s | 1.7 min | 1.1k | 16k / 3.7k |
  | twist-ccw | yes | twist-ccw | 9 | 18.6 s | 2.1 min | 2.2k | 29k / 2.7k |

  The scripted expert needs 6 to 11 calls. Claude found its own order. On the snap it twisted first, saw
  the cap sink 0.5 mm and stop (not a thread), found it loose in a pull test, then pushed and felt the click.
  On the twist-ccw cap, clockwise stopped after 10 deg; it checked with a pull test (loose), then locked
  counter-clockwise. On thread-ccw, clockwise did nothing and counter-clockwise drew the cap down; it ran the
  cap to a hard stop and confirmed tightness with a pull and a last short turn. One seed and one episode per
  class: a first result, not a rate. The Claude Code route has not run.
