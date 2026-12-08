# SPDX-License-Identifier: Apache-2.0
"""Claude closes a cap of unknown type through the Claude API: a manual tool loop over :mod:`.cap_tools`.

    ant auth login   # or set ANTHROPIC_API_KEY
    python -m xela_umi_sim.agent.api_agent --cap twist-ccw --seed 2
    python -m xela_umi_sim.agent.api_agent --cap snap --policy scripted   # no API: the scripted policy

Each episode is one conversation. The system prompt is the task (:data:`.cap_tools.TASK_PROMPT`); the tools are
the robot's skills. Claude calls one tool at a time and reads what the robot felt; the loop ends when it calls
``finish``, runs out of tool calls, or stops twice without calling ``finish``. The harness then scores the
episode against the hidden cap and writes the conversation, the calls and the score to
``outputs/agent/<cap>_s<seed>_<policy>.json``.

The loop is written out (not the SDK's tool runner) so the harness can stop at ``finish``, count calls and log
every turn. ``--policy scripted`` runs the expert's decision tree through the same tools, to check the tools
without spending API calls.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from xela_umi_sim.agent.cap_tools import SPECS_BY_NAME, TASK_PROMPT, TOOL_SPECS, CapToolbox

MODEL = "claude-opus-5-5"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "agent"
FIRST_MESSAGE = "The cap is on its pick stand. Close it on the base, then call finish."
NUDGE = "The episode is not over. Keep going with the tools, or call finish if you are done."


# ---------------------------------------------------------------------------- tool input validation
_TYPES = {"string": str, "number": (int, float), "boolean": bool, "object": dict}


def validate(name: str, args) -> str | None:
    """Check ``args`` against tool ``name``'s schema; return a message for Claude, or None if valid."""
    spec = SPECS_BY_NAME.get(name)
    if spec is None:
        return f"unknown tool {name!r}"
    if not isinstance(args, dict):
        return "the input must be a JSON object"
    schema = spec["input_schema"]
    props = schema["properties"]
    for key in schema.get("required", ()):
        if key not in args:
            return f"missing argument {key!r}"
    for key, value in args.items():
        if key not in props:
            return f"unknown argument {key!r}"
        prop = props[key]
        kind = _TYPES[prop["type"]]
        if (isinstance(value, bool) and prop["type"] != "boolean") or not isinstance(value, kind):
            return f"{key} must be a {prop['type']}"
        if "enum" in prop and value not in prop["enum"]:
            return f"{key} must be one of {prop['enum']}"
    return None


# ---------------------------------------------------------------------------- the loop
def run_episode(box: CapToolbox, call_model: Callable[[list], object], max_turns: int = 60,
                max_nudges: int = 2, log: Callable[[str], None] = print,
                conversation: list | None = None) -> list:  # fmt: skip
    """Drive one episode: ask ``call_model`` for the next turn, run its tool calls on ``box``, repeat.

    Args:
        box: The episode's tools.
        call_model: Takes the conversation (a list of messages) and returns the assistant's next message, an object
            with ``content`` (blocks with ``type``; ``tool_use`` blocks carry ``id``, ``name`` and ``input``) and
            ``stop_reason``.
        max_turns: Model calls allowed.
        max_nudges: Times Claude may stop without calling ``finish`` before the harness gives up.
        log: Where to print progress.
        conversation: A list to fill with the conversation as it goes (so a caller keeps it if this raises).

    Returns:
        The conversation.
    """
    messages: list = conversation if conversation is not None else []
    messages.append({"role": "user", "content": FIRST_MESSAGE})
    nudges = 0
    for _turn in range(max_turns):
        response = call_model(messages)
        messages.append({"role": "assistant", "content": response.content})
        for block in response.content:
            if block.type == "text" and block.text.strip():
                log(f"  claude: {block.text.strip()}")
        if response.stop_reason in ("refusal", "max_tokens"):
            # a refusal or a cut-off turn can carry a truncated tool call: never run it
            log(f"  stopped: {response.stop_reason}")
            break
        if response.stop_reason == "pause_turn":
            continue
        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if not tool_uses:
            if box.done or nudges >= max_nudges:
                break
            nudges += 1
            messages.append({"role": "user", "content": NUDGE})
            continue
        results = []
        for block in tool_uses:
            problem = validate(block.name, block.input)
            if problem is not None:
                result, is_error = {"error": problem}, True
            else:
                result = box.call(block.name, block.input)
                is_error = "error" in result
            log(f"  {block.name}({json.dumps(block.input)}) -> {json.dumps(result)}")
            results.append(
                {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(result), "is_error": is_error}
            )
        messages.append({"role": "user", "content": results})
        if box.done:
            break
    return messages


# ---------------------------------------------------------------------------- Claude through the API
def claude_caller(model: str = MODEL, effort: str | None = "high", max_tokens: int = 16000):
    """``call_model`` for :func:`run_episode`: one streamed Messages API request per turn.

    Returns:
        The caller, and a dict of token usage summed over the episode.
    """
    import anthropic  # noqa: PLC0415

    client = anthropic.Anthropic()
    tools = [{**spec, "eager_input_streaming": True} for spec in TOOL_SPECS]
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    extra = {"output_config": {"effort": effort}} if effort else {}

    def call(messages: list):
        for attempt in range(3):
            try:
                with client.messages.stream(
                    model=model,
                    max_tokens=max_tokens,
                    system=TASK_PROMPT,
                    tools=tools,
                    tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                    thinking={"type": "adaptive", "display": "summarized"},
                    cache_control={"type": "ephemeral"},
                    messages=messages,
                    **extra,
                ) as stream:
                    response = stream.get_final_message()
                break
            except ValueError:
                # tool input the SDK could not parse at all: there is no tool_use id to answer, so ask again
                if attempt == 2:
                    raise
        for key in usage:
            usage[key] += getattr(response.usage, key, 0) or 0
        return response

    return call, usage


# ---------------------------------------------------------------------------- the scripted policy
class _Block:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class _Turn:
    def __init__(self, content, stop_reason):
        self.content, self.stop_reason = content, stop_reason


def scripted_caller():
    """``call_model`` that plays the expert's decision tree through the tools, reading only the tool results.

    It stands in for Claude to test the tools and the loop: it sees exactly what Claude would.
    """
    state = {"n": 0}

    def gen():
        def turn(direction: str, total: float, stop_on_drop: bool):
            """Turn up to ``total`` deg, regrasping at the wrist limit; return the last report and the angle."""
            turned, report = 0.0, {}
            while total - turned >= 1.0:
                report = yield ("twist", {"direction": direction, "max_deg": min(total - turned, 340.0),
                                          "stop_on_drop": stop_on_drop})  # fmt: skip
                turned += report.get("turned_deg", 0.0)
                if report.get("stop") != "wrist limit":
                    break
                yield ("regrasp", {"direction": direction})
            return report, turned

        def lock(direction: str):
            report, turned = yield from turn(direction, 90.0, False)
            if report.get("stop") == "hard stop" and turned < 20.0:
                direction = "ccw" if direction == "cw" else "cw"
                yield from turn(direction, 120.0, False)
            return direction

        yield ("pick_up_cap", {})
        yield ("move_over_base", {})
        landed = yield ("lower_until_contact", {})
        kind = direction = None
        if landed.get("height_above_seat_mm", 3.0) < 1.0:
            kind = "twist"
            direction = yield from lock("cw")
        else:
            push = yield ("push", {"max_force_n": 10})
            if push.get("clicked"):
                kind = "snap"
            else:
                for d, deg in (("cw", 150.0), ("ccw", 300.0)):
                    probe, _ = yield from turn(d, deg, True)
                    if probe.get("stop") == "dropped":
                        kind = "twist"
                        direction = yield from lock(d)
                        break
                    if probe.get("descent_mm", 0.0) >= 0.3:
                        kind, direction = "thread", d
                        if probe.get("stop") != "hard stop":
                            yield ("regrasp", {"direction": d})
                            yield from turn(d, 900.0, False)
                        break
        yield ("pull_test", {"force_n": 3})
        label = "unknown" if kind is None else kind if kind == "snap" else f"{kind}-{direction}"
        yield ("finish", {"cap_kind": label, "reason": "scripted decision tree"})

    steps = gen()

    def call(messages: list):
        last = messages[-1]["content"]
        try:
            if isinstance(last, str):
                name, args = next(steps)
            else:
                name, args = steps.send(json.loads(last[-1]["content"]))
        except StopIteration:
            return _Turn([_Block(type="text", text="done")], "end_turn")
        state["n"] += 1
        return _Turn([_Block(type="tool_use", id=f"tool_{state['n']}", name=name, input=args)], "tool_use")

    return call


# ---------------------------------------------------------------------------- entry point
def _plain(content) -> object:
    """Message content as plain JSON."""
    if isinstance(content, str):
        return content
    out = []
    for block in content:
        if isinstance(block, dict):
            out.append(block)
        elif hasattr(block, "model_dump"):
            out.append(block.model_dump(mode="json", exclude_none=True))
        else:
            out.append(dict(block.__dict__))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", required=True, help="Hidden class of the cap.")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--policy", choices=("claude", "scripted"), default="claude")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--effort", default="high", help="low, medium, high, xhigh or max; 'none' for the default.")
    parser.add_argument("--max-calls", type=int, default=40, help="Tool calls allowed per episode.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    import warp as wp  # noqa: PLC0415

    wp.config.quiet = True
    wp.config.log_level = wp.LOG_WARNING  # no module-load lines between the tool calls
    from xela_umi_sim.cap_scene import cap_config  # noqa: PLC0415

    cfg = cap_config()
    cfg.device = args.device
    box = CapToolbox(args.cap, args.seed, cfg, max_calls=args.max_calls)
    usage = None
    if args.policy == "claude":
        call, usage = claude_caller(args.model, None if args.effort == "none" else args.effort)
    else:
        call = scripted_caller()
    t0 = time.perf_counter()
    print(f"cap {args.cap} seed {args.seed}, policy {args.policy}")
    messages: list = []
    tag = f"{args.cap}_s{args.seed}_{args.policy}"
    try:
        messages = run_episode(box, call, conversation=messages)
    finally:
        # save whatever happened, even if the API or the loop failed part way: the calls may have been paid for
        box.save(
            args.output_dir / f"{tag}.json",
            {
                "route": "api",
                "policy": args.policy,
                "model": args.model if args.policy == "claude" else None,
                "usage": usage,
                "messages": [{"role": m["role"], "content": _plain(m["content"])} for m in messages],
                "wall_time": round(time.perf_counter() - t0, 1),
            },
        )
    result = box.result()
    v = result["verdict"]
    print(
        f"closed {result['closed']} (answer {result['answer']['cap_kind']}, correct {result['answer_correct']}); "
        f"{result['tool_calls']} calls, {result['simulated_time']:.1f} s simulated; "
        f"{v.get('above_seat_mm', math.nan):+.2f} mm above the seat"
    )
    if usage:
        print(f"tokens: {usage}")
    return 0 if result["closed"] else 1


if __name__ == "__main__":
    sys.exit(main())
