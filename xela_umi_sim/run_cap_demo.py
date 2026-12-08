# SPDX-License-Identifier: Apache-2.0
"""Cap task demo: close a cap whose fastening is hidden, and the table of fixed scripts against cap classes.

    python xela_umi_sim/run_cap_demo.py --cap twist-ccw                       # expert, one cap, with video
    python xela_umi_sim/run_cap_demo.py --cap thread-cw --strategy push+turn-ccw --no-video
    python xela_umi_sim/run_cap_demo.py --table --device cpu                  # every strategy x every class

A cap is a right- or left-hand thread, a twist-lock that locks clockwise or counter-clockwise, or a snap; all
look the same. The expert strategy finds out which by touch (push: click? twist: drop, advance or nothing?) and
closes it. Fixed scripts run the same skills with no decisions. Writes ``outputs/cap_<cap>_<strategy>.mp4`` and its
log and metadata, or ``outputs/cap_table.json`` and ``outputs/cap_table.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp

from xela_umi_sim.cap_hidden import CLASSES
from xela_umi_sim.cap_scene import cap_config
from xela_umi_sim.cap_task import STRATEGIES, run_cap_episode, summarize_cap

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def run_table(cfg, strategies, classes, seed: int, out: Path, name: str = "cap_table") -> dict:
    """Run every strategy on every class; write the closed / not-closed table."""
    table: dict[str, dict[str, dict]] = {}
    for strategy in strategies:
        table[strategy] = {}
        for label in classes:
            episode = run_cap_episode(label, strategy, cfg, seed=seed)
            print(summarize_cap(episode), flush=True)
            res = episode.meta["result"]
            table[strategy][label] = {
                "closed": bool(res["closed"]),
                "belief": episode.meta["outcome"].get("belief"),
                "trail": episode.meta["outcome"].get("trail"),
                "simulated_time": round(episode.meta["simulated_time"], 2),
                "wall_time": round(episode.wall_time, 1),
            }
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.json", "w") as f:
        json.dump({"seed": seed, "device": cfg.device, "table": table}, f, indent=2)
    lines = ["| strategy | " + " | ".join(classes) + " | closed |", "|---" * (len(classes) + 2) + "|"]
    for strategy, row in table.items():
        cells = ["yes" if row[c]["closed"] else "no" for c in classes]
        lines.append(f"| {strategy} | " + " | ".join(cells) + f" | {cells.count('yes')}/{len(classes)} |")
    (out / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return table


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="Warp device (default: CUDA if available, else CPU).")
    parser.add_argument("--cap", default="twist-ccw", choices=CLASSES, help="Hidden class of the cap.")
    parser.add_argument("--seed", type=int, default=2, help="Seed of the slot angle and the snap force.")
    parser.add_argument("--strategy", default="expert", choices=STRATEGIES)
    parser.add_argument("--table", action="store_true", help="Run every strategy on every class (no video).")
    parser.add_argument("--strategies", default=None, help="Comma-separated strategies for --table (default: all).")
    parser.add_argument("--table-name", default="cap_table", help="Output name of --table.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--renderer", default=None, choices=("auto", "gl", "camera", "rtx"))
    parser.add_argument("--video-scale", type=float, default=1.0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    wp.config.quiet = True
    cfg = cap_config()
    cfg.device = args.device
    if args.renderer is not None:
        cfg.video.renderer = args.renderer
    if args.table:
        strategies = args.strategies.split(",") if args.strategies else list(STRATEGIES)
        unknown = set(strategies) - set(STRATEGIES)
        if unknown:
            parser.error(f"unknown strategies: {sorted(unknown)}")
        table = run_table(cfg, strategies, CLASSES, args.seed, args.output_dir, args.table_name)
        return 0 if "expert" not in table or all(row["closed"] for row in table["expert"].values()) else 1

    episode = run_cap_episode(args.cap, args.strategy, cfg, seed=args.seed, record_frames=not args.no_video)
    print(summarize_cap(episode))
    out = args.output_dir
    name = f"cap_{args.cap}_{args.strategy}".replace("+", "_")
    paths = {"npz": out / f"{name}_log.npz", "meta": out / f"{name}_meta.json"}
    if not args.no_video:
        from xela_umi_sim.video import render_video  # noqa: PLC0415

        paths["video"] = out / f"{name}.mp4"
        route = render_video(episode, paths["video"], scale=args.video_scale)
        episode.meta["video"] = {"path": str(paths["video"]), "render_route": route}
    episode.save(paths["npz"], paths["meta"])
    for key, path in paths.items():
        note = f" (render route: {episode.meta['video']['render_route']})" if key == "video" else ""
        print(f"wrote {path}{note}")
    return 0 if episode.success else 1


if __name__ == "__main__":
    sys.exit(main())
