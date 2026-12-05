# SPDX-License-Identifier: Apache-2.0
"""Nut-threading demo: simulate, log, and render the side-by-side video.

    python xela_umi_sim/run_nut_demo.py --renderer rtx      # real threads: needs CUDA
    python xela_umi_sim/run_nut_demo.py --thread none --device cpu --no-video

The arm picks an M16 nut from a stand, lowers it onto a fixed bolt until the pad feels it land, turns
it down with release-and-regrasp strokes, and stops when the shear on the pad says it is tight.
Writes ``outputs/nut_demo.mp4``, ``outputs/nut_demo_log.npz`` and ``outputs/nut_demo_meta.json``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import warp as wp

from xela_umi_sim.nut_task import nut_config, run_nut_episode, summarize_nut

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default=None, help="Warp device (default: CUDA if available, else CPU).")
    parser.add_argument("--thread", default="mesh", choices=("mesh", "none"), help="Real threads or the CPU stand-in.")
    parser.add_argument("--asset-dir", default=None, help="Folder with the Factory nut/bolt OBJ files.")
    parser.add_argument("--sdf-cache-dir", default=None, help="Where to cache the mesh distance fields.")
    parser.add_argument("--seat-height", type=float, default=None, help="Collar top above the bolt base [m].")
    parser.add_argument("--blind-turn-deg", type=float, default=None, help="Ignore touch; stop after this rotation.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--name", default="nut_demo")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--renderer", default=None, choices=("auto", "gl", "camera", "rtx"))
    parser.add_argument("--video-scale", type=float, default=1.0)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    wp.config.quiet = True
    cfg = nut_config()
    cfg.device = args.device
    cfg.nut.thread = args.thread
    cfg.nut.asset_dir = args.asset_dir
    cfg.nut.sdf_cache_dir = args.sdf_cache_dir
    if args.seat_height is not None:
        cfg.nut.seat_height = args.seat_height
    if args.blind_turn_deg is not None:
        cfg.nut.tactile_stop = False
        cfg.nut.blind_turn_deg = args.blind_turn_deg
    if args.renderer is not None:
        cfg.video.renderer = args.renderer

    episode = run_nut_episode(cfg, record_frames=not args.no_video)
    print(summarize_nut(episode))
    out = args.output_dir
    paths = {"npz": out / f"{args.name}_log.npz", "meta": out / f"{args.name}_meta.json"}
    if not args.no_video:
        from xela_umi_sim.video import render_video  # noqa: PLC0415

        paths["video"] = out / f"{args.name}.mp4"
        route = render_video(episode, paths["video"], scale=args.video_scale)
        episode.meta["video"] = {"path": str(paths["video"]), "render_route": route}
    episode.save(paths["npz"], paths["meta"])
    for key, path in paths.items():
        note = f" (render route: {episode.meta['video']['render_route']})" if key == "video" else ""
        print(f"wrote {path}{note}")
    return 0 if episode.success else 1


if __name__ == "__main__":
    sys.exit(main())
