# SPDX-License-Identifier: Apache-2.0
"""Side-by-side demo video: sim view on the left, tactile panel on the right.

Frames are rendered from the logged body poses and the logged tactile samples of
one episode, so the two halves always show the same simulation time.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np

from .config import Config
from .render import SceneRenderer
from .tactile_viz import TactilePanel
from .xela_pad import quat_to_matrix

logger = logging.getLogger("xela_umi_sim")


def _even(value: float) -> int:
    return max(2, 2 * round(value / 2.0))


def camera_pose(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Fixed camera position and target of the sim view."""
    base = np.array(cfg.base_position)
    return base + np.array(cfg.video.camera_pos_offset), base + np.array(cfg.video.camera_target_offset)


def _paste_inset(image: np.ndarray, inset: np.ndarray, margin: int) -> np.ndarray:
    """Paste the close-up into the lower-left corner with a thin light border."""
    h, w = inset.shape[:2]
    y0 = image.shape[0] - margin - h
    x0 = margin
    image[y0 - 2 : y0 + h + 2, x0 - 2 : x0 + w + 2] = (245, 245, 245)
    image[y0 : y0 + h, x0 : x0 + w] = inset
    return image


def render_video(episode, path: Path, scale: float = 1.0, max_frames: int | None = None) -> str:
    """Render and encode the demo video (H.264, yuv420p).

    Args:
        episode: Episode from :func:`xela_umi_sim.run_demo.run_episode` recorded with ``record_frames=True``.
        path: Output ``.mp4`` path.
        scale: Resolution scale; 1.0 gives the specified 1600 x 720.
        max_frames: Optional limit on the number of frames (for quick tests).

    Returns:
        The render route that was used: ``"gl"``, ``"camera"`` or ``"rtx"``.
    """
    import imageio_ffmpeg  # noqa: PLC0415

    cfg, scene, a = episode.cfg, episode.scene, episode.arrays
    vc = cfg.video
    if "frame_body_q" not in a:
        raise ValueError("the episode was recorded without frames")
    sim_w, sim_h = _even(vc.sim_width * scale), _even(vc.sim_height * scale)
    stop = episode.meta.get("insert_stop")
    events = [(float(stop["time"]), "tactile stop")] if stop else []
    events += [(float(time_), str(label)) for time_, label in episode.meta.get("events", [])]
    panel = TactilePanel(
        cfg,
        a["t"],
        a["tactile_forces"],
        a["phase_id"],
        scale=sim_h / vc.sim_height,
        events=events,
        phase_names=episode.meta.get("phase_names"),
    )
    if panel.map_height + panel.plot_height != sim_h:
        raise ValueError("map_height + plot_height must equal sim_height")
    width, height = sim_w + panel.width, sim_h

    renderer = SceneRenderer(scene.model, cfg)
    state = scene.model.state()
    eye, target = camera_pose(cfg)
    inset_px = _even(vc.inset_size * sim_h / vc.sim_height)
    tcp_offset = np.array(scene.tcp_offset)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (width, height),
        fps=vc.fps,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=2,
        output_params=["-crf", str(vc.crf), "-preset", "medium", "-movflags", "+faststart"],
    )
    writer.send(None)
    n_frames = len(a["frame_t"]) if max_frames is None else min(max_frames, len(a["frame_t"]))
    wall0 = time.perf_counter()

    def render_inset(k: int) -> np.ndarray:
        body_q = a["frame_body_q"][k]
        state.body_q.assign(body_q)
        ee = body_q[scene.ee_body]
        tcp = ee[:3] + quat_to_matrix(ee[3:7]) @ tcp_offset
        offset = np.array(vc.inset_eye_offset)
        if vc.inset_follow_yaw:
            closing = quat_to_matrix(ee[3:7])[:, 1]  # the gripper's closing axis: world +y when the tool is not turned
            yaw = math.atan2(-closing[0], closing[1])
            c, s = math.cos(yaw), math.sin(yaw)
            offset = np.array([c * offset[0] - s * offset[1], s * offset[0] + c * offset[1], offset[2]])
        return renderer.render(state, tcp + offset, tcp, vc.inset_fov_deg, inset_px, inset_px)

    try:
        # The path tracer accumulates over time, so it must not switch cameras on every frame:
        # render all close-ups first, then the main view.
        insets = None
        if vc.inset and renderer.route == "rtx":
            insets = [render_inset(k).copy() for k in range(n_frames)]
            logger.info("rendered %d close-ups (%.1f s)", n_frames, time.perf_counter() - wall0)
        for k in range(n_frames):
            body_q = a["frame_body_q"][k]
            state.body_q.assign(body_q)
            image = renderer.render(state, eye, target, vc.camera_fov_deg, sim_w, sim_h).copy()
            if vc.inset:
                inset = insets[k] if insets is not None else render_inset(k)
                image = _paste_inset(image, inset, margin=_even(12 * sim_h / vc.sim_height))
            tactile = panel.frame(int(a["frame_tactile_index"][k]), float(a["frame_t"][k]), int(a["frame_phase_id"][k]))
            frame = np.ascontiguousarray(np.hstack([image, tactile]), dtype=np.uint8)
            assert frame.shape == (height, width, 3)
            writer.send(frame.tobytes())
            if (k + 1) % 60 == 0:
                logger.info("video frame %d / %d (%.1f s)", k + 1, n_frames, time.perf_counter() - wall0)
    finally:
        writer.close()
        route = renderer.route
        renderer.close()
    return route


def save_png(image: np.ndarray, path: Path) -> None:
    """Write an RGB image as PNG."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(image)).save(path)
