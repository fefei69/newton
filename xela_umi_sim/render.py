# SPDX-License-Identifier: Apache-2.0
"""Offscreen rendering of the scene to numpy images.

Two routes, chosen by ``cfg.video.renderer``:

* ``"gl"``: ``newton.viewer.ViewerGL(headless=True)`` + ``get_frame()``. Needs offscreen
  OpenGL (EGL); pyglet is put in headless mode before the viewer is created.
* ``"camera"``: ``newton.sensors.SensorCamera``, Newton's Warp ray tracer. Needs no OpenGL
  and runs on the CPU or on CUDA.

``"auto"`` tries the GL route and falls back to the camera route when no GL context can
be created (for example on a compute node without EGL).
"""

from __future__ import annotations

import logging
import math

import numpy as np
import warp as wp

import newton

from .config import Config

logger = logging.getLogger("xela_umi_sim")


def look_at_rotation(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Camera-to-world rotation of a camera at ``eye`` looking at ``target`` (-z forward, +y up)."""
    forward = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, forward)
    return np.stack([right, cam_up, -forward], axis=1)


def project(points, eye, target, fov_deg: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Project world points with the pinhole model both routes use.

    Args:
        points: World points ``(N, 3)`` [m].
        eye: Camera position [m].
        target: Point the camera looks at [m].
        fov_deg: Vertical field of view [deg].
        width: Image width [px].
        height: Image height [px].

    Returns:
        Pixel coordinates ``(N, 2)`` and depth along the view direction ``(N,)`` [m].
    """
    rot = look_at_rotation(eye, target)
    v = (np.atleast_2d(np.asarray(points, dtype=np.float64)) - np.asarray(eye, dtype=np.float64)) @ rot
    depth = -v[:, 2]
    safe = np.where(np.abs(depth) < 1.0e-9, 1.0e-9, depth)
    t = math.tan(math.radians(0.5 * fov_deg))
    x_ndc = v[:, 0] / safe / (t * width / height)
    y_ndc = v[:, 1] / safe / t
    return np.stack([(x_ndc + 1.0) * 0.5 * width, (1.0 - y_ndc) * 0.5 * height], axis=1), depth


class SceneRenderer:
    """Renders a model state from an arbitrary camera to an ``(H, W, 3)`` uint8 image.

    Args:
        model: Model to render.
        cfg: Package configuration (``cfg.video`` selects the route and the base resolution).
    """

    def __init__(self, model: newton.Model, cfg: Config):
        self.model = model
        self.cfg = cfg
        self.width = cfg.video.sim_width
        self.height = cfg.video.sim_height
        self.route = None
        self._viewer = None
        self._camera = None
        self._samples = 1
        self._cache = {}

        wanted = cfg.video.renderer
        if wanted not in ("auto", "gl", "camera"):
            raise ValueError(f"unknown renderer {wanted!r}")
        if wanted in ("auto", "gl"):
            try:
                self._init_gl()
                self.route = "gl"
            except Exception as exc:
                if wanted == "gl":
                    raise
                logger.warning(
                    "ViewerGL(headless=True) is not available (%s: %s); using SensorCamera", type(exc).__name__, exc
                )
        if self.route is None:
            self._init_camera()
            self.route = "camera"

    # ------------------------------------------------------------------ GL route
    def _init_gl(self) -> None:
        import pyglet

        pyglet.options["headless"] = True  # must be set before the first ViewerGL exists
        viewer = newton.viewer.ViewerGL(width=self.width, height=self.height, headless=True)
        viewer.set_model(self.model)
        self._viewer = viewer

    def _render_gl(self, state, eye, target, fov_deg, width, height) -> np.ndarray:
        from PIL import Image

        viewer = self._viewer
        d = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
        yaw = math.degrees(math.atan2(d[1], d[0]))
        pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        # match the vertical field of view of the requested crop
        aspect, full_aspect = width / height, self.width / self.height
        if aspect < full_aspect:
            viewer.camera.fov = fov_deg
        else:
            viewer.camera.fov = math.degrees(
                2.0 * math.atan(math.tan(math.radians(0.5 * fov_deg)) * aspect / full_aspect)
            )
        viewer.set_camera(wp.vec3(*[float(v) for v in eye]), pitch, yaw)
        viewer.begin_frame(0.0)
        viewer.log_state(state)
        viewer.end_frame()
        frame = viewer.get_frame().numpy()
        if (width, height) == (self.width, self.height):
            return np.ascontiguousarray(frame)
        # centre-crop to the requested aspect ratio, then resize
        if aspect < full_aspect:
            crop_w = round(self.height * aspect)
            x0 = (self.width - crop_w) // 2
            frame = frame[:, x0 : x0 + crop_w]
        else:
            crop_h = round(self.width / aspect)
            y0 = (self.height - crop_h) // 2
            frame = frame[y0 : y0 + crop_h]
        return np.asarray(Image.fromarray(np.ascontiguousarray(frame)).resize((width, height), Image.LANCZOS))

    # ------------------------------------------------------------------ camera route
    def _init_camera(self) -> None:
        from newton.sensors import SensorCamera  # noqa: PLC0415

        vc = self.cfg.video
        camera = SensorCamera(self.model)
        direction = np.asarray(vc.light_direction, dtype=np.float64)
        direction /= np.linalg.norm(direction)
        camera.create_default_light(enable_shadows=True, direction=wp.vec3f(*direction), color=vc.light_color)
        camera.set_ambient_light(vc.ambient_sky, vc.ambient_ground)
        config = camera.default_render_config
        config.enable_shadows = True
        modes = {
            "none": SensorCamera.AntiAliasing.NONE,
            "msaa": SensorCamera.AntiAliasing.MSAA,
            "ssaa": SensorCamera.AntiAliasing.SSAA,
        }
        if vc.anti_aliasing not in modes:
            raise ValueError(f"unknown anti_aliasing {vc.anti_aliasing!r}")
        config.anti_aliasing = modes[vc.anti_aliasing]
        self._samples = 1 if vc.anti_aliasing == "none" else max(1, int(vc.samples))
        floor = [i for i, label in enumerate(self.model.shape_label) if label == "floor"]
        if vc.checker_floor and floor:
            config.enable_textures = True
            camera.assign_checkerboard_material(shape_indices=floor)
        r, g, b = vc.background
        camera.default_clear_data = SensorCamera.ClearData(clear_color=0xFF000000 | (b << 16) | (g << 8) | r)
        self._camera = camera

    def _render_camera(self, state, eye, target, fov_deg, width, height) -> np.ndarray:
        from newton.sensors import SensorCamera  # noqa: PLC0415

        key = (width, height, round(fov_deg, 6))
        if key not in self._cache:
            rays = SensorCamera.compute_camera_rays_pinhole(
                width,
                height,
                camera_fov=math.radians(fov_deg),
                sample_count=self._samples,
                device=self.model.device,
            )
            self._cache[key] = (rays, self._camera.allocate_image_color(1, width, height))
        rays, image = self._cache[key]
        rot = look_at_rotation(eye, target)
        quat = wp.quat_from_matrix(wp.mat33(*rot.flatten().tolist()))
        transform = wp.array(
            [wp.transformf(wp.vec3f(*[float(v) for v in eye]), quat)], dtype=wp.transformf, device=self.model.device
        )
        self.model.bvh_refit_shapes(state)
        self._camera.update(state, transform, rays, color_image=image)
        rgba = SensorCamera.Utils.to_rgba_from_color(image).numpy()
        return np.ascontiguousarray(rgba[0, :, :, :3])

    # ------------------------------------------------------------------ public
    def render(
        self, state: newton.State, eye, target, fov_deg: float, width: int | None = None, height: int | None = None
    ) -> np.ndarray:
        """Render ``state`` from a camera at ``eye`` looking at ``target``.

        Args:
            state: State to draw.
            eye: Camera position [m].
            target: Point the camera looks at [m].
            fov_deg: Vertical field of view [deg].
            width: Image width [px]; defaults to ``cfg.video.sim_width``.
            height: Image height [px]; defaults to ``cfg.video.sim_height``.

        Returns:
            Image ``(height, width, 3)``, uint8 RGB.
        """
        width = width or self.width
        height = height or self.height
        if self.route == "gl":
            return self._render_gl(state, eye, target, fov_deg, width, height)
        return self._render_camera(state, eye, target, fov_deg, width, height)

    def close(self) -> None:
        """Release the GL viewer, if any."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None


def draw_frame_axes(
    image: np.ndarray, origin, rotation, eye, target, fov_deg: float, length: float = 0.012, labels=("x", "y", "z")
) -> np.ndarray:
    """Overlay a coordinate frame as red/green/blue debug lines.

    Args:
        image: Image ``(H, W, 3)`` uint8.
        origin: Frame origin in world coordinates [m].
        rotation: Rotation matrix whose columns are the frame axes in world coordinates.
        eye: Camera position used for ``image`` [m].
        target: Camera target used for ``image`` [m].
        fov_deg: Vertical field of view used for ``image`` [deg].
        length: Drawn axis length [m].
        labels: Text drawn at the axis tips.

    Returns:
        New image with the overlay.
    """
    from PIL import Image, ImageDraw, ImageFont

    h, w = image.shape[:2]
    origin = np.asarray(origin, dtype=np.float64)
    tips = origin[None] + length * np.asarray(rotation, dtype=np.float64).T
    px, _ = project(np.vstack([origin[None], tips]), eye, target, fov_deg, w, h)
    img = Image.fromarray(image)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(12, h // 40))
    for i, colour in enumerate(((230, 40, 40), (30, 170, 60), (40, 90, 235))):
        draw.line([tuple(px[0]), tuple(px[i + 1])], fill=colour, width=max(2, h // 240))
        draw.text((px[i + 1][0] + 3, px[i + 1][1] - 6), labels[i], fill=colour, font=font)
    return np.asarray(img)
