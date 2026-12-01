# SPDX-License-Identifier: Apache-2.0
"""Offscreen rendering of the scene to numpy images.

Three routes, chosen by ``cfg.video.renderer``:

* ``"gl"``: ``newton.viewer.ViewerGL(headless=True)`` + ``get_frame()``. Needs offscreen
  OpenGL (EGL); pyglet is put in headless mode before the viewer is created.
* ``"camera"``: ``newton.sensors.SensorCamera``, Newton's Warp ray tracer. Needs no OpenGL
  and runs on the CPU or on CUDA.
* ``"rtx"``: ``newton.viewer.ViewerRTX(headless=True)`` + ``get_frame()``, NVIDIA's OVRTX
  path tracer. Needs an RTX-capable GPU and Newton's ``rtx`` extra (``uv sync --extra rtx``);
  in headless mode it opens no window, so it needs no OpenGL.

``"auto"`` tries the GL route and falls back to the camera route when no GL context can
be created (for example on a compute node without EGL). It never picks the RTX route.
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
        self._viewer_fov = None
        self._last_view = None
        self._shape_color_backup = None

        wanted = cfg.video.renderer
        if wanted not in ("auto", "gl", "camera", "rtx"):
            raise ValueError(f"unknown renderer {wanted!r}")
        if wanted == "rtx":
            self._init_rtx()
            self.route = "rtx"
        elif wanted in ("auto", "gl"):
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

    # ------------------------------------------------------------------ RTX route
    def _init_rtx(self) -> None:
        import pyglet

        pyglet.options["headless"] = True  # headless ViewerRTX opens no window; this keeps pyglet off X11
        vc = self.cfg.video
        viewer = newton.viewer.ViewerRTX(
            width=self.width,
            height=self.height,
            headless=True,
            fps=vc.fps,
            environment=vc.rtx_environment,
            async_rendering=False,
            render_settings=dict(vc.rtx_render_settings) or None,
        )
        # the field of view is written into the USD camera on the first frame and cannot change afterwards
        viewer.camera.fov = vc.camera_fov_deg
        if vc.rtx_linear_colors and self.model.shape_color is not None:
            # The configured colours are display (sRGB) values. A path tracer reads them as linear albedo,
            # which washes every colour out, so hand it the linear values for as long as this renderer lives.
            colors = self.model.shape_color.numpy()
            self._shape_color_backup = colors.copy()
            linear = np.where(colors <= 0.04045, colors / 12.92, ((colors + 0.055) / 1.055) ** 2.4)
            self.model.shape_color.assign(linear.astype(colors.dtype))
        viewer.set_model(self.model)
        self._viewer = viewer
        self._viewer_fov = float(vc.camera_fov_deg)

    # ------------------------------------------------------------------ viewer routes (GL, RTX)
    def _render_viewer(self, state, eye, target, fov_deg, width, height) -> np.ndarray:
        from PIL import Image

        viewer = self._viewer
        eye = np.asarray(eye, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        d = target - eye
        yaw = math.degrees(math.atan2(d[1], d[0]))
        pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
        aspect, full_aspect = width / height, self.width / self.height
        renders = 1
        if self.route == "gl":
            # narrowest view of the full frame that still contains the requested one
            if aspect < full_aspect:
                viewer.camera.fov = fov_deg
            else:
                viewer.camera.fov = math.degrees(
                    2.0 * math.atan(math.tan(math.radians(0.5 * fov_deg)) * aspect / full_aspect)
                )
            base_fov = viewer.camera.fov
        else:
            # fixed field of view: narrower views are cropped out of the full frame. The path tracer
            # accumulates over time, so a camera cut needs warm-up renders before the image is clean.
            vc = self.cfg.video
            base_fov = self._viewer_fov
            cut = (
                self._last_view is None
                or max(np.linalg.norm(eye - self._last_view[0]), np.linalg.norm(target - self._last_view[1]))
                > vc.rtx_cut_distance
            )
            renders = max(1, int(vc.rtx_warmup_frames if cut else vc.rtx_subframes))
            self._last_view = (eye, target)
        viewer.set_camera(wp.vec3(*[float(v) for v in eye]), pitch, yaw)
        for _ in range(renders):
            viewer.begin_frame(0.0)
            viewer.log_state(state)
            viewer.end_frame()
        frame = viewer.get_frame().numpy()
        # centre-crop to the requested field of view and aspect ratio, then resize
        crop_h = self.height * math.tan(math.radians(0.5 * fov_deg)) / math.tan(math.radians(0.5 * base_fov))
        crop_w = crop_h * aspect
        if crop_h > self.height + 0.5 or crop_w > self.width + 0.5:
            raise ValueError(
                f"the '{self.route}' route cannot render a {fov_deg:.1f} deg, {width}x{height} view "
                f"from its {base_fov:.1f} deg, {self.width}x{self.height} frame"
            )
        crop_h, crop_w = min(self.height, round(crop_h)), min(self.width, round(crop_w))
        y0, x0 = (self.height - crop_h) // 2, (self.width - crop_w) // 2
        frame = np.ascontiguousarray(frame[y0 : y0 + crop_h, x0 : x0 + crop_w])
        if (crop_w, crop_h) == (width, height):
            return frame
        return np.asarray(Image.fromarray(frame).resize((width, height), Image.LANCZOS))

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
        if self.route in ("gl", "rtx"):
            return self._render_viewer(state, eye, target, fov_deg, width, height)
        return self._render_camera(state, eye, target, fov_deg, width, height)

    def close(self) -> None:
        """Release the GL or RTX viewer, if any."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._shape_color_backup is not None:
            self.model.shape_color.assign(self._shape_color_backup)
            self._shape_color_backup = None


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
