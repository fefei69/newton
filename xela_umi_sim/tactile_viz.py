# SPDX-License-Identifier: Apache-2.0
"""Tactile panel images for the demo video.

Top (640 x 400): the 4 x 4 taxel map drawn as seen from the object side of the skin
(sensor +x to the right, +y / cable side up). Cell colour is the normal force on a
fixed scale, the arrow in each cell is the (x, y) shear on its own fixed scale.

Bottom (640 x 320): total normal force and total shear magnitude over time with a
cursor at the current time. The two measures have different ranges, so they get two
stacked plots that share the time axis instead of one plot with two y scales.

All scales are fixed (``cfg.video``); auto-scaling would hide the contrast between phases.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont  # noqa: TID253 (drawing module; Pillow is its whole job)

from .config import Config
from .xela_pad import cell_of_index

# Colours: light chart surface, text inks, one sequential hue (blue) for magnitude and
# two categorical hues that stay distinguishable under colour-vision deficiency.
SURFACE = (255, 255, 255)
TEXT = (25, 25, 25)
TEXT_SECONDARY = (102, 102, 102)
GRID = (226, 228, 232)
NORMAL_COLOUR = (37, 125, 224)  # blue: normal force
SHEAR_COLOUR = (244, 114, 48)  # orange: shear
SHEAR_SATURATED = (176, 62, 12)  # darker orange: arrow clipped at one cell (shear above the fixed scale)
SEQUENTIAL = np.array(
    [
        (238, 245, 253), (204, 227, 253), (182, 213, 248), (157, 200, 247), (132, 185, 243), (106, 171, 241),
        (81, 156, 237), (51, 140, 237), (37, 125, 224), (35, 112, 205), (27, 100, 190), (23, 87, 172),
        (15, 74, 150), (14, 61, 126),
    ],
    dtype=np.float64,
)  # fmt: skip
"""Single-hue ramp, light (near zero) to dark (full scale)."""

SS = 2
"""Supersampling factor: panels are drawn at SS x and downsampled for anti-aliasing."""


def sequential_colour(value: float, vmax: float) -> tuple[int, int, int]:
    """Colour of a magnitude on the fixed ``[0, vmax]`` scale."""
    u = min(max(value / vmax, 0.0), 1.0) * (len(SEQUENTIAL) - 1)
    i = min(int(u), len(SEQUENTIAL) - 2)
    c = SEQUENTIAL[i] + (u - i) * (SEQUENTIAL[i + 1] - SEQUENTIAL[i])
    return tuple(int(round(v)) for v in c)


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=size)


def _arrow(draw: ImageDraw.ImageDraw, start, end, colour, width: int, head: float, outline=None) -> None:
    """Arrow with a triangular head."""
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    d = end - start
    length = float(np.linalg.norm(d))
    if length < 1.0e-6:
        return
    u = d / length
    n = np.array([-u[1], u[0]])
    head = min(head, length)
    neck = end - head * u
    if outline is not None:
        draw.line([tuple(start), tuple(neck)], fill=outline, width=width + 2 * SS)
        draw.polygon(
            [
                tuple(end + SS * u),
                tuple(neck + (0.5 * head + SS) * n - SS * u),
                tuple(neck - (0.5 * head + SS) * n - SS * u),
            ],
            fill=outline,
        )
    draw.line([tuple(start), tuple(neck)], fill=colour, width=width)
    draw.polygon([tuple(end), tuple(neck + 0.5 * head * n), tuple(neck - 0.5 * head * n)], fill=colour)


class TactilePanel:
    """Pre-computes the static parts of the panel and renders one image per video frame.

    Args:
        cfg: Package configuration.
        t: Tactile sample times ``(T,)`` [s].
        forces: Tactile samples ``(T, n_sensors, 16, 3)`` [N], driver order.
        phase_id: Phase index of every tactile sample ``(T,)``.
        scale: Resolution scale of the panel (1.0 gives 640 x 720).
        events: Optional ``(time [s], label)`` pairs marked on the time series, e.g. the tactile stop.
    """

    def __init__(
        self,
        cfg: Config,
        t: np.ndarray,
        forces: np.ndarray,
        phase_id: np.ndarray,
        scale: float = 1.0,
        events: list[tuple[float, str]] | None = None,
        phase_names: tuple[str, ...] | None = None,
    ):
        self.cfg = cfg
        self.events = list(events or [])
        self.phase_names = tuple(phase_names or cfg.demo.phase_names)
        self.vc = cfg.video
        self.t = np.asarray(t, dtype=np.float64)
        self.forces = np.asarray(forces)
        self.phase_id = np.asarray(phase_id)
        self.n_sensors = self.forces.shape[1]
        self.width = round(self.vc.panel_width * scale)
        self.map_height = round(self.vc.map_height * scale)
        self.plot_height = round(self.vc.plot_height * scale)
        self.k = scale * SS  # drawing units per layout pixel
        self.cells = cell_of_index(cfg.taxel_order)

        self.total_normal = self.forces[..., 2].sum(axis=2)
        self.total_shear = np.hypot(self.forces[..., 0].sum(axis=2), self.forces[..., 1].sum(axis=2))
        self.t_end = float(self.t[-1]) if len(self.t) else 1.0
        self._plot_static, self._plot_geom = self._draw_plot_static()
        self._map_static = self._draw_map_static()

    def _px(self, value: float) -> int:
        return round(value * self.k)

    # ------------------------------------------------------------------ taxel map
    def _grid_layout(self) -> tuple[float, list[float], float]:
        """Cell size, x origin of each sensor's grid and y origin, in layout pixels."""
        if self.n_sensors == 1:
            return 74.0, [62.0], 64.0
        return 50.0, [58.0, 58.0 + 4 * 50.0 + 62.0], 92.0

    def _draw_map_static(self) -> Image.Image:
        k = self.k
        img = Image.new("RGB", (self.width * SS, self.map_height * SS), SURFACE)
        draw = ImageDraw.Draw(img)
        cell, x_origins, y0 = self._grid_layout()
        small, tiny = _font(self._px(13)), _font(self._px(12))

        for s, x0 in enumerate(x_origins):
            size = 4 * cell
            if self.n_sensors > 1:
                draw.text((x0 * k, (y0 - 40) * k), f"sensor {s}", fill=TEXT, font=small)
            # sensor axes left of the grid's lower corner, as seen from the object side
            ox, oy = (x0 - 40) * k, (y0 + size) * k
            _arrow(draw, (ox, oy), (ox + 30 * k, oy), TEXT, self._px(2), 9 * k)
            _arrow(draw, (ox, oy), (ox, oy - 46 * k), TEXT, self._px(2), 9 * k)
            draw.text((ox + 16 * k, oy + 13 * k), "+x", fill=TEXT, font=small, anchor="mm")
            draw.text((ox, oy - 56 * k), "+y", fill=TEXT, font=small, anchor="mm")

        # colour bar: normal force, fixed scale
        bar_x = (x_origins[-1] + 4 * cell + 44) * k
        bar_top, bar_h, bar_w = (y0 + 6) * k, 190 * k, 16 * k
        for i in range(int(bar_h)):
            value = (1.0 - i / bar_h) * self.vc.normal_scale
            draw.line(
                [(bar_x, bar_top + i), (bar_x + bar_w, bar_top + i)],
                fill=sequential_colour(value, self.vc.normal_scale),
            )
        draw.rectangle([bar_x, bar_top, bar_x + bar_w, bar_top + bar_h], outline=GRID, width=SS)
        ticks = np.linspace(0.0, self.vc.normal_scale, 4)
        for value in ticks:
            y = bar_top + (1.0 - value / self.vc.normal_scale) * bar_h
            draw.text((bar_x + bar_w + 8 * k, y), f"{value:.3g}", fill=TEXT_SECONDARY, font=tiny, anchor="lm")
        draw.text((bar_x - 4 * k, bar_top - 16 * k), "normal z [N]", fill=TEXT, font=tiny, anchor="lm")
        # shear legend: an arrow one cell long (beside the colour bar, or below the grids when there are two)
        if self.n_sensors == 1:
            lx, ly = bar_x - 4 * k, bar_top + bar_h + 44 * k
            draw.text((lx, ly - 20 * k), f"shear {self.vc.shear_scale:g} N", fill=TEXT, font=tiny, anchor="lm")
            draw.text((lx, ly + 22 * k), "darker: above scale", fill=TEXT_SECONDARY, font=tiny, anchor="lm")
        else:
            lx, ly = x_origins[0] * k, (y0 + 4 * cell + 52) * k
            text = f"shear {self.vc.shear_scale:g} N (darker: above scale)"
            draw.text((lx + (cell + 14) * k, ly), text, fill=TEXT, font=tiny, anchor="lm")
        _arrow(draw, (lx, ly), (lx + cell * k, ly), SHEAR_COLOUR, self._px(3), 10 * k, outline=TEXT)
        return img

    def map_image(self, forces: np.ndarray, phase_name: str, phase_number: int, t: float) -> np.ndarray:
        """Render the taxel map.

        Args:
            forces: One tactile sample ``(n_sensors, 16, 3)`` [N], driver order.
            phase_name: Name of the current phase.
            phase_number: 1-based number of the current phase.
            t: Simulation time [s].

        Returns:
            Image ``(map_height, panel_width, 3)``, uint8 RGB.
        """
        k = self.k
        img = self._map_static.copy()
        draw = ImageDraw.Draw(img)
        cell, x_origins, y0 = self._grid_layout()
        title, index_font, label_font = _font(self._px(19)), _font(self._px(11)), _font(self._px(12))

        n_phases = len(self.phase_names)
        draw.text((18 * k, 22 * k), f"{phase_number}/{n_phases}  {phase_name}", fill=TEXT, font=title, anchor="lm")
        draw.text(((self.vc.panel_width - 18) * k, 22 * k), f"t = {t:5.2f} s", fill=TEXT, font=title, anchor="rm")

        gap = 1.5 * k
        for s, x0 in enumerate(x_origins):
            for index in range(16):
                row, col = self.cells[index]
                # +x to the right, +y up: row 3 (cable side) is drawn at the top
                cx0 = (x0 + col * cell) * k
                cy0 = (y0 + (3 - row) * cell) * k
                fx, fy, fz = (float(v) for v in forces[s, index])
                fill = sequential_colour(fz, self.vc.normal_scale)
                draw.rectangle([cx0 + gap, cy0 + gap, cx0 + cell * k - gap, cy0 + cell * k - gap], fill=fill)
                ink = (255, 255, 255) if sum(fill) < 380 else TEXT_SECONDARY
                draw.text((cx0 + 6 * k, cy0 + 5 * k), str(index), fill=ink, font=index_font)
            for index in range(16):  # arrows on top of all cells
                row, col = self.cells[index]
                fx, fy, _ = (float(v) for v in forces[s, index])
                mag = float(np.hypot(fx, fy))
                if mag < 0.02 * self.vc.shear_scale:
                    continue
                # one cell length is the fixed scale; longer arrows are clipped there and drawn darker
                saturated = mag > self.vc.shear_scale
                length = min(mag / self.vc.shear_scale, 1.0) * cell * k
                centre = np.array([(x0 + (col + 0.5) * cell) * k, (y0 + (3 - row + 0.5) * cell) * k])
                direction = np.array([fx, -fy]) / mag  # image y points down
                colour = SHEAR_SATURATED if saturated else SHEAR_COLOUR
                _arrow(draw, centre, centre + length * direction, colour, self._px(3), 10 * k, outline=TEXT)
            # side labels go on last, on a surface-coloured box, so arrows leaving the grid cannot hide them
            size = 4 * cell
            for text, y in (("cable / wrist side", y0 - 11), ("fingertip side", y0 + size + 12)):
                position = ((x0 + size / 2) * k, y * k)
                box = draw.textbbox(position, text, font=label_font, anchor="mm")
                draw.rectangle([box[0] - 3 * k, box[1] - 2 * k, box[2] + 3 * k, box[3] + 2 * k], fill=SURFACE)
                draw.text(position, text, fill=TEXT_SECONDARY, font=label_font, anchor="mm")
        if self.n_sensors == 1:
            # the sensor's totals as numbers, below the legend
            total = forces[0].astype(np.float64).sum(axis=0)
            lx, right = (x_origins[0] + 4 * cell + 40) * k, (self.vc.panel_width - 18) * k
            value_font = _font(self._px(14))
            for i, (label, value) in enumerate((("sum z", total[2]), ("sum x", total[0]), ("sum y", total[1]))):
                y = (y0 + 4 * cell - 10 + 17 * i) * k
                draw.text((lx, y), label, fill=TEXT_SECONDARY, font=label_font, anchor="lm")
                draw.text((right, y), f"{value:+6.2f} N", fill=TEXT, font=value_font, anchor="rm")
        return np.asarray(img.resize((self.width, self.map_height), Image.LANCZOS))

    # ------------------------------------------------------------------ time series
    def _draw_plot_static(self) -> tuple[Image.Image, dict]:
        k = self.k
        w, h = self.vc.panel_width, self.vc.plot_height
        img = Image.new("RGB", (self.width * SS, self.plot_height * SS), SURFACE)
        draw = ImageDraw.Draw(img)
        label, tiny = _font(self._px(13)), _font(self._px(11))
        left, right = 54.0, w - 18.0
        tops = [34.0, 34.0 + (h - 34.0 - 40.0) / 2.0 + 10.0]
        plot_h = (h - 34.0 - 40.0) / 2.0 - 14.0
        geom = {"left": left, "right": right, "tops": tops, "plot_h": plot_h}

        def x_of(time):
            return (left + (right - left) * np.asarray(time) / self.t_end) * k

        series = (
            ("total normal: sum of z [N]", self.total_normal, self.vc.plot_normal_max, NORMAL_COLOUR),
            ("total shear: magnitude of summed x, y [N]", self.total_shear, self.vc.plot_shear_max, SHEAR_COLOUR),
        )
        # phase boundaries (recessive) with phase numbers
        changes = [0, *(np.flatnonzero(np.diff(self.phase_id)) + 1).tolist()]
        for start in changes:
            x = float(x_of(self.t[start] if start else 0.0))
            draw.line([(x, tops[0] * k), (x, (tops[1] + plot_h) * k)], fill=GRID, width=SS)
            draw.text(
                (x + 3 * k, (tops[0] - 9) * k),
                str(int(self.phase_id[start]) + 1),
                fill=TEXT_SECONDARY,
                font=tiny,
                anchor="lm",
            )
        for (name, values, vmax, colour), top in zip(series, tops, strict=True):
            bottom = top + plot_h
            for frac in (0.0, 0.5, 1.0):
                y = (bottom - frac * plot_h) * k
                draw.line([(left * k, y), (right * k, y)], fill=GRID, width=SS)
                draw.text(((left - 6) * k, y), f"{frac * vmax:g}", fill=TEXT_SECONDARY, font=tiny, anchor="rm")
            draw.text(((left + 6) * k, (top + 9) * k), name, fill=TEXT, font=label, anchor="lm")
            for s in reversed(range(self.n_sensors)):  # sensor 0 last, so it stays on top
                ys = (bottom - np.clip(values[:, s] / vmax, 0.0, 1.0) * plot_h) * k
                points = list(zip(x_of(self.t).tolist(), ys.tolist(), strict=True))
                if len(points) > 1:
                    shade = colour if s == 0 else tuple(int(0.5 * c + 0.5 * 255) for c in colour)
                    draw.line(points, fill=shade, width=self._px(2), joint="curve")
        # events: a dashed line through both plots with its label beside it; labels of events close together
        # in time go on successive lines so they do not overlap
        label_line, last_x = 0, -1.0e9
        for time, text in self.events:
            x = float(x_of(time))
            y, y_end = tops[0] * k, (tops[1] + plot_h) * k
            while y < y_end:
                draw.line([(x, y), (x, min(y + 5 * k, y_end))], fill=TEXT, width=SS)
                y += 9 * k
            label_line = label_line + 1 if x - last_x < 70 * k else 0
            last_x = x
            draw.text((x - 5 * k, (tops[1] + 30 + 14 * label_line) * k), text, fill=TEXT, font=tiny, anchor="rm")
        # time axis
        axis_y = (tops[1] + plot_h + 6) * k
        for tick in np.arange(0.0, self.t_end + 1.0e-9, 2.0 if self.t_end > 6.0 else 1.0):
            draw.text((float(x_of(tick)), axis_y + 8 * k), f"{tick:g}", fill=TEXT_SECONDARY, font=tiny, anchor="mm")
        draw.text((right * k, axis_y + 24 * k), "time [s]", fill=TEXT_SECONDARY, font=tiny, anchor="rm")
        if self.n_sensors > 1:
            legend = "dark line: sensor 0   light line: sensor 1"
            draw.text((left * k, axis_y + 24 * k), legend, fill=TEXT_SECONDARY, font=tiny, anchor="lm")
        return img.resize((self.width, self.plot_height), Image.LANCZOS), geom

    def plot_image(self, t: float, sample: int) -> np.ndarray:
        """Render the time series with the cursor at ``t``.

        Args:
            t: Current simulation time [s].
            sample: Index of the tactile sample shown (-1 before the first sample).

        Returns:
            Image ``(plot_height, panel_width, 3)``, uint8 RGB.
        """
        g = self._plot_geom
        scale = self.k / SS
        img = self._plot_static.copy()
        draw = ImageDraw.Draw(img)
        x = (g["left"] + (g["right"] - g["left"]) * min(t, self.t_end) / self.t_end) * scale
        draw.line(
            [(x, g["tops"][0] * scale), (x, (g["tops"][1] + g["plot_h"]) * scale)],
            fill=TEXT,
            width=max(1, round(scale)),
        )
        if sample >= 0:
            pairs = (
                (self.total_normal, self.vc.plot_normal_max, NORMAL_COLOUR, g["tops"][0]),
                (self.total_shear, self.vc.plot_shear_max, SHEAR_COLOUR, g["tops"][1]),
            )
            r = 4.5 * scale
            for values, vmax, colour, top in pairs:
                y = (top + g["plot_h"] - min(max(float(values[sample, 0]) / vmax, 0.0), 1.0) * g["plot_h"]) * scale
                draw.ellipse([x - r, y - r, x + r, y + r], fill=colour, outline=SURFACE, width=max(1, round(scale)))
        return np.asarray(img)

    # ------------------------------------------------------------------ combined
    def frame(self, sample: int, t: float, phase_id: int) -> np.ndarray:
        """Full tactile panel (map above the time series) for one video frame.

        Args:
            sample: Index of the tactile sample to show (-1 before the first sample: all zeros).
            t: Simulation time of the frame [s].
            phase_id: Index of the phase at that time.

        Returns:
            Image ``(map_height + plot_height, panel_width, 3)``, uint8 RGB.
        """
        forces = self.forces[sample] if sample >= 0 else np.zeros_like(self.forces[0])
        name = self.phase_names[phase_id]
        return np.vstack([self.map_image(forces, name, phase_id + 1, t), self.plot_image(t, sample)])
