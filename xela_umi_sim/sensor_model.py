# SPDX-License-Identifier: Apache-2.0
"""Optional sensor realism layer (off by default, ``cfg.sensor.realism``).

The contact solver gives every taxel an independent, noise-free force. A real
magnet-based skin does not: neighbouring taxels see part of each other's field,
every taxel has its own gain and offset, and the reading is noisy. This layer
adds those three effects with placeholder magnitudes from ``config.py``; fit
them to real XELA logs before trusting them.
"""

from __future__ import annotations

import numpy as np

from .config import Config

GRID = 4


class SensorModel:
    """Neighbour crosstalk, per-taxel gain/offset and Gaussian noise.

    All random draws come from one generator seeded with ``cfg.demo.seed``, so
    a run is repeatable.
    """

    def __init__(self, cfg: Config):
        sc = cfg.sensor
        self.rng = np.random.default_rng(cfg.demo.seed)
        self.crosstalk = float(sc.crosstalk)
        self.noise_std = float(sc.noise_std)
        n = sc.n_sensors
        self.gain = 1.0 + sc.gain_std * self.rng.standard_normal((n, GRID, GRID, 3))
        self.offset = sc.offset_std * self.rng.standard_normal((n, GRID, GRID, 3))

    def apply(self, grid: np.ndarray, sensor: int) -> np.ndarray:
        """Apply the layer to one sensor.

        Args:
            grid: Ideal readings ``(4, 4, 3)`` in sim-grid order ``[row, col, axis]`` [N].
            sensor: Sensor index (selects the per-taxel gain and offset).

        Returns:
            Distorted readings with the same shape [N].
        """
        out = grid.copy()
        if self.crosstalk > 0.0:
            leak = np.zeros_like(grid)
            leak[1:] += grid[:-1]
            leak[:-1] += grid[1:]
            leak[:, 1:] += grid[:, :-1]
            leak[:, :-1] += grid[:, 1:]
            out = out + self.crosstalk * leak
        out = self.gain[sensor] * out + self.offset[sensor]
        if self.noise_std > 0.0:
            out = out + self.noise_std * self.rng.standard_normal(out.shape)
        return out
