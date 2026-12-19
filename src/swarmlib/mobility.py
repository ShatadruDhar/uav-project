"""Mobility models (Phase 1): Random Waypoint, pheromone swarm search,
and stationary hover for high-altitude relays.

All models work with disk-centred coordinates: node positions lie in
[-r, +r] × [-r, +r] where r = zone_radius_km × 1000 m.
"""
from __future__ import annotations

import numpy as np


class MobilityModel:
    def __init__(self, rng: np.random.Generator, area_m: float):
        self.rng  = rng
        self.area = area_m             # = 2 * zone_radius_m (bounding box side)

    def step(self, pos: np.ndarray, vel: np.ndarray, dt: float
             ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class RandomWaypoint(MobilityModel):
    """Classic RWP — targets are uniform inside the disk bounding square."""

    def __init__(self, rng, area_m: float, speed_range, pause_s: float):
        super().__init__(rng, area_m)
        self.speed_range = speed_range
        self.pause       = pause_s
        self._wait       = 0.0
        self._target     = self._new_target()

    def _new_target(self) -> np.ndarray:
        h = self.area / 2.0
        return np.array([self.rng.uniform(-h, h), self.rng.uniform(-h, h)])

    def step(self, pos, vel, dt):
        if self._wait > 0:
            self._wait -= dt
            return pos, np.zeros(2)
        d    = self._target - pos
        dist = np.linalg.norm(d)
        if dist < 5.0:
            self._target = self._new_target()
            self._wait   = self.pause
            return pos, np.zeros(2)
        speed   = self.rng.uniform(*self.speed_range)
        new_vel = d / dist * speed
        return pos + new_vel * dt, new_vel


class PheromoneSearch(MobilityModel):
    """Stigmergic swarm coverage: bias toward the least-recently-visited
    grid cell, depositing pheromone as the UAV flies.

    Grid is centred at the origin to match disk-centred node positions.
    """

    def __init__(self, rng, area_m: float, speed_range, grid: int, evap: float):
        super().__init__(rng, area_m)
        self.speed_range = speed_range
        self.g    = grid
        self.evap = evap
        self.ph   = np.zeros((grid, grid))
        self._half = area_m / 2.0
        self._cs   = area_m / grid
        self._target = self._new_target()

    def _cell(self, pos: np.ndarray) -> tuple:
        cx = int(np.clip((pos[0] + self._half) / self._cs, 0, self.g - 1))
        cy = int(np.clip((pos[1] + self._half) / self._cs, 0, self.g - 1))
        return cx, cy

    def _cell_centre(self, cx: int, cy: int) -> np.ndarray:
        x = cx * self._cs + self._cs / 2.0 - self._half
        y = cy * self._cs + self._cs / 2.0 - self._half
        return np.array([x, y])

    def _new_target(self) -> np.ndarray:
        flat = self.ph.flatten()
        k    = max(1, int(0.05 * flat.size))
        idx  = np.argpartition(flat, k - 1)[:k]
        cell = int(self.rng.choice(idx))
        cx, cy = divmod(cell, self.g)
        return self._cell_centre(cx, cy)

    def _deposit(self, pos: np.ndarray):
        cx, cy = self._cell(pos)
        self.ph[cx, cy] += 1.0

    def step(self, pos, vel, dt):
        self.ph *= self.evap
        self._deposit(pos)
        d = self._target - pos
        if np.linalg.norm(d) < 8.0:
            self._target = self._new_target()
            d = self._target - pos
        dist    = max(np.linalg.norm(d), 1e-6)
        speed   = self.rng.uniform(*self.speed_range)
        new_vel = d / dist * speed
        return pos + new_vel * dt, new_vel


class Hover(MobilityModel):
    """Stationary high-altitude relay / HAP node."""

    def step(self, pos, vel, dt):
        return pos.copy(), np.zeros(2)
