"""Mobility models (Phase 1): Random Waypoint, pheromone swarm search,
and stationary hover for high-altitude relays.
"""
from __future__ import annotations

import numpy as np


class MobilityModel:
    def __init__(self, rng: np.random.Generator, area_m: float):
        self.rng = rng
        self.area = area_m

    def step(self, pos: np.ndarray, vel: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class RandomWaypoint(MobilityModel):
    """Classic RWP used for generic scouting UAVs."""

    def __init__(self, rng, area_m, speed_range, pause_s):
        super().__init__(rng, area_m)
        self.speed_range = speed_range
        self.pause = pause_s
        self._wait = 0.0
        self._target = self._new_target()

    def _new_target(self):
        return np.array([self.rng.uniform(0, self.area), self.rng.uniform(0, self.area)])

    def step(self, pos, vel, dt):
        if self._wait > 0:
            self._wait -= dt
            return pos, np.zeros(2)
        d = self._target - pos
        dist = np.linalg.norm(d)
        if dist < 5.0:
            self._target = self._new_target()
            self._wait = self.pause
            return pos, np.zeros(2)
        speed = self.rng.uniform(*self.speed_range)
        new_vel = d / dist * speed
        return pos + new_vel * dt, new_vel


class PheromoneSearch(MobilityModel):
    """Stigmergic swarm coverage: UAVs bias movement toward the least
    recently visited grid cell, depositing 'pheromone' as they fly.
    """

    def __init__(self, rng, area_m, speed_range, grid: int, evap: float):
        super().__init__(rng, area_m)
        self.speed_range = speed_range
        self.g = grid
        self.evap = evap
        self.ph = np.zeros((grid, grid))
        self._target = self._new_target()

    def _new_target(self):
        # pick among the 5% least-visited cells (stigmergic exploration)
        flat = self.ph.flatten()
        k = max(1, int(0.05 * flat.size))
        idx = np.argpartition(flat, k - 1)[:k]
        cell = self.rng.choice(idx)
        cx, cy = divmod(int(cell), self.g)
        cs = self.area / self.g
        return np.array([cx * cs + cs / 2, cy * cs + cs / 2])

    def _deposit(self, pos):
        cs = self.area / self.g
        cx = min(self.g - 1, int(pos[0] / cs))
        cy = min(self.g - 1, int(pos[1] / cs))
        self.ph[cx, cy] += 1.0

    def step(self, pos, vel, dt):
        self.ph *= self.evap
        self._deposit(pos)
        d = self._target - pos
        if np.linalg.norm(d) < 8.0:
            self._target = self._new_target()
            d = self._target - pos
        dist = max(np.linalg.norm(d), 1e-6)
        speed = self.rng.uniform(*self.speed_range)
        new_vel = d / dist * speed
        return pos + new_vel * dt, new_vel


class Hover(MobilityModel):
    """Stationary high-altitude relay / HAP node."""

    def step(self, pos, vel, dt):
        return pos.copy(), np.zeros(2)
