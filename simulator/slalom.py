"""Planar downhill control with finite gates. Distances are in metres, time in seconds."""
from math import cos, sin, hypot, radians, sqrt, copysign

import gymnasium as gym
import numpy as np
from gymnasium import spaces

DT, SUBSTEPS = 0.1, 10
ANGLE, FRICTION, DRAG = 18., 0.04, 0.0055       # synthetic slope in degrees, sliding coefficient, drag per metre
GRIP, RADIUS, BRAKE = 13., 7., 6.                # acceleration limit, minimum radius, maximum braking
GATES, LIMIT, EDGE = 10, 300, 22.                # gates, decisions, half-width of the course
VIEWS = ("P1", "Pbit", "P2", "P3")
GRAVITY = 9.81 * sin(radians(ANGLE))
SLIDE = 9.81 * FRICTION * cos(radians(ANGLE))


def course(seed, bank="standard"):
    """Gate centres and half widths, with independent variation in spacing and turn direction."""
    rng = np.random.default_rng(seed)
    x, y = 0., 0.
    side = rng.choice([-1, 1])
    gates = []
    for i in range(GATES):
        if i and rng.random() < (0.50 if bank == "rhythm" else 0.78):
            side *= -1
        if abs(x + side * 6) > 12:
            side *= -1
        distance = rng.uniform(19, 24)
        if bank == "rhythm" and i and i % 3 != 0:
            distance = rng.uniform(12, 17)
        x += side * rng.uniform(2.5, 5.8) * (0.65 if i == 0 else 1)
        y += distance
        gates.append((float(x), float(y), float(rng.uniform(1.8, 2.3))))
    return gates


def probes(seed):
    """Three short continuations with identical entry geometry, varying side or distance."""
    rng = np.random.default_rng(seed)
    x = float(rng.uniform(-2, 2))
    side = 1 if seed % 2 else -1
    dx = side * float(rng.uniform(4.5, 6.5))
    return [[(x, 20., 2.4), (x + a, 20 + b, 2.3)] for a, b in [(dx, 15), (-dx, 15), (dx, 23)]]


def advance(state, steer, brake, h, grip=GRIP, gravity=GRAVITY, slide=SLIDE, drag=DRAG):
    """A gravity kick on either side of a speed loss and a rotation that preserves speed."""
    x, y, vx, vy = state
    u, v = vx, vy + 0.5 * gravity * h
    speed = hypot(u, v)
    if speed:
        decel = min(grip, BRAKE * brake)
        turn = min(speed / RADIUS, sqrt(max(0., grip * grip - decel * decel)) / speed)
        a = h * steer * turn
        c, s = cos(a), sin(a)
        k = max(0., speed - h * (slide + drag * speed * speed + decel)) / speed
        u, v = k * (c * u + s * v), k * (c * v - s * u)
    v += 0.5 * gravity * h
    return x + h * (vx + u) / 2, y + h * (vy + v) / 2, u, v


def crossing(a, b, gate):
    """Fraction of a physics step at the gate and signed distance from the centre."""
    x, y, _ = gate
    t = (y - a[1]) / (b[1] - a[1])
    return t, a[0] + t * (b[0] - a[0]) - x


class Slalom(gym.Env):
    """A downhill race with an identical observation layout for all four preview policies."""
    def __init__(self, view="P1", stream=0, substeps=SUBSTEPS):
        self.view, self.stream, self.substeps = view, stream, substeps
        self.episode = 0
        self.action_space = spaces.Box(-1., 1., (2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (18,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opt = options or {}
        if seed is None:
            seed = 10000000 + 1000000 * self.stream + self.episode
            self.episode += 1
        self.course_seed = seed
        self.gates = opt.get("gates") or course(seed, opt.get("bank", "standard"))
        self.grip = opt.get("grip", GRIP)
        self.flip = opt.get("flip", False)
        self.state = (0., 0., 0., opt.get("speed", 14.))
        self.i, self.steps, self.time = 0, 0, 0.
        return self.observe(), {}

    def observe(self):
        x, y, vx, vy = self.state
        obs = np.zeros(18, dtype=np.float32)
        obs[:6] = vx / 8, vy / 16, x / EDGE, self.steps / LIMIT, self.i / GATES, (len(self.gates) - self.i) / GATES
        if self.i == len(self.gates):
            return obs
        a, b, w = self.gates[self.i]
        # The ballistic miss and time to the current gate depend solely on visible state.
        t = (b - y) / max(vy, 3.)
        obs[6:11] = (a - x) / 6, (b - y) / 20, w / 2.4, (a - x - vx * t) / 5, t / 2
        if self.i + 1 < len(self.gates) and self.view != "P1":
            c, d, z = self.gates[self.i + 1]
            obs[11] = copysign(1., c - a) * (-1 if self.flip and self.i == 0 else 1)
            if self.view in ("P2", "P3"):
                obs[12:15] = (c - a) / 6, (d - b) / 20, z / 2.4
                if self.view == "P3" and self.i + 2 < len(self.gates):
                    e, f, r = self.gates[self.i + 2]
                    obs[15:] = (e - c) / 6, (f - d) / 20, r / 2.4
        return obs

    def step(self, action):
        steer = min(1., max(-1., float(action[0])))
        brake = min(1., max(0., (float(action[1]) + 1) / 2))
        h = DT / self.substeps
        gate = self.gates[self.i]
        start_y = self.state[1]
        reason, miss = "", None
        self.steps += 1
        for j in range(self.substeps):
            a = self.state
            b = advance(a, steer, brake, h, self.grip)
            self.state = b
            if abs(b[0]) > EDGE or b[3] <= 0.:
                reason = "boundary"
                break
            if b[1] >= gate[1]:
                part, miss = crossing(a, b, gate)
                if abs(miss) > gate[2]:
                    reason = "miss"
                else:
                    self.i += 1
                    if self.i == len(self.gates):
                        reason = "finish"
                    else:
                        gate = self.gates[self.i]
                if reason:
                    self.state = tuple(u + part * (v - u) for u, v in zip(a, b))
                    break
        self.time = self.steps * DT
        if reason:
            self.time = (self.steps - 1) * DT + (j + (part if miss is not None else 1)) * h
        elif self.steps == LIMIT:
            reason = "deadline"
        # Dense progress and crossing accuracy give credit before a whole course is learnt.
        reward = 0.12 * (self.state[1] - start_y) - 0.06
        if miss is not None:
            reward += 2.0 - 0.35 * abs(miss) if reason != "miss" else -min(abs(miss), 8.)
        if reason:
            reward += 10. if reason == "finish" else -20.
        info = dict(reason=reason, passed=self.i, seconds=self.time, miss=miss)
        return self.observe(), reward, bool(reason), False, info


def pursuit(env, preview=False, pace=12.):
    """Aim for the gate centre, optionally allowing for the next turn on approach."""
    x, y, vx, vy = env.state
    a, b, w = env.gates[env.i]
    t = max(0.35, (b - y) / max(vy, 3.))
    exit_v = 0.
    if preview and env.i + 1 < len(env.gates):
        c, d, _ = env.gates[env.i + 1]
        exit_v = (c - a) * vy / (d - b)
        a += 0.20 * (c - a)
    accel = 3. * (a - x - vx * t) / (t * t) - (exit_v - vx) / t
    brake = min(1., max(0., (GRAVITY - SLIDE - DRAG * vy * vy + 2 * (vy - pace)) / BRAKE))
    return np.array([min(1., max(-1., accel / env.grip)), 2 * brake - 1], dtype=np.float32)
