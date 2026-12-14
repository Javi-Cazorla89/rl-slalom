"""Planar downhill control with finite gates. Distances are in metres, time in seconds."""
from math import cos, sin, hypot, radians, sqrt, copysign

import numpy as np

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
