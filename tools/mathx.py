"""Small pure-Python vector and 4x4 matrix helpers (row-major lists, column vectors)."""
from __future__ import annotations

import math
from typing import List, Sequence

Vec = List[float]
Mat = List[List[float]]


def identity() -> Mat:
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mul(a: Mat, b: Mat) -> Mat:
    return [[a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j]
             for j in range(4)] for i in range(4)]


def transpose(a: Mat) -> Mat:
    return [[a[j][i] for j in range(4)] for i in range(4)]


def apply(m: Mat, p: Sequence[float]) -> Vec:
    x, y, z = p
    return [m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
            m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
            m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]]


def apply_dir(m: Mat, d: Sequence[float]) -> Vec:
    x, y, z = d
    return [m[0][0] * x + m[0][1] * y + m[0][2] * z,
            m[1][0] * x + m[1][1] * y + m[1][2] * z,
            m[2][0] * x + m[2][1] * y + m[2][2] * z]


def rigid_inverse(m: Mat) -> Mat:
    """Inverse of a rotation + translation matrix."""
    r = [[m[j][i] for j in range(3)] for i in range(3)]
    t = [-(r[i][0] * m[0][3] + r[i][1] * m[1][3] + r[i][2] * m[2][3]) for i in range(3)]
    return [r[0] + [t[0]], r[1] + [t[1]], r[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]]


def inverse(m: Mat) -> Mat:
    """General 4x4 inverse (Gauss-Jordan)."""
    a = [list(row) + [1.0 if i == j else 0.0 for j in range(4)] for i, row in enumerate(m)]
    for c in range(4):
        p = max(range(c, 4), key=lambda r: abs(a[r][c]))
        a[c], a[p] = a[p], a[c]
        d = a[c][c]
        if abs(d) < 1e-12:
            raise ValueError("singular matrix")
        a[c] = [v / d for v in a[c]]
        for r in range(4):
            if r != c and a[r][c]:
                f = a[r][c]
                a[r] = [v - f * w for v, w in zip(a[r], a[c])]
    return [row[4:] for row in a]


def sub(a, b) -> Vec:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def add(a, b) -> Vec:
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def scale(a, s: float) -> Vec:
    return [a[0] * s, a[1] * s, a[2] * s]


def dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b) -> Vec:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def length(a) -> float:
    return math.sqrt(dot(a, a))


def normalize(a) -> Vec:
    n = length(a)
    return [a[0] / n, a[1] / n, a[2] / n] if n > 1e-12 else [0.0, 0.0, 0.0]


def rotation_between(a, b) -> Mat:
    """The smallest rotation taking direction *a* to direction *b* (4x4)."""
    a, b = normalize(a), normalize(b)
    v = cross(a, b)
    c = dot(a, b)
    if c < -0.999999:                                  # opposite: turn about any perpendicular
        axis = normalize(cross(a, [1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else cross(a, [0.0, 1.0, 0.0]))
        return axis_angle(axis, math.pi)
    k = 1.0 / (1.0 + c)
    return [[v[0] * v[0] * k + c, v[0] * v[1] * k - v[2], v[0] * v[2] * k + v[1], 0.0],
            [v[1] * v[0] * k + v[2], v[1] * v[1] * k + c, v[1] * v[2] * k - v[0], 0.0],
            [v[2] * v[0] * k - v[1], v[2] * v[1] * k + v[0], v[2] * v[2] * k + c, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def axis_angle(axis, angle: float) -> Mat:
    x, y, z = normalize(axis)
    c, s = math.cos(angle), math.sin(angle)
    t = 1 - c
    return [[t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def euler_xyz(r: Sequence[float]) -> Mat:
    """The game's node rotation: Rz @ Ry @ Rx of Euler angles (x, y, z)."""
    cx, sx = math.cos(r[0]), math.sin(r[0])
    cy, sy = math.cos(r[1]), math.sin(r[1])
    cz, sz = math.cos(r[2]), math.sin(r[2])
    rx = [[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]]
    ry = [[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]]
    rz = [[cz, -sz, 0, 0], [sz, cz, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    return mul(rz, mul(ry, rx))


def trs(t, r, s) -> Mat:
    m = euler_xyz(r)
    for i in range(3):
        for j in range(3):
            m[i][j] *= s[j]
        m[i][3] = t[i]
    return m
