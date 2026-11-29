"""Exact geometry for the sector fixtures, independent of any CAD kernel.

A part is a base primitive minus zero or more primitives that lie inside it. Primitives:
  box       center, size [a, b, c], frame (3 rows: the box's local x, y, z axes in world coordinates)
  cylinder  base point, unit axis, radius, height (from the base along the axis)
  sphere    center, radius
  torus     center, unit axis, major_radius, minor_radius
  ring_sector  center (on the axis, bottom), unit axis, ref (direction of angle 0), r_in, r_out,
            height, angle_from and angle_to in degrees (span at most 180)
Keys such as "split" or "seam_deg" only change how a fixture's STEP file is built (face splits,
seam positions), never the geometry, and are ignored here.
Signed distances use the usual closed forms and max(a, -b) for differences, which is exact on
the surface and never overstates the distance elsewhere.
"""
import math

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rotation(axis, angle_rad):
    """Rotation matrix about a unit axis (right-hand rule)."""
    a = unit(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * k + (1 - math.cos(angle_rad)) * (k @ k)


# ----------------------------------------------------------------------------- distances
def prim_sdf(prim, p):
    kind = prim["type"]
    p = np.asarray(p, float)
    if kind == "box":
        c = np.asarray(prim["center"], float)
        frame = np.asarray(prim["frame"], float)
        half = np.asarray(prim["size"], float) / 2
        local = (p - c) @ frame.T
        q = np.abs(local) - half
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)
    if kind == "cylinder":
        b = np.asarray(prim["base"], float)
        a = unit(prim["axis"])
        h, r = float(prim["height"]), float(prim["radius"])
        rel = p - b
        t = rel @ a
        radial = np.linalg.norm(rel - t[..., None] * a, axis=-1)
        d = np.stack([radial - r, np.abs(t - h / 2) - h / 2], axis=-1)
        return np.linalg.norm(np.maximum(d, 0.0), axis=-1) + np.minimum(np.max(d, axis=-1), 0.0)
    if kind == "sphere":
        return np.linalg.norm(p - np.asarray(prim["center"], float), axis=-1) - float(prim["radius"])
    if kind == "torus":
        c = np.asarray(prim["center"], float)
        a = unit(prim["axis"])
        rel = p - c
        t = rel @ a
        radial = np.linalg.norm(rel - t[..., None] * a, axis=-1)
        return np.hypot(radial - float(prim["major_radius"]), t) - float(prim["minor_radius"])
    if kind == "ring_sector":
        c, a, e1, e2 = sector_frame(prim)
        rel = p - c
        z, x, y = rel @ a, rel @ e1, rel @ e2
        r = np.hypot(x, y)
        h = float(prim["height"])
        dr = np.maximum(r - float(prim["r_out"]), float(prim["r_in"]) - r)
        dz = np.abs(z - h / 2) - h / 2
        d_ring = np.hypot(np.maximum(dr, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(dr, dz), 0.0)
        ta, tb = math.radians(prim["angle_from"]), math.radians(prim["angle_to"])
        inside_a = -x * math.sin(ta) + y * math.cos(ta)      # >= 0 on the wedge side of angle_from
        inside_b = x * math.sin(tb) - y * math.cos(tb)       # >= 0 on the wedge side of angle_to
        return np.maximum(d_ring, np.maximum(-inside_a, -inside_b))
    raise ValueError(f"unknown primitive {kind}")


def sector_frame(prim):
    a = unit(prim["axis"])
    ref = np.asarray(prim["ref"], float)
    e1 = unit(ref - (ref @ a) * a)
    return np.asarray(prim["center"], float), a, e1, np.cross(a, e1)


def part_sdf(part, p):
    d = prim_sdf(part["base"], p)
    for hole in part.get("minus", []):
        d = np.maximum(d, -prim_sdf(hole, p))
    return d


# ----------------------------------------------------------------------------- volumes
def prim_volume(prim):
    kind = prim["type"]
    if kind == "box":
        return float(np.prod(prim["size"]))
    if kind == "cylinder":
        return math.pi * prim["radius"] ** 2 * prim["height"]
    if kind == "sphere":
        return 4.0 / 3.0 * math.pi * prim["radius"] ** 3
    if kind == "torus":
        return 2.0 * math.pi ** 2 * prim["major_radius"] * prim["minor_radius"] ** 2
    if kind == "ring_sector":
        span = math.radians(prim["angle_to"] - prim["angle_from"])
        return 0.5 * span * (prim["r_out"] ** 2 - prim["r_in"] ** 2) * prim["height"]
    raise ValueError(kind)


def part_volume(part):
    """Holes declare the volume they remove ('removes'); it defaults to the full hole volume."""
    v = prim_volume(part["base"])
    for hole in part.get("minus", []):
        v -= float(hole.get("removes", prim_volume(hole)))
    return v


# ----------------------------------------------------------------------------- transforms
def transform_prim(prim, R, origin):
    """Rotate a primitive by R about the point `origin`."""
    o = np.asarray(origin, float)
    out = dict(prim)
    if prim["type"] == "box":
        out["center"] = (R @ (np.asarray(prim["center"], float) - o) + o).tolist()
        out["frame"] = (np.asarray(prim["frame"], float) @ R.T).tolist()
    elif prim["type"] == "cylinder":
        out["base"] = (R @ (np.asarray(prim["base"], float) - o) + o).tolist()
        out["axis"] = (R @ unit(prim["axis"])).tolist()
    elif prim["type"] == "sphere":
        out["center"] = (R @ (np.asarray(prim["center"], float) - o) + o).tolist()
    elif prim["type"] == "torus":
        out["center"] = (R @ (np.asarray(prim["center"], float) - o) + o).tolist()
        out["axis"] = (R @ unit(prim["axis"])).tolist()
    elif prim["type"] == "ring_sector":
        out["center"] = (R @ (np.asarray(prim["center"], float) - o) + o).tolist()
        out["axis"] = (R @ unit(prim["axis"])).tolist()
        out["ref"] = (R @ np.asarray(prim["ref"], float)).tolist()
    return out


def transform_part(part, R, origin):
    out = dict(part)
    out["base"] = transform_prim(part["base"], R, origin)
    out["minus"] = [transform_prim(h, R, origin) for h in part.get("minus", [])]
    return out


# ----------------------------------------------------------------------------- surface samples
def prim_surface_points(prim, n=4000, rng=None):
    """Points on the primitive's surface (exact), used for extents and symmetry checks."""
    rng = rng or np.random.default_rng(0)
    kind = prim["type"]
    if kind == "box":
        c = np.asarray(prim["center"], float)
        frame = np.asarray(prim["frame"], float)
        half = np.asarray(prim["size"], float) / 2
        u = rng.uniform(-1, 1, size=(n, 3))
        ax = rng.integers(0, 3, size=n)
        u[np.arange(n), ax] = np.sign(rng.uniform(-1, 1, size=n))
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        local = np.vstack([u, corners]) * half
        return c + local @ frame
    if kind == "cylinder":
        b = np.asarray(prim["base"], float)
        a = unit(prim["axis"])
        e1 = unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
        e2 = np.cross(a, e1)
        r, h = float(prim["radius"]), float(prim["height"])
        th = rng.uniform(0, 2 * math.pi, n)
        part = rng.integers(0, 3, n)
        t = np.where(part == 0, rng.uniform(0, h, n), np.where(part == 1, 0.0, h))
        rr = np.where(part == 0, r, r * np.sqrt(rng.uniform(0, 1, n)))
        rim = np.linspace(0, 2 * math.pi, 2048, endpoint=False)
        pts = b + np.outer(t, a) + np.outer(rr * np.cos(th), e1) + np.outer(rr * np.sin(th), e2)
        rims = [b + np.outer(np.full_like(rim, z), a) + np.outer(r * np.cos(rim), e1) + np.outer(r * np.sin(rim), e2)
                for z in (0.0, h)]
        return np.vstack([pts] + rims)
    if kind == "sphere":
        c = np.asarray(prim["center"], float)
        v = rng.normal(size=(n, 3))
        return c + float(prim["radius"]) * v / np.linalg.norm(v, axis=1, keepdims=True)
    if kind == "torus":
        c = np.asarray(prim["center"], float)
        a = unit(prim["axis"])
        e1 = unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
        e2 = np.cross(a, e1)
        R0, r = float(prim["major_radius"]), float(prim["minor_radius"])
        u = rng.uniform(0, 2 * math.pi, n)
        v = rng.uniform(0, 2 * math.pi, n)
        ring = (R0 + r * np.cos(v))
        return c + np.outer(ring * np.cos(u), e1) + np.outer(ring * np.sin(u), e2) + np.outer(r * np.sin(v), a)
    if kind == "ring_sector":
        c, a, e1, e2 = sector_frame(prim)
        ri, ro, h = float(prim["r_in"]), float(prim["r_out"]), float(prim["height"])
        ta, tb = math.radians(prim["angle_from"]), math.radians(prim["angle_to"])
        m = max(n // 6, 50)
        pieces = []
        for rr in (ri, ro):                                   # inner and outer cylinder patches
            th, z = rng.uniform(ta, tb, m), rng.uniform(0, h, m)
            pieces.append((np.full(m, rr), th, z))
        for zz in (0.0, h):                                   # bottom and top annular sectors
            th = rng.uniform(ta, tb, m)
            rr = np.sqrt(rng.uniform(ri * ri, ro * ro, m))
            pieces.append((rr, th, np.full(m, zz)))
        for tt in (ta, tb):                                   # the two radial end faces
            pieces.append((rng.uniform(ri, ro, m), np.full(m, tt), rng.uniform(0, h, m)))
        corners = [(rr, tt, zz) for rr in (ri, ro) for tt in (ta, tb) for zz in (0.0, h)]
        pieces.append(tuple(np.array(v, float) for v in zip(*corners)))
        rr, th, z = (np.concatenate(v) for v in zip(*pieces))
        return c + np.outer(z, a) + np.outer(rr * np.cos(th), e1) + np.outer(rr * np.sin(th), e2)
    raise ValueError(kind)


def part_surface_points(part, n=4000, rng=None):
    """Points on the part's boundary: the base surface outside the holes plus hole surfaces inside the base."""
    rng = rng or np.random.default_rng(0)
    pts = [prim_surface_points(part["base"], n, rng)]
    for h in part.get("minus", []):
        pts.append(prim_surface_points(h, max(n // 4, 500), rng))
    p = np.vstack(pts)
    d = part_sdf(part, p)
    return p[np.abs(d) <= 1e-9 * max(1.0, float(np.abs(p).max()))]


# ----------------------------------------------------------------------------- angles about an axis
def axis_frame(axis_point, axis_dir, ref=None):
    a = unit(axis_dir)
    if ref is None:
        ref = [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]
    e1 = unit(np.asarray(ref, float) - np.dot(ref, a) * a)
    e2 = np.cross(a, e1)
    return np.asarray(axis_point, float), a, e1, e2


def angles_deg(points, frame):
    c, a, e1, e2 = frame
    d = np.asarray(points, float) - c
    return np.degrees(np.arctan2(d @ e2, d @ e1))


def angular_interval(points, frame):
    """Smallest closed interval [lo, hi] (degrees, lo in [0, 360)) containing all point angles.
    Returns None when the points surround the axis (no gap)."""
    ang = np.sort(np.mod(angles_deg(points, frame), 360.0))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    k = int(np.argmax(gaps))
    if gaps[k] < 1e-9:
        return None
    lo = ang[(k + 1) % len(ang)]
    span = 360.0 - gaps[k]
    return float(lo), float(lo + span)


def prim_angular_points(prim):
    """Points whose angular hull equals the primitive's angular hull about any axis not crossing it."""
    kind = prim["type"]
    if kind == "box":
        c = np.asarray(prim["center"], float)
        frame = np.asarray(prim["frame"], float)
        half = np.asarray(prim["size"], float) / 2
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half
        return c + corners @ frame
    if kind == "cylinder":
        b = np.asarray(prim["base"], float)
        a = unit(prim["axis"])
        e1 = unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]))
        e2 = np.cross(a, e1)
        r, h = float(prim["radius"]), float(prim["height"])
        th = np.linspace(0, 2 * math.pi, 200000, endpoint=False)
        ring = np.outer(r * np.cos(th), e1) + np.outer(r * np.sin(th), e2)
        return np.vstack([b + ring, b + h * a + ring])
    if kind in ("sphere", "torus"):
        return prim_surface_points(prim, 400000, np.random.default_rng(1))
    if kind == "ring_sector":
        c, a, e1, e2 = sector_frame(prim)
        ri, ro, h = float(prim["r_in"]), float(prim["r_out"]), float(prim["height"])
        th = np.linspace(math.radians(prim["angle_from"]), math.radians(prim["angle_to"]), 4001)
        pts = [c + zz * a + np.outer(rr * np.cos(th), e1) + np.outer(rr * np.sin(th), e2)
               for rr in (ri, ro) for zz in (0.0, h)]
        return np.vstack(pts)
    raise ValueError(kind)


def part_angular_interval(part, frame):
    return angular_interval(prim_angular_points(part["base"]), frame)
