"""Place the sector boundaries in the angular gaps between copies and cut the sector."""
import math

import gmsh
import numpy as np

from .kernel import StageError, perpendicular_basis, rotation


def arc_hull(angles_deg):
    """Smallest arc (start, width) in degrees containing every angle, or (None, 360)."""
    ang = np.sort(np.mod(angles_deg, 360.0))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 360.0]]))
    k = int(np.argmax(gaps))
    if gaps[k] <= 0.0:
        return None, 360.0
    return float(ang[(k + 1) % len(ang)]), float(360.0 - gaps[k])


def refine_extreme(part, idx, sign, angle_of):
    """Push one extreme sample further along its face, if the face is curved: a shrinking random
    search over projections onto the face. Planar faces reach their extremes at vertices, which
    are samples already."""
    face = int(part["owner"][idx])
    if gmsh.model.getType(2, face) == "Plane":
        return float(angle_of(part["samples"][idx][None])[0])
    p = part["samples"][idx]
    best = float(angle_of(p[None])[0])
    step = part["spacing"]
    rng = np.random.default_rng(idx)
    reach = 3.0 * part["spacing"]
    for _ in range(60):
        q = p + rng.normal(size=(16, 3)) * step
        proj, _ = gmsh.model.getClosestPoint(2, face, q.ravel().tolist())
        proj = np.asarray(proj, float).reshape(-1, 3)
        ok = part["tree"].query(proj)[0] <= reach if len(proj) == 16 else np.zeros(16, bool)
        if ok.any():
            vals = angle_of(proj[ok])
            k = int(np.argmax(sign * vals))
            if sign * vals[k] > sign * best + 1e-13:
                best, p = float(vals[k]), proj[ok][k]
                continue
        step *= 0.5
        if step < 1e-7:
            break
    return best


def angular_extent(part, G, e1, e2):
    """Smallest arc (start, width) in degrees about the axis that holds the part."""
    s = part["samples"] - G
    ang = np.degrees(np.arctan2(s @ e2, s @ e1))
    lo, width = arc_hull(ang)
    if lo is None:
        return None, 360.0
    rel = (ang - lo) % 360.0

    def angle_of(q):
        d = q - G
        return (np.degrees(np.arctan2(d @ e2, d @ e1)) - lo + 180.0) % 360.0 - 180.0

    hi = refine_extreme(part, int(np.argmax(rel)), +1.0, angle_of)
    start = refine_extreme(part, int(np.argmin(rel)), -1.0, angle_of)
    return lo + min(start, 0.0), max(hi, width) - min(start, 0.0)


def place_boundaries(parts, perm, G, a, n, tol, log=print):
    """Start direction of the sector and the role of every part."""
    period = 360.0 / n
    e1, e2 = perpendicular_basis(a)
    free = [i for i in range(len(parts)) if perm[i] != i]
    hulls = {}
    segments = []
    for i in free:
        s = parts[i]["samples"] - G
        r_min = max(float(np.hypot(s @ e1, s @ e2).min()), 1e-9)
        lo, width = angular_extent(parts[i], G, e1, e2)
        if lo is None or width >= period:
            raise StageError("boundary", f"a repeating part spans {width:.3f} degrees, more than one sector")
        pad = math.degrees(2.5 * tol / r_min)
        hulls[i] = (lo, width)
        start, span = (lo - pad) % period, width + 2 * pad
        while start + span > period:
            segments.append((start, period))
            span -= period - start
            start = 0.0
        segments.append((start, start + span))
    if not segments:
        theta0 = 0.0
    else:
        segments.sort()
        gaps, cur = [], 0.0
        for lo, hi in segments:
            if lo > cur:
                gaps.append((cur, lo))
            cur = max(cur, hi)
        if cur < period:
            gaps.append((cur, period))
        if not gaps:
            raise StageError("boundary", "no angular gap between the copies is wide enough for a sector boundary")
        if len(gaps) >= 2 and gaps[0][0] == 0.0 and gaps[-1][1] == period:
            gaps = [(gaps[-1][0], gaps[0][1] + period)] + gaps[1:-1]
        lo, hi = max(gaps, key=lambda g: g[1] - g[0])
        theta0 = 0.5 * (lo + hi) % period
        log(f"[boundary] widest gap {hi - lo:.4f} deg, boundary at {theta0:.4f} deg")
    t = math.radians(theta0)
    u0 = math.cos(t) * e1 + math.sin(t) * e2
    roles = []
    for i in range(len(parts)):
        if perm[i] == i:
            roles.append("cut")
            continue
        lo, width = hulls[i]
        mid = (lo + 0.5 * width - theta0) % 360.0
        roles.append("kept" if mid < period else "dropped")
    return u0, roles


def make_wedge(G, a, u0, n, r_max, s_min, s_max):
    occ = gmsh.model.occ
    pad = 0.05 * (r_max + (s_max - s_min)) + 1.0
    L = r_max + pad
    base = G + (s_min - pad) * a
    height = (s_max - s_min) + 2.0 * pad
    w = np.cross(a, u0)
    if n == 2:
        poly = [base - L * u0, base + L * u0, base + L * u0 + L * w, base - L * u0 + L * w]
    else:
        period = 2.0 * math.pi / n
        reach = L / math.cos(period / 2.0)
        u1 = rotation(a, period) @ u0
        poly = [base, base + reach * u0, base + reach * u1]
    pts = [occ.addPoint(*map(float, p)) for p in poly]
    lines = [occ.addLine(pts[k], pts[(k + 1) % len(pts)]) for k in range(len(pts))]
    loop = occ.addCurveLoop(lines)
    face = occ.addPlaneSurface([loop])
    ext = occ.extrude([(2, face)], *map(float, height * a))
    vols = [t for d, t in ext if d == 3]
    occ.synchronize()
    if len(vols) != 1:
        raise StageError("cut", "could not build the sector wedge")
    return vols[0]


def remove_orphans():
    keep = set()
    for _, v in gmsh.model.getEntities(3):
        faces = gmsh.model.getBoundary([(3, v)], combined=False, oriented=False)
        keep.update((2, abs(t)) for _, t in faces)
        edges = gmsh.model.getBoundary(faces, combined=False, oriented=False)
        keep.update((1, abs(t)) for _, t in edges)
        points = gmsh.model.getBoundary(edges, combined=False, oriented=False)
        keep.update((0, abs(t)) for _, t in points)
    for dim in (2, 1, 0):
        extra = [(d, t) for d, t in gmsh.model.getEntities(dim) if (d, t) not in keep]
        if extra:
            gmsh.model.occ.remove(extra)
            gmsh.model.occ.synchronize()


def cut_sector(tags, roles, G, a, u0, n, extent):
    occ = gmsh.model.occ
    wedge = make_wedge(G, a, u0, n, *extent)
    for tag, role in zip(tags, roles):
        if role != "cut":
            continue
        try:
            out, _ = occ.intersect([(3, tag)], [(3, wedge)], removeObject=True, removeTool=False)
        except Exception as error:
            raise StageError("cut", f"intersecting a part with the sector failed: {error}")
        if not [t for d, t in out if d == 3]:
            raise StageError("cut", "a part that maps onto itself left nothing inside the sector")
    dropped = [(3, tag) for tag, role in zip(tags, roles) if role == "dropped"]
    occ.remove(dropped + [(3, wedge)], recursive=True)
    occ.synchronize()
    remove_orphans()
