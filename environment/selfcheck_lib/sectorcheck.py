#!/usr/bin/env python3
"""Acceptance checks for one cyclic-sector extraction.

usage: python3 -I sectorcheck.py --out OUTDIR --truth truth.json --config config.json --result result.json

The report is compared with the exact truth. The sector STEP file is read with Gmsh's
OpenCASCADE kernel and classified point by point against the exact geometry of truthgeom
(boxes, cylinders, spheres and tori, minus their holes), cut by the sector that the report
describes. It runs in its own process, so a STEP file that crashes the kernel fails the case
instead of taking the caller down.

Checks: report_ok, order, axis, start_direction, roles, sector_boundaries, step_readable,
sector_geometry, volumes.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from truthgeom import part_sdf, part_surface_points, prim_angular_points, rotation, unit  # noqa: E402

ROLES = ("kept", "cut", "dropped")
CLEAR = 2.0   # each boundary half-plane must clear every copy by more than CLEAR x tolerance
BAND = 3.0    # points closer than BAND x tolerance to a true surface or a boundary are not classified
OFFSETS = (3.3, 4.5, 6.0)   # near-surface points sit this many tolerances inside and outside each surface


class Checks:
    def __init__(self):
        self.items = {}

    def add(self, name, passed, **detail):
        self.items[name] = {"passed": bool(passed), **detail}
        return bool(passed)

    @property
    def passed(self):
        return bool(self.items) and all(v["passed"] for v in self.items.values())


# ----------------------------------------------------------------------------- the report
def finite_vector(value):
    if not isinstance(value, list) or len(value) != 3:
        return None
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
        return None
    v = np.array(value, float)
    return v if np.all(np.isfinite(v)) else None


def read_report(out_dir, config, checks):
    try:
        rep = json.loads((out_dir / "sector.json").read_text())
    except Exception as error:
        checks.add("report_ok", False, error=f"sector.json is missing or not JSON ({type(error).__name__})")
        return None
    if not isinstance(rep, dict) or rep.get("status") != "ok":
        status = rep.get("status") if isinstance(rep, dict) else None
        message = str(rep.get("message", ""))[:300] if isinstance(rep, dict) else ""
        checks.add("report_ok", False, error="status is not \"ok\"", status=status, message=message)
        return None
    problems = []
    order = rep.get("order")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        problems.append("order must be a positive integer")
    names = [p["name"] for p in config["parts"]]
    roles = {}
    entries = rep.get("parts")
    if not isinstance(entries, list):
        problems.append("parts must be a list")
    else:
        for entry in entries:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or entry.get("role") not in ROLES:
                problems.append("every parts entry needs a name and a role of kept, cut or dropped")
                break
            if entry["name"] in roles:
                problems.append(f"part {entry['name']} is listed twice")
                break
            roles[entry["name"]] = entry["role"]
        if not problems and set(roles) != set(names):
            problems.append("parts must list every configured part exactly once")
    axis = start = None
    if not problems and order >= 2:
        ax = rep.get("axis")
        if not isinstance(ax, dict):
            problems.append("axis must be an object with point and direction")
        else:
            point, direction = finite_vector(ax.get("point")), finite_vector(ax.get("direction"))
            if point is None or direction is None or np.linalg.norm(direction) < 1e-12:
                problems.append("axis needs a finite point and a non-zero finite direction")
            else:
                axis = (point, direction)
        start = finite_vector(rep.get("start_direction"))
        if start is None:
            problems.append("start_direction must be three finite numbers")
    if not problems and order == 1 and (rep.get("axis") is not None or rep.get("start_direction") is not None):
        problems.append("for order 1, axis and start_direction must be null")
    if problems:
        checks.add("report_ok", False, error="; ".join(problems))
        return None
    checks.add("report_ok", True)
    return {"order": order, "roles": [roles[n] for n in names], "axis": axis, "start": start}


# ----------------------------------------------------------------------------- the reported sector
class Wedge:
    """Points whose angle about the reported axis, measured from start_direction in the positive
    sense about the axis direction, lies in [0, 360/N] degrees."""

    def __init__(self, point, direction, start, n):
        self.c = np.asarray(point, float)
        self.a = unit(direction)
        u = np.asarray(start, float)
        self.u = unit(u - (u @ self.a) * self.a)
        self.w = np.cross(self.a, self.u)
        self.period = 2.0 * math.pi / n
        self.u1 = rotation(self.a, self.period) @ self.u
        self.w1 = np.cross(self.a, self.u1)

    def angle(self, p):
        d = np.asarray(p, float) - self.c
        return np.mod(np.arctan2(d @ self.w, d @ self.u), 2.0 * math.pi)

    def inside(self, p):
        return self.angle(p) <= self.period

    def near_range(self, p, margin):
        th = self.angle(p)
        return (th <= self.period * (1 + margin)) | (th >= 2.0 * math.pi - self.period * margin)

    @staticmethod
    def _half_plane(d, u, w):
        x, y = d @ u, d @ w
        return np.where(x >= 0.0, np.abs(y), np.hypot(x, y))

    def boundary_distance(self, p):
        d = np.asarray(p, float) - self.c
        return np.minimum(self._half_plane(d, self.u, self.w), self._half_plane(d, self.u1, self.w1))


def axis_error(truth, axis, n, samples):
    """Largest distance between where the rotation by 360/N about the reported axis and about the
    true axis move the points of the assembly."""
    ct = np.asarray(truth["axis"]["point"], float)
    at = unit(truth["axis"]["direction"])
    ca, aa = axis[0], unit(axis[1])
    if aa @ at < 0:
        aa = -aa
    angle = 2.0 * math.pi / n
    moved_true = (samples - ct) @ rotation(at, angle).T + ct
    moved = (samples - ca) @ rotation(aa, angle).T + ca
    return float(np.linalg.norm(moved - moved_true, axis=1).max())


# ----------------------------------------------------------------------------- the STEP file
def kernel_start():
    import gmsh
    try:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    except TypeError:
        gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.Verbosity", 0)
    return gmsh


def read_solids(gmsh, path):
    gmsh.model.add("sector")
    gmsh.model.occ.importShapes(str(path), highestDimOnly=True)
    gmsh.model.occ.synchronize()
    solids = []
    for _, tag in gmsh.model.getEntities(3):
        faces = gmsh.model.getBoundary([(3, tag)], combined=False, oriented=False)
        solids.append({"tag": tag, "bbox": np.array(gmsh.model.occ.getBoundingBox(3, tag), float),
                       "V": abs(gmsh.model.occ.getMass(3, tag)),
                       "A": float(sum(abs(gmsh.model.occ.getMass(2, abs(f))) for _, f in faces))})
    return solids


def classify(gmsh, points, solids):
    owner = np.full(len(points), -1)
    overlap = np.zeros(len(points), bool)
    for k, s in enumerate(solids):
        lo, hi = s["bbox"][:3] - 1e-6, s["bbox"][3:] + 1e-6
        for i in np.where(np.all((points >= lo) & (points <= hi), axis=1))[0]:
            if gmsh.model.isInside(3, s["tag"], points[i].tolist()) > 0:
                if owner[i] >= 0:
                    overlap[i] = True
                owner[i] = k
    return owner, overlap


# ----------------------------------------------------------------------------- sample points
def sdf_normals(part, pts, h=1e-6):
    grad = np.zeros_like(pts)
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        grad[:, k] = (part_sdf(part, pts + e) - part_sdf(part, pts - e)) / (2 * h)
    norm = np.linalg.norm(grad, axis=1, keepdims=True)
    return grad / np.maximum(norm, 1e-12)


def sample_points(truth, roles, wedge, tol, rng):
    lo, hi = np.array(truth["bounds"][0], float), np.array(truth["bounds"][1], float)
    grow = 0.03 * (hi - lo) + 3 * tol
    sets = [rng.uniform(lo - grow, hi + grow, size=(6000, 3))]
    if wedge is not None:
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        s = (corners - wedge.c) @ wedge.a
        radius = 1.05 * float(truth["max_radius_mm"]) + 3 * tol
        m = 12000
        th = rng.uniform(-0.15, 1.15, m) * wedge.period
        r = radius * np.sqrt(rng.uniform(0.0, 1.0, m))
        z = rng.uniform(s.min(), s.max(), m)
        sets.append(wedge.c + np.outer(z, wedge.a) + np.outer(r * np.cos(th), wedge.u)
                    + np.outer(r * np.sin(th), wedge.w))
    for part, role in zip(truth["parts"], roles):
        if role not in ("kept", "cut"):
            continue
        b0, b1 = np.array(part["bounds"][0], float), np.array(part["bounds"][1], float)
        grow = 0.05 * (b1 - b0) + 3 * tol
        if role == "cut":
            q = rng.uniform(b0 - grow, b1 + grow, size=(int(700 / wedge.period * 2 * math.pi) + 700, 3))
            q = q[wedge.near_range(q, 0.15)][:800]
        else:
            q = rng.uniform(b0 - grow, b1 + grow, size=(800, 3))
        sets.append(q)
        sp = part_surface_points(part, 2000, rng)
        if role == "cut":
            sp = sp[wedge.near_range(sp, 0.15)]
        if len(sp) > 1200:
            sp = sp[rng.choice(len(sp), 1200, replace=False)]
        nrm = sdf_normals(part, sp)
        offset = rng.choice(OFFSETS, size=(len(sp), 1)) * tol
        sets.append(sp + offset * nrm)
        sets.append(sp - offset * nrm)
    return np.vstack(sets)


def expected_labels(points, truth, roles, wedge, tol):
    """Index of the part each point must lie in (-1 for empty space) and the points that are too
    close to a true surface or to a sector boundary to be decided."""
    band = BAND * tol
    label = np.full(len(points), -1)
    skip = np.zeros(len(points), bool)
    if wedge is not None:
        inside_w = wedge.inside(points)
        to_boundary = wedge.boundary_distance(points)
    for j, (part, role) in enumerate(zip(truth["parts"], roles)):
        d = part_sdf(part, points)
        skip |= np.abs(d) < band
        inside = d <= -band
        if role == "kept":
            label[inside] = j
        elif role == "cut":
            skip |= inside & (to_boundary < band)
            label[inside & inside_w & (to_boundary >= band)] = j
        elif role == "undecided":
            skip |= inside
    return label, skip


# ----------------------------------------------------------------------------- the case
def evaluate_case(out_dir, truth, config):
    out_dir = Path(out_dir)
    checks = Checks()
    tol = float(truth["tolerance_mm"])
    n_true = int(truth["order"])
    parts = truth["parts"]
    names = [p["name"] for p in parts]
    rep = read_report(out_dir, config, checks)
    if rep is None:
        return checks
    if not checks.add("order", rep["order"] == n_true, reported=rep["order"], expected=n_true):
        return checks
    n = n_true
    rng = np.random.default_rng(20261128)
    wedge = None
    if n >= 2:
        samples = np.vstack([part_surface_points(p, 1500, np.random.default_rng(3 + k)) for k, p in enumerate(parts)])
        err = axis_error(truth, rep["axis"], n, samples)
        checks.add("axis", err <= tol, rotation_mismatch_mm=round(err, 9), limit_mm=tol)
        a = unit(rep["axis"][1])
        u = rep["start"]
        perpendicular = abs(float(u @ a))
        length = float(np.linalg.norm(u))
        ok = abs(length - 1.0) <= 1e-6 and perpendicular <= 1e-6
        checks.add("start_direction", ok, length=round(length, 9), dot_with_axis=round(perpendicular, 9))
        if np.linalg.norm(u - (u @ a) * a) < 1e-9:
            return checks
        wedge = Wedge(rep["axis"][0], rep["axis"][1], u, n)
    else:
        checks.add("axis", True, note="no axis for order 1")
    # roles against the exact orbits
    by_name = {nm: k for k, nm in enumerate(names)}
    wrong = []
    if n == 1:
        wrong = [nm for nm, r in zip(names, rep["roles"]) if r != "kept"]
    else:
        for p, r in zip(parts, rep["roles"]):
            if p["invariant"] and r != "cut":
                wrong.append(f"{p['name']} maps onto itself and must be cut, not {r}")
        for orbit in truth["orbits"]:
            if len(orbit) == 1:
                continue
            kept = [nm for nm in orbit if rep["roles"][by_name[nm]] == "kept"]
            other = [nm for nm in orbit if rep["roles"][by_name[nm]] not in ("kept", "dropped")]
            if len(kept) != 1 or other:
                wrong.append(f"copies {orbit[0]}...: {len(kept)} kept")
    checks.add("roles", not wrong, problems=wrong[:6])
    # where the copies lie relative to the reported sector
    expected = []
    if n == 1:
        expected = ["kept"] * len(parts)
    else:
        bad = []
        for p, r in zip(parts, rep["roles"]):
            if p["invariant"]:
                expected.append("cut")
                continue
            pts = prim_angular_points(p["base"])
            inside = wedge.inside(pts)
            clearance = float(wedge.boundary_distance(pts).min())
            where = "inside" if inside.all() else ("outside" if not inside.any() else "crossing")
            expected.append({"inside": "kept", "outside": "dropped", "crossing": "undecided"}[where])
            if where == "crossing" or clearance <= CLEAR * tol:
                bad.append(f"{p['name']} {where}, clearance {clearance:.6f} mm")
            elif (where == "inside") != (r == "kept"):
                bad.append(f"{p['name']} lies {where} the sector but is reported {r}")
        checks.add("sector_boundaries", not bad, problems=bad[:6], min_clearance_mm=CLEAR * tol)
    # the STEP file
    path = out_dir / "sector.step"
    if not path.is_file():
        checks.add("step_readable", False, error="sector.step is missing")
        return checks
    gmsh = kernel_start()
    try:
        try:
            solids = read_solids(gmsh, path)
        except Exception as error:
            checks.add("step_readable", False, error=f"{type(error).__name__}: {error}"[:300])
            return checks
        if not checks.add("step_readable", bool(solids), solids=len(solids)):
            return checks
        started = time.monotonic()
        points = sample_points(truth, expected, wedge, tol, rng)
        label, skip = expected_labels(points, truth, expected, wedge, tol)
        points, label = points[~skip], label[~skip]
        owner, overlap = classify(gmsh, points, solids)
    finally:
        gmsh.finalize()
    mapped, unmapped = [], []
    for k in range(len(solids)):
        mine = label[owner == k]
        mine = mine[mine >= 0]
        if mine.size == 0:
            mapped.append(-2)
            unmapped.append(k)
        else:
            mapped.append(int(np.bincount(mine).argmax()))
    got = np.where(owner >= 0, np.array(mapped + [-1])[owner], -1)
    mismatch = np.where(got != label)[0]
    per_part = {j: [k for k, m in enumerate(mapped) if m == j] for j in range(len(parts))}
    count_problems = []
    for j, role in enumerate(expected):
        if role == "kept" and len(per_part[j]) != 1:
            count_problems.append(f"{names[j]} has {len(per_part[j])} solids, expected 1")
        if role == "cut" and not per_part[j]:
            count_problems.append(f"{names[j]} has no solid in the sector")
    examples = []
    for i in mismatch[:5]:
        want = names[label[i]] if label[i] >= 0 else "empty space"
        have = names[got[i]] if got[i] >= 0 else ("an unmatched solid" if got[i] == -2 else "empty space")
        examples.append(f"{np.round(points[i], 4).tolist()}: expected {want}, found {have}")
    ok = mismatch.size == 0 and not overlap.any() and not unmapped and not count_problems
    checks.add("sector_geometry", ok, points=int(len(points)), mismatched=int(mismatch.size),
               in_two_solids=int(overlap.sum()), unmatched_solids=len(unmapped),
               problems=count_problems[:6], examples=examples, check_time_s=round(time.monotonic() - started, 1))
    bad = []
    for j, role in enumerate(expected):
        if role not in ("kept", "cut") or not per_part[j]:
            continue
        V = sum(solids[k]["V"] for k in per_part[j])
        A = sum(solids[k]["A"] for k in per_part[j])
        want = parts[j]["volume"] / (n if role == "cut" else 1)
        if abs(V - want) > tol * A:
            bad.append(f"{names[j]}: {V:.6f} mm3, expected {want:.6f} +- {tol * A:.6f}")
    checks.add("volumes", not bad, problems=bad[:6])
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--result", required=True)
    args = ap.parse_args()
    truth = json.loads(Path(args.truth).read_text())
    config = json.loads(Path(args.config).read_text())
    checks = evaluate_case(Path(args.out), truth, config)
    result = {"passed": checks.passed, "checks": checks.items}
    tmp = Path(args.result + ".tmp")
    tmp.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    tmp.replace(args.result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
