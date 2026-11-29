"""Build the sector fixtures: STEP assembly, configuration and exact truth for every case.

usage: python3 generate_fixtures.py OUT_DIR [case ...]
The symmetry order, orbits and angular extents in truth.json come from the exact geometry
(signed distances of the primitives), never from a CAD kernel. Gmsh is used only to write the
STEP file and to confirm that the file re-imports as the intended solids.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import case_specs  # noqa: E402
from truthgeom import (angular_interval, axis_frame, part_angular_interval, part_sdf,  # noqa: E402
                       part_surface_points, part_volume, rotation, unit)

MAX_ORDER = 360


# ----------------------------------------------------------------------------- exact symmetry
def rotation_permutation(parts, samples, centre, axis, angle, tol):
    """Permutation sigma with R(part i) = part sigma[i] within tol both ways, or None."""
    R = rotation(axis, angle)
    cents = np.array([s.mean(axis=0) for s in samples])
    sigma = []
    for i in range(len(parts)):
        q = (samples[i] - centre) @ R.T + centre
        qc = (cents[i] - centre) @ R.T + centre
        order = np.argsort(np.linalg.norm(cents - qc, axis=1))[:4]
        hit = None
        for j in order:
            if np.max(np.abs(part_sdf(parts[j], q))) > tol:
                continue
            back = (samples[j] - centre) @ R + centre
            if np.max(np.abs(part_sdf(parts[i], back))) <= tol:
                hit = int(j)
                break
        if hit is None:
            return None
        sigma.append(hit)
    return sigma if len(set(sigma)) == len(parts) else None


def rotation_deviation(parts, samples, centre, axis, angle, sigma):
    """Largest two-way surface deviation between every part and its partner under the rotation."""
    R = rotation(axis, angle)
    worst, where = 0.0, None
    for i, j in enumerate(sigma):
        fwd = np.max(np.abs(part_sdf(parts[j], (samples[i] - centre) @ R.T + centre)))
        back = np.max(np.abs(part_sdf(parts[i], (samples[j] - centre) @ R + centre)))
        if max(fwd, back) > worst:
            worst, where = float(max(fwd, back)), (parts[i]["name"], parts[j]["name"])
    return worst, where


def best_axis_deviation(parts, samples, centre, axis, angle, perm, scale, tol):
    """Smallest largest deviation over axes near the given one (direction and position free), for
    a fixed pairing of the parts. A deviation that stays above the tolerance here cannot be
    brought within it by any nearby axis."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(3)
    sub = [s[rng.choice(len(s), min(len(s), 500), replace=False)] for s in samples]
    a0 = unit(axis)
    e1 = unit(np.cross(a0, [1.0, 0, 0] if abs(a0[0]) < 0.9 else [0, 1.0, 0]))
    e2 = np.cross(a0, e1)

    def frame(x):
        a = unit(a0 + x[0] * e1 + x[1] * e2)
        return np.asarray(centre, float) + x[2] * e1 + x[3] * e2, a

    def objective(x):
        c, a = frame(x)
        return rotation_deviation(parts, sub, c, a, angle, perm)[0]

    best = None
    for start in [np.zeros(4)] + [rng.normal(size=4) * [tol / scale, tol / scale, tol, tol] for _ in range(5)]:
        simplex = [start] + [start + d for d in np.diag([tol / scale, tol / scale, tol, tol]) * 3]
        res = minimize(objective, start, method="Nelder-Mead",
                       options={"initial_simplex": np.array(simplex), "xatol": 1e-9, "fatol": 1e-9, "maxiter": 600})
        if best is None or res.fun < best.fun:
            best = res
    c, a = frame(best.x)
    return rotation_deviation(parts, samples, c, a, angle, perm)[0]


def nearest_assignment(samples, centre, axis, angle):
    R = rotation(axis, angle)
    cents = np.array([s.mean(axis=0) for s in samples])
    images = (cents - centre) @ R.T + centre
    return [int(np.argmin(np.linalg.norm(cents - q, axis=1))) for q in images]


def derive(spec):
    parts, tol = spec["parts"], spec["tol"]
    centre = np.asarray(spec["origin"], float)
    axis = unit(spec["axis"])
    samples = [part_surface_points(p, 3000, np.random.default_rng(7 + k)) for k, p in enumerate(parts)]
    order, sigma = 1, list(range(len(parts)))
    for n in range(MAX_ORDER, 1, -1):
        s = rotation_permutation(parts, samples, centre, axis, 2 * math.pi / n, tol)
        if s is not None:
            order, sigma = n, s
            break
    # orbits under the generating rotation
    seen, orbits = set(), []
    for i in range(len(parts)):
        if i in seen:
            continue
        cyc, j = [], i
        while j not in seen:
            seen.add(j)
            cyc.append(j)
            j = sigma[j]
        orbits.append(cyc)
    return order, sigma, orbits, samples


def unique_axis_check(spec, samples, G, inertia):
    """No axis other than the declared one may reach the declared order (or any order above 1 for
    an assembly without symmetry). Every symmetry axis passes through the centroid and is a
    principal axis of the exact (kernel) inertia, so it is enough to test the principal axes and,
    where two principal moments coincide, every direction in their plane. For a declared order of
    3 or more, a second axis of that order would need a polyhedral group, which assemblies built
    about one axis cannot have, so only the principal axes are tested there."""
    tol, order = spec["tol"], spec["order"]
    axis = unit(spec["axis"])
    w, v = np.linalg.eigh(inertia)
    dirs = [v[:, k] for k in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            if order <= 2 and abs(w[i] - w[j]) <= 1e-9 * w.max():
                dirs += [math.cos(t) * v[:, i] + math.sin(t) * v[:, j] for t in np.radians(np.arange(0.0, 180.0, 0.05))]
    closest = None
    for a in dirs:
        if abs(abs(a @ axis) - 1.0) < 1e-9:
            continue
        for n in range(max(order, 2), 13):
            perm = nearest_assignment(samples, G, a, 2 * math.pi / n)
            if len(set(perm)) < len(perm):
                continue
            dev, where = rotation_deviation(spec["parts"], samples, G, a, 2 * math.pi / n, perm)
            if dev < 50 * tol:      # a near symmetry: let the axis move to its best position first
                scale = float(np.max([np.linalg.norm(s - G, axis=1).max() for s in samples]))
                dev = min(dev, best_axis_deviation(spec["parts"], samples, G, a, 2 * math.pi / n, perm, scale, tol))
            if dev < 1.3 * tol:
                raise SystemExit(f"{spec['name']}: another axis comes within {dev / tol:.2f} x tolerance of "
                                 f"order {n} (declared {order})")
            if closest is None or dev < closest[0]:
                closest = (dev, n)
    spec["_other_axes"] = closest
    return (w / w.max()).round(6).tolist()


def folded_gaps(intervals, period):
    """Gaps (start, end) in [0, period) not covered by the folded intervals."""
    segs = []
    for lo, hi in intervals:
        a = lo % period
        b = a + (hi - lo)
        while b > period:
            segs.append((a, period))
            a, b = 0.0, b - period
        segs.append((a, b))
    segs.sort()
    gaps, cur = [], 0.0
    for a, b in segs:
        if a > cur:
            gaps.append((cur, a))
        cur = max(cur, b)
    if cur < period:
        gaps.append((cur, period))
    # merge a gap wrapping through 0
    if len(gaps) >= 2 and gaps[0][0] == 0.0 and gaps[-1][1] == period:
        gaps = [(gaps[-1][0], gaps[0][1] + period)] + gaps[1:-1]
    return gaps


def deepest_point(part, samples, rng):
    lo, hi = samples.min(axis=0), samples.max(axis=0)
    pts = rng.uniform(lo, hi, size=(60000, 3))
    d = part_sdf(part, pts)
    k = int(np.argmin(d))
    return pts[k], float(d[k])


def truth_for(spec):
    order, sigma, orbits, samples = derive(spec)
    if order != spec["order"]:
        raise SystemExit(f"{spec['name']}: declared order {spec['order']} but the exact geometry gives {order}")
    centre0, axis0 = np.asarray(spec["origin"], float), unit(spec["axis"])
    if order > 1:
        dev, where = rotation_deviation(spec["parts"], samples, centre0, axis0, 2 * math.pi / order, sigma)
        spec["achieved_deviation"] = (dev, where)
    if spec.get("near_miss"):
        n = spec["near_miss"]
        perm = nearest_assignment(samples, centre0, axis0, 2 * math.pi / n)
        dev, where = rotation_deviation(spec["parts"], samples, centre0, axis0, 2 * math.pi / n, perm)
        scale = float(np.max([np.linalg.norm(s - centre0, axis=1).max() for s in samples]))
        dev = min(dev, best_axis_deviation(spec["parts"], samples, centre0, axis0, 2 * math.pi / n, perm,
                                           scale, spec["tol"]))
        if dev < 1.3 * spec["tol"]:
            raise SystemExit(f"{spec['name']}: the near miss at order {n} is only {dev / spec['tol']:.2f} x tolerance")
        spec["near_miss_deviation"] = (dev, where)
    spec["_samples"], spec["_sigma"] = samples, sigma
    parts = spec["parts"]
    centre = np.asarray(spec["origin"], float)
    axis = unit(spec["axis"])
    frame = axis_frame(centre, axis)
    rng = np.random.default_rng(11)
    out_parts, intervals = [], []
    for k, (p, s) in enumerate(zip(parts, samples)):
        invariant = order > 1 and sigma[k] == k
        probe, depth = deepest_point(p, s, rng)
        if depth > -0.05:
            raise SystemExit(f"{spec['name']}: no safe probe inside {p['name']} (depth {depth})")
        rec = {"name": p["name"], "label": k + 1, "base": p["base"], "minus": p["minus"],
               "volume": part_volume(p), "probe": probe.tolist(), "invariant": bool(invariant),
               "bounds": [s.min(axis=0).tolist(), s.max(axis=0).tolist()]}
        if order > 1 and not invariant:
            iv = part_angular_interval(p, frame)
            if iv is None:
                raise SystemExit(f"{spec['name']}: repeating part {p['name']} surrounds the axis")
            rec["angular_interval_deg"] = list(iv)
            intervals.append(iv)
        out_parts.append(rec)
    gaps = folded_gaps(intervals, 360.0 / order) if order > 1 and intervals else []
    if order > 1 and intervals and not gaps:
        raise SystemExit(f"{spec['name']}: no angular gap for the sector boundaries")
    allpts = np.vstack(samples)
    radial = allpts - centre - np.outer((allpts - centre) @ axis, axis)
    return {
        "case": spec["name"], "kind": "sector", "note": spec["note"], "tolerance_mm": spec["tol"],
        "symmetry_deviation_mm": spec.get("achieved_deviation", (None, None))[0],
        "near_miss": ({"order": spec["near_miss"], "deviation_mm": spec["near_miss_deviation"][0],
                       "between": list(spec["near_miss_deviation"][1])} if spec.get("near_miss") else None),
        "order": order,
        "axis": {"point": centre.tolist(), "direction": axis.tolist()},
        "reference_direction": frame[2].tolist(),
        "orbits": [[parts[i]["name"] for i in cyc] for cyc in orbits],
        "boundary_gaps_deg": [[round(a, 6), round(b, 6)] for a, b in gaps],
        "max_radius_mm": float(np.linalg.norm(radial, axis=1).max()),
        "bounds": [allpts.min(axis=0).tolist(), allpts.max(axis=0).tolist()],
        "parts": out_parts,
    }


# ----------------------------------------------------------------------------- STEP via Gmsh
def add_prim(occ, prim):
    import gmsh
    kind = prim["type"]
    if kind == "box":
        a, b, c = prim["size"]
        if prim.get("split"):
            f = float(prim["split"])
            t1 = occ.addBox(-a / 2, -b / 2, -c / 2, f * a, b, c)
            t2 = occ.addBox(-a / 2 + f * a, -b / 2, -c / 2, (1 - f) * a, b, c)
            gmsh.option.setNumber("Geometry.OCCUnionUnify", 0)
            out, _ = occ.fuse([(3, t1)], [(3, t2)])
            gmsh.option.setNumber("Geometry.OCCUnionUnify", 1)
            if len(out) != 1:
                raise SystemExit("split box did not fuse into one solid")
            t = out[0][1]
        else:
            t = occ.addBox(-a / 2, -b / 2, -c / 2, a, b, c)
        F = np.asarray(prim["frame"], float)   # rows: local axes in world
        A = F.T                                 # world = centre + A @ local
        cx, cy, cz = prim["center"]
        occ.affineTransform([(3, t)], [A[0, 0], A[0, 1], A[0, 2], cx,
                                       A[1, 0], A[1, 1], A[1, 2], cy,
                                       A[2, 0], A[2, 1], A[2, 2], cz])
        return t
    if kind == "cylinder":
        b = prim["base"]
        d = np.asarray(prim["axis"], float) * prim["height"]
        t = occ.addCylinder(b[0], b[1], b[2], d[0], d[1], d[2], prim["radius"])
        if prim.get("seam_deg"):
            occ.rotate([(3, t)], b[0], b[1], b[2], d[0], d[1], d[2], math.radians(prim["seam_deg"]))
        return t
    if kind == "ring_sector":
        c = np.asarray(prim["center"], float)
        a = unit(prim["axis"])
        ref = np.asarray(prim["ref"], float)
        e1 = unit(ref - (ref @ a) * a)
        e2 = np.cross(a, e1)
        h, ri, ro = prim["height"], prim["r_in"], prim["r_out"]
        outer = occ.addCylinder(*c, *(a * h), ro)
        inner = occ.addCylinder(*(c - a), *(a * (h + 2)), ri)
        annulus, _ = occ.cut([(3, outer)], [(3, inner)])
        ta, tb = math.radians(prim["angle_from"]), math.radians(prim["angle_to"])
        reach = 2.0 * ro / math.cos((tb - ta) / 2)
        direction = lambda t: math.cos(t) * e1 + math.sin(t) * e2
        base = c - a
        poly = [base, base + reach * direction(ta), base + reach * direction((ta + tb) / 2), base + reach * direction(tb)]
        pts = [occ.addPoint(*map(float, q)) for q in poly]
        lines = [occ.addLine(pts[k], pts[(k + 1) % 4]) for k in range(4)]
        face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        ext = occ.extrude([(2, face)], *map(float, a * (h + 2)))
        wedge = [t for d, t in ext if d == 3][0]
        out, _ = occ.intersect(annulus, [(3, wedge)])
        vols = [t for d, t in out if d == 3]
        if len(vols) != 1:
            raise SystemExit("ring sector did not come out as one solid")
        return vols[0]
    if kind == "sphere":
        c = prim["center"]
        return occ.addSphere(c[0], c[1], c[2], prim["radius"])
    if kind == "torus":
        c = prim["center"]
        return occ.addTorus(c[0], c[1], c[2], prim["major_radius"], prim["minor_radius"], zAxis=list(prim["axis"]))
    raise ValueError(kind)


def write_step(parts, path):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)
    gmsh.model.add("fixture")
    occ = gmsh.model.occ
    for p in parts:
        t = add_prim(occ, p["base"])
        if p["minus"]:
            tools = [(3, add_prim(occ, h)) for h in p["minus"]]
            out, _ = occ.cut([(3, t)], tools)
            if len(out) != 1:
                raise SystemExit(f"cut of {p['name']} gave {len(out)} pieces")
    occ.synchronize()
    keep = set()
    for _, v in gmsh.model.getEntities(3):
        faces = gmsh.model.getBoundary([(3, v)], combined=False, oriented=False)
        edges = gmsh.model.getBoundary(faces, combined=False, oriented=False)
        points = gmsh.model.getBoundary(edges, combined=False, oriented=False)
        keep.update((d, abs(t)) for d, t in faces + edges + points)
    for dim in (2, 1, 0):
        extra = [(d, t) for d, t in gmsh.model.getEntities(dim) if (d, t) not in keep]
        if extra:
            occ.remove(extra)
            occ.synchronize()
    gmsh.write(str(path))
    gmsh.finalize()


def reimport(path, truth):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("check")
    gmsh.model.occ.importShapes(str(path))
    gmsh.model.occ.synchronize()
    vols = [t for _, t in gmsh.model.getEntities(3)]
    if len(vols) != len(truth["parts"]):
        raise SystemExit(f"{path}: {len(vols)} solids for {len(truth['parts'])} parts")
    props = []
    for v in vols:
        props.append((gmsh.model.occ.getMass(3, v), np.array(gmsh.model.occ.getCenterOfMass(3, v)),
                      np.array(gmsh.model.occ.getMatrixOfInertia(3, v)).reshape(3, 3)))
    M = sum(m for m, _, _ in props)
    G = sum(m * g for m, g, _ in props) / M
    inertia = np.zeros((3, 3))
    for m, g, J in props:
        d = g - G
        inertia += J + m * ((d @ d) * np.eye(3) - np.outer(d, d))
    used = set()
    for p in truth["parts"]:
        hits = [v for v in vols if gmsh.model.isInside(3, v, p["probe"])]
        if len(hits) != 1:
            raise SystemExit(f"{path}: probe of {p['name']} inside {len(hits)} solids")
        v = hits[0]
        used.add(v)
        vol = gmsh.model.occ.getMass(3, v)
        if abs(vol - p["volume"]) > 1e-7 * p["volume"]:
            raise SystemExit(f"{path}: {p['name']} volume {vol} vs exact {p['volume']}")
        faces = gmsh.model.getBoundary([(3, v)], oriented=False)
        p["area"] = float(sum(gmsh.model.occ.getMass(2, abs(f)) for _, f in faces))
        p["faces"] = len(faces)
    gmsh.finalize()
    if len(used) != len(vols):
        raise SystemExit(f"{path}: solids and parts do not match one to one")
    return G, 0.5 * (inertia + inertia.T)


def summary_line(truth):
    gaps = truth["boundary_gaps_deg"]
    widest = max((b - a for a, b in gaps), default=float("nan"))
    tol = truth["tolerance_mm"]
    dev = truth["symmetry_deviation_mm"]
    text = (f"{truth['case']:20s} order {truth['order']:3d}  parts {len(truth['parts']):3d}  "
            f"orbits {len(truth['orbits']):3d}  widest gap {widest:8.4f} deg  tol {tol}")
    if dev is not None:
        text += f"  symmetric within {dev / tol:.2f} x tol"
    other = truth.get("other_axes_closest")
    if other:
        text += f"  other axes >= {other['deviation_mm'] / tol:.2f} x tol"
    if truth["near_miss"]:
        text += f"  near miss at order {truth['near_miss']['order']}: {truth['near_miss']['deviation_mm'] / tol:.2f} x tol"
    return text


def main():
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(case_specs.CASES)
    for name in names:
        spec = case_specs.build(name)
        truth = truth_for(spec)
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        step = d / "assembly.step"
        write_step(spec["parts"], step)
        G, inertia = reimport(step, truth)
        truth["principal_moments_relative"] = unique_axis_check(spec, spec["_samples"], G, inertia)
        if spec["_other_axes"]:
            truth["other_axes_closest"] = {"deviation_mm": spec["_other_axes"][0], "order": spec["_other_axes"][1]}
        config = {"units": "mm", "tolerance_mm": spec["tol"],
                  "parts": [{"name": p["name"], "probe": p["probe"]} for p in truth["parts"]]}
        (d / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        (d / "truth.json").write_text(json.dumps(truth, indent=1) + "\n")
        print(summary_line(truth), flush=True)


if __name__ == "__main__":
    main()
