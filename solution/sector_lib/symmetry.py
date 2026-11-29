"""Find the rotational symmetry of an assembly.

Candidate axes pass through the assembly centroid along principal directions of the whole
assembly, of each class of look-alike parts, and of each class's centroid cloud. Candidate
orders divide the number of off-axis parts in every class. A candidate rotation is accepted
only when every part's surface and the surface of its image partner lie within the tolerance
of each other, both ways.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from .kernel import rotation, surface_distance, unit

MAX_ORDER = 360


def centroid(parts):
    V = np.array([p["V"] for p in parts])
    g = np.array([p["g"] for p in parts])
    return (V[:, None] * g).sum(axis=0) / V.sum()


def inertia_about(parts, members, G):
    total = np.zeros((3, 3))
    for i in members:
        p = parts[i]
        d = p["g"] - G
        total += p["J"] + p["V"] * ((d @ d) * np.eye(3) - np.outer(d, d))
    return total


def classes(parts):
    """Loose groups of parts with matching volume, area and principal moments. Copies always
    share a group; unrelated parts may share one too, which only costs extra candidates."""
    sig = [(p["V"], p["A"], np.linalg.eigvalsh(p["J"])) for p in parts]
    groups = []
    for i, (V, A, ev) in enumerate(sig):
        for grp in groups:
            V0, A0, ev0 = sig[grp[0]]
            scale = max(ev.max(), ev0.max())
            if (abs(V - V0) <= 1e-3 * max(V, V0) and abs(A - A0) <= 1e-3 * max(A, A0)
                    and np.all(np.abs(ev - ev0) <= 1e-2 * scale)):
                grp.append(i)
                break
        else:
            groups.append([i])
    label = np.zeros(len(parts), int)
    for k, grp in enumerate(groups):
        label[grp] = k
    return groups, label


def candidate_directions(parts, groups, G):
    dirs = []

    def add(v):
        v = unit(v)
        if all(abs(v @ w) < 1.0 - 1e-12 for w in dirs):
            dirs.append(v)

    w, v = np.linalg.eigh(inertia_about(parts, range(len(parts)), G))
    spread = [min(abs(w[k] - w[(k + 1) % 3]), abs(w[k] - w[(k + 2) % 3])) for k in range(3)]
    for k in np.argsort(spread)[::-1]:
        add(v[:, k])
    for grp in groups:
        w, v = np.linalg.eigh(inertia_about(parts, grp, G))
        for k in range(3):
            add(v[:, k])
        if len(grp) >= 3:
            c = np.array([parts[i]["g"] for i in grp])
            _, _, vt = np.linalg.svd(c - c.mean(axis=0), full_matrices=False)
            for row in vt:
                add(row)
    return dirs


def candidate_orders(parts, label, G, a, on_axis):
    counts = {}
    for i, p in enumerate(parts):
        d = p["g"] - G
        if np.linalg.norm(d - (d @ a) * a) > on_axis:
            counts[label[i]] = counts.get(label[i], 0) + 1
    if not counts:
        return list(range(MAX_ORDER, 1, -1))
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    return [n for n in range(min(g, MAX_ORDER), 1, -1) if g % n == 0]


def pair_error(src, dst, R, G, tol, limit=None, rng=None):
    """Largest distance between the rotated source surface and the destination surface, both
    ways; stops early once it exceeds tol."""
    a, b = src["samples"], dst["samples"]
    if limit is not None:
        if len(a) > limit:
            a = a[rng.choice(len(a), limit, replace=False)]
        if len(b) > limit:
            b = b[rng.choice(len(b), limit, replace=False)]
    forward = float(surface_distance(dst, (a - G) @ R.T + G).max())
    if forward > tol:
        return forward
    backward = float(surface_distance(src, (b - G) @ R + G).max())
    return max(forward, backward)


def check_rotation(parts, label, G, a, n, tol, ctol, rng):
    """Permutation of the parts under the rotation by 360/n about (G, a), or None."""
    R = rotation(a, 2.0 * math.pi / n)
    cents = np.array([p["g"] for p in parts])
    images = (cents - G) @ R.T + G
    tree = cKDTree(cents)
    candidates = []
    for i in range(len(parts)):
        js = [j for j in tree.query_ball_point(images[i], ctol) if label[j] == label[i]]
        if not js:
            return None, None
        candidates.append(sorted(js, key=lambda j: np.linalg.norm(cents[j] - images[i])))
    perm = []
    for i, js in enumerate(candidates):
        hit = None
        for j in js:
            if pair_error(parts[i], parts[j], R, G, tol, limit=160, rng=rng) <= tol:
                hit = j
                break
        if hit is None:
            return None, None
        perm.append(hit)
    if len(set(perm)) != len(perm):
        return None, None
    worst = 0.0
    for i, j in enumerate(perm):
        err = pair_error(parts[i], parts[j], R, G, tol)
        if err > tol:
            return None, None
        worst = max(worst, err)
    return perm, worst


def find_symmetry(parts, tol, size, log=print):
    G = centroid(parts)
    groups, label = classes(parts)
    dirs = candidate_directions(parts, groups, G)
    on_axis = max(20.0 * tol, 1e-6 * size)
    ctol = max(50.0 * tol, 1e-5 * size)
    rng = np.random.default_rng(1)
    log(f"[symmetry] {len(parts)} parts in {len(groups)} classes, {len(dirs)} candidate axes")
    best_n, found = 1, []
    for a in dirs:
        for n in candidate_orders(parts, label, G, a, on_axis):
            if n < best_n:
                break
            perm, err = check_rotation(parts, label, G, a, n, tol, ctol, rng)
            if perm is not None:
                log(f"[symmetry] order {n} about {np.round(a, 6).tolist()}: worst surface gap {err:.3g} mm")
                if n > best_n:
                    best_n, found = n, []
                found.append((err, a, perm))
                break
    if best_n == 1:
        return 1, None, None, None, G
    err, a, perm = min(found, key=lambda item: item[0])
    return best_n, a, perm, err, G


def orbits(perm):
    seen, out = set(), []
    for i in range(len(perm)):
        if i in seen:
            continue
        cycle, j = [], i
        while j not in seen:
            seen.add(j)
            cycle.append(j)
            j = perm[j]
        out.append(cycle)
    return out
