"""Gmsh / OpenCASCADE helpers: import, mass properties, surface samples and distances."""
import math

import gmsh
import numpy as np
from scipy.spatial import cKDTree


class StageError(Exception):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rotation(axis, angle):
    """Rotation matrix about a unit axis by angle (radians, right-hand rule)."""
    a = unit(axis)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def perpendicular_basis(a):
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = unit(ref - (ref @ a) * a)
    return e1, np.cross(a, e1)


def start():
    try:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
    except TypeError:
        gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.Verbosity", 1)
    gmsh.option.setNumber("General.NumThreads", 1)


def stop():
    if gmsh.isInitialized():
        gmsh.finalize()


def load(step_path, config):
    """Import the STEP file and return the volume tag of every configured part, in order."""
    gmsh.clear()
    gmsh.model.add("assembly")
    try:
        gmsh.model.occ.importShapes(str(step_path), highestDimOnly=True)
        gmsh.model.occ.synchronize()
    except Exception as error:
        raise StageError("import", f"the STEP file could not be read: {error}")
    volumes = [t for _, t in gmsh.model.getEntities(3)]
    parts = config["parts"]
    if len(volumes) != len(parts):
        raise StageError("import", f"the file holds {len(volumes)} solids for {len(parts)} configured parts")
    tags = []
    for p in parts:
        probe = [float(x) for x in p["probe"]]
        hits = [v for v in volumes if gmsh.model.isInside(3, v, probe) > 0]
        if len(hits) != 1:
            raise StageError("import", f"the probe of part {p['name']} lies inside {len(hits)} solids")
        tags.append(hits[0])
    if len(set(tags)) != len(tags):
        raise StageError("import", "two probes lie inside the same solid")
    return tags


def properties(tag):
    """Volume, centroid, central inertia tensor, boundary faces and area of one solid."""
    occ = gmsh.model.occ
    volume = abs(occ.getMass(3, tag))
    centroid = np.array(occ.getCenterOfMass(3, tag), float)
    inertia = np.array(occ.getMatrixOfInertia(3, tag), float).reshape(3, 3)
    faces = [t for d, t in gmsh.model.getBoundary([(3, tag)], combined=False, oriented=False) if d == 2]
    area = sum(abs(occ.getMass(2, f)) for f in faces)
    return {"tag": tag, "V": volume, "g": centroid, "J": 0.5 * (inertia + inertia.T),
            "faces": faces, "A": area}


def sample_surfaces(parts, size):
    """Points on every part's boundary (nodes of a fine surface mesh), with their owning face."""
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size / 400.0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 48)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    try:
        gmsh.model.mesh.generate(2)
    except Exception as error:
        raise StageError("sampling", f"surface sampling failed: {error}")
    for part in parts:
        pts, owner = [], []
        for f in part["faces"]:
            _, xyz, _ = gmsh.model.mesh.getNodes(2, f, includeBoundary=True)
            xyz = np.asarray(xyz, float).reshape(-1, 3)
            if len(xyz) == 0:
                xyz = parametric_samples(f)
            pts.append(xyz)
            owner.append(np.full(len(xyz), f))
        part["samples"] = np.vstack(pts)
        part["owner"] = np.concatenate(owner)
        part["tree"] = cKDTree(part["samples"])
        spacing, _ = part["tree"].query(part["samples"], k=2)
        part["spacing"] = float(np.percentile(spacing[:, 1], 95))
    gmsh.model.mesh.clear()


def parametric_samples(face, n=24):
    """Fallback samples on a face the mesher left empty: a parameter grid filtered to the face."""
    lo, hi = gmsh.model.getParametrizationBounds(2, face)
    u = np.linspace(lo[0], hi[0], n)
    v = np.linspace(lo[1], hi[1], n)
    uv = np.array([[a, b] for a in u for b in v])
    keep = [k for k in range(len(uv)) if gmsh.model.isInside(2, face, uv[k].tolist(), parametric=True)]
    if not keep:
        raise StageError("sampling", f"face {face} has no usable sample points")
    xyz = gmsh.model.getValue(2, face, uv[keep].ravel().tolist())
    return np.asarray(xyz, float).reshape(-1, 3)


def surface_distance(part, q, k=4):
    """Distance from each point of q to the part's boundary: projections onto the faces that own
    the nearest samples, never more than the distance to the nearest sample itself."""
    q = np.asarray(q, float)
    k = min(k, len(part["samples"]))
    d, idx = part["tree"].query(q, k=k)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    best = d[:, 0].copy()
    faces = part["owner"][idx]
    reach = 3.0 * part["spacing"] + 1e-9
    for f in np.unique(faces):
        rows = np.where((faces == f).any(axis=1))[0]
        closest, _ = gmsh.model.getClosestPoint(2, int(f), q[rows].ravel().tolist())
        closest = np.asarray(closest, float).reshape(-1, 3)
        if closest.shape[0] != rows.size:
            continue
        dist = np.linalg.norm(closest - q[rows], axis=1)
        # a failed projection comes back far from the face samples; ignore it
        near = part["tree"].query(closest)[0] <= reach
        sel = rows[near]
        best[sel] = np.minimum(best[sel], dist[near])
    return best
