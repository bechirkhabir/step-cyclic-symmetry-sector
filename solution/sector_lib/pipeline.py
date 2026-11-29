"""Command pipeline: import, symmetry, boundaries, cut, outputs."""
import shutil
import time

import gmsh
import numpy as np

from . import kernel, sector, symmetry
from .kernel import StageError


def run(step_path, config, out_dir, log=print):
    t0 = time.monotonic()
    tol = float(config["tolerance_mm"])
    names = [p["name"] for p in config["parts"]]
    kernel.start()
    try:
        tags = kernel.load(step_path, config)
        parts = [kernel.properties(t) for t in tags]
        boxes = np.array([gmsh.model.occ.getBoundingBox(3, t) for t in tags])
        lo, hi = boxes[:, :3].min(axis=0), boxes[:, 3:].max(axis=0)
        size = float(np.linalg.norm(hi - lo))
        kernel.sample_surfaces(parts, size / 60.0)
        log(f"[sample] {sum(len(p['samples']) for p in parts)} surface samples ({time.monotonic() - t0:.1f} s)")
        n, a, perm, err, G = symmetry.find_symmetry(parts, tol, size, log)
        log(f"[symmetry] order {n} ({time.monotonic() - t0:.1f} s)")
        if n == 1:
            shutil.copyfile(step_path, out_dir / "sector.step")
            return {"status": "ok", "order": 1, "axis": None, "start_direction": None,
                    "parts": [{"name": nm, "role": "kept"} for nm in names]}
        u0, roles = sector.place_boundaries(parts, perm, G, a, n, tol, log)
        for cycle in symmetry.orbits(perm):
            kept = [i for i in cycle if roles[i] == "kept"]
            if len(cycle) > 1 and len(kept) != 1:
                raise StageError("boundary", f"a set of copies has {len(kept)} members inside the sector")
        pts = np.vstack([p["samples"] for p in parts]) - G
        s = pts @ a
        radial = np.linalg.norm(pts - np.outer(s, a), axis=1)
        sector.cut_sector(tags, roles, G, a, u0, n, (float(radial.max()), float(s.min()), float(s.max())))
        gmsh.write(str(out_dir / "sector.step"))
        log(f"[cut] sector written ({time.monotonic() - t0:.1f} s)")
        return {"status": "ok", "order": n,
                "axis": {"point": G.tolist(), "direction": a.tolist()},
                "start_direction": u0.tolist(),
                "parts": [{"name": nm, "role": r} for nm, r in zip(names, roles)],
                "symmetry_gap_mm": err,
                "orbits": [[names[i] for i in c] for c in symmetry.orbits(perm)]}
    finally:
        kernel.stop()
