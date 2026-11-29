# Cyclic-symmetry sector for STEP assemblies

`/app/sector.py` must find the rotational symmetry of a multi-part STEP assembly and write the one repeating sector that a cyclic-symmetry finite-element model needs. The starting file only parses its arguments and writes a failed report. Replace it with a working tool; supporting modules may live anywhere under `/app`.

```
python3 /app/sector.py --step ASSEMBLY.step --config CONFIG.json --out OUTDIR
```

There is no network. The tool runs as an unprivileged user (uid 61873) with about 4 CPU cores and 8 GB of memory, and must finish each assembly within 10 minutes. The inputs and everything under `/app` are read-only for it; only OUTDIR, `$HOME` and `/tmp` are writable. Only `/app` is kept for acceptance, so everything the tool needs, such as modules or data files, must live under `/app`; anything left in `/tmp`, a home directory or elsewhere does not exist when it runs. The self-check below runs the tool the same way.

## Inputs

The STEP file holds one solid per part, in millimetres, placed anywhere and in any orientation. Parts do not overlap and do not share topology. The configuration is JSON:

| key | meaning |
|---|---|
| `units` | always `"mm"` |
| `tolerance_mm` | the geometric tolerance used throughout this README; it differs between assemblies |
| `parts` | one entry per part, `{"name", "probe"}`; `probe` is a point strictly inside that part's solid |

## Symmetry

- A rotation is a **symmetry** of the assembly when it carries the parts onto the parts one to one, each part onto itself or onto another part, within the tolerance: every point of the rotated part's surface lies within `tolerance_mm` of the other part's surface, and every point of that surface lies within `tolerance_mm` of the rotated surface. Shape, position and orientation all count, and mirror images do not match.
- The **order** N is the largest integer for which the rotation by 360/N degrees about some axis is a symmetry. N = 1 when there is none, and N is never above 360.
- In every assembly used for acceptance, at most one axis has the largest order, and each part is either carried onto itself by the rotation (an **invariant** part) or is one of N parts that the rotation carries around in a cycle (a set of **copies**).

## The sector

For N ≥ 2 the sector is the wedge between two half-planes that start on the axis. Angles are measured about `axis.direction` by the right-hand rule, from `start_direction`, a unit vector perpendicular to the axis. The wedge holds the points at angles from 0 to 360/N degrees; for N = 2 it is a half-space.

- **Boundaries.** Neither half-plane may cut or touch a copy: every copy must lie more than 2 × `tolerance_mm` from both. The boundaries must pass through the angular gaps between copies, and some gaps are narrow.
- **Copies.** From each set of copies, the one copy inside the wedge is kept whole and unchanged; the other copies are dropped.
- **Invariant parts** are cut to the wedge: what remains of each is exactly its material inside the wedge, as one or more solids.
- For N = 1 the sector is the whole assembly, unchanged.

Accuracy:

- The order must be exact.
- The axis must be accurate: the rotation by 360/N degrees about the reported axis must move every point of every part to within `tolerance_mm` of where the rotation about the true axis moves it. Either direction along the axis is fine, and the reported point may be anywhere on it.
- Kept parts keep their exact geometry, and cut parts are bounded by their own exact surfaces and the two half-planes. Every point farther than 3 × `tolerance_mm` from all true surfaces, and inside a cut part also farther than that from both half-planes, must be inside the right sector solid or outside all of them. The volume of a kept part's solid, and the summed volume of a cut part's solids, must lie within `tolerance_mm` × their surface area of the exact value: the part's volume, or 1/N of it for a cut part.

## Outputs in OUTDIR

- `sector.step`: the sector as STEP solids in millimetres: one solid per kept part and one or more solids per cut part, with nothing from dropped parts and no other solids. Solids are matched to parts by their geometry, so their order and names in the file do not matter.
- `sector.json`:
  - On success:
    ```
    {"status": "ok", "order": N,
     "axis": {"point": [x, y, z], "direction": [dx, dy, dz]},
     "start_direction": [ux, uy, uz],
     "parts": [{"name": "...", "role": "kept" | "cut" | "dropped"}, ...]}
    ```
    with one `parts` entry per configured part. For N = 1, `axis` and `start_direction` are `null` and every role is `"kept"`. Extra keys are welcome.
  - On failure, `{"status": "failed", "stage": ..., "message": ...}`.

## Acceptance

The tool is run on several independent assemblies. They include axes tilted and offset from the coordinate axes; rows of copies whose counts differ; copies that differ from one another in a small feature; copies that differ slightly in shape, position or orientation, both within and beyond the tolerance; copies whose CAD faces are split differently or whose seams sit elsewhere; copies that are mirror images; parts on the axis whose own features lower the order; one-piece parts that carry the whole pattern; narrow angular gaps between rows and between ring segments; uneven spacing that repeats; many thin blades; two-blade propellers; compact assemblies whose inertia is the same about every axis; and assemblies with no symmetry at all. Each assembly counts as one unit and is accepted only if every requirement above holds. The geometric requirements are measured against independently constructed exact geometry. The result is the fraction of assemblies accepted. Modifying an input file makes it zero.

## Self-check

`python3 /app/selfcheck.py` runs the tool on `/app/example` the way it is run for acceptance and then applies every acceptance check to the result, with the same tolerances: the report and its roles, the order, the axis and start direction, the clearance of both boundaries from every copy, and the sector solids against the exact geometry in `example/truth.json` (point classification and volumes), plus the time limit and input integrity. It ends with the number of checks passed. To check another assembly, pass `--step`, `--config` and `--truth`, with a truth file in the format of `example/truth.json`. The checking code is in `/app/selfcheck_lib`.
