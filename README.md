# Cyclic-symmetry sector extraction from STEP assemblies: a CAD-to-FEM benchmark task

A benchmark task for AI coding agents, built for AfterQuery's Shiba program (`afterquery/step-cyclic-symmetry-sector`). The agent must write a command-line tool that finds the rotational symmetry of a multi-part STEP assembly and writes the one repeating sector that a cyclic-symmetry finite-element model needs.

The repository is the complete task bundle: the agent's starting workspace, the full specification, the acceptance cases with their exact answers, the checker, and a reference solution that passes every case.

## The engineering problem

Engineers who build cyclic-symmetry models of rotors, stators, fans and bladed disks do this by hand:
- find the repeat angle;
- place two cut planes through the gaps between blades;
- keep one copy of each blade row;
- slice the hub and rings.

The periodic boundary conditions that tie the two cut faces together only work if the sector really repeats. The tool (`/app/sector.py`) must:

- decide the symmetry **from the geometry within a tolerance**, not from part names, counts or CAD topology. A rotation is a symmetry when every rotated part matches a part two ways within `tolerance_mm`, and mirror images don't count;
- report the exact **order** N (up to 360) and an **axis** accurate enough that the rotation by 360/N about it moves every point to within the tolerance of the true rotation;
- place both sector boundaries **more than 2 × tolerance** from every copy, threading angular gaps as narrow as 0.08°;
- keep one copy of each orbit whole, drop the others, and **cut invariant parts** (hubs, rings, tori) exactly to the wedge, or to a half-space when N = 2;
- write the sector as STEP solids plus a JSON report.

What makes it hard:
- Copies exported with differently split faces or moved seams.
- A pin tilted so that its ends move 1.8 tolerances: this breaks the symmetry even though its volume and centroid are unchanged.
- Balls displaced 0.6 tolerances, which keep the symmetry.
- Mirror-image vanes.
- An off-pattern hole in two blades.
- A two-blade propeller that turns about its *middle* principal axis.
- An assembly with the same inertia about every axis.
- A one-piece wheel carrying a 17-fold pattern with no copies at all.

All fixtures are synthetic, built from exact primitives, so the true symmetry, extents and volumes are known in closed form.

## Repository layout

| Path | Contents |
|---|---|
| `instruction.md` | The task statement given to the agent |
| `environment/` | The agent's workspace: `Dockerfile` (Python 3.12, Gmsh 4.15.2, NumPy, SciPy), the full specification `README.md`, a stub `sector.py`, a worked example and `selfcheck.py`, which applies every acceptance check to the example |
| `tests/` | Acceptance: 17 assemblies with STEP files and exact truth, `case_specs.py` (closed-form definitions), `truthgeom.py`, `generate_fixtures.py`, the checker `sectorcheck.py`, and `evaluate.py` / `compute_reward.py` / `test.sh` |
| `solution/` | Reference implementation (`sector_lib/`) and `solve.sh`, which installs it |
| `task.toml` | Task metadata, with the difficulty, solution and verification explanations |
| `PROVENANCE.md` | Where the task comes from and how it was built |
| `validation/` | Logs from the Docker validation of this exact bundle |

## Acceptance cases

| Case | Trap |
|---|---|
| c01_tilted_axis | Nine blades (one with split faces), a hub and a toroidal shroud about a tilted, offset axis |
| c02_bolted_stator | 12 teeth and 8 magnets share order 4, but the stator's two bolt holes allow only 2 |
| c03_marked_blades | Ten drilled blades; two opposite ones have the hole 1 mm lower |
| c04_ball_jitter | 16 balls between two races, each moved 0.3 µm: still 16-fold |
| c05_one_pin_tilted | 16 pins, one tilted so its ends move 1.8 × tolerance, with the same volume and centroid |
| c06_flange_holes | A one-piece flange with four holes and six studs, one with its seam turned |
| c07_mirror_vanes | 12 vanes twisted alternately ±12°: mirror images, so only 6-fold |
| c08_narrow_gap | Two leaning rows leave only a narrow angular gap for the boundaries |
| c09_uneven_period | 12 unevenly spaced blades in a pattern repeating every 120° |
| c10_thirty_blades | 30 thin blades, alternate ones leaning 0.6° more: 15-fold |
| c11_no_symmetry | Seven blades and an off-axis bracket: the sector is the whole assembly |
| c12_propeller | A two-blade propeller turning about its middle principal axis |
| c13_round_inertia | Five blades on a hub whose inertia is the same about every axis |
| c14_one_piece_wheel | A one-piece wheel with 17 holes: no copies, 17-fold |
| c15_hole_patterns | 12 blades, a hub with three holes and a cover with four: no common rotation |
| c16_segment_slits | Eight stator segments with 0.02 mm slits around 24 magnets |
| c17_mixed_copies | 12 blades (split faces, one turned 0.6 × tolerance) and 12 pins (a turned seam, one moved 0.5 × tolerance): still 12-fold |

The checker compares each report with the exact geometry:
- the order must be exact;
- the axis must match the true rotation within the tolerance;
- the start direction and every part's role must be right;
- both boundaries must clear every copy;
- the output STEP must read back;
- the sector geometry is checked by classifying points at several offsets outside a 3 × tolerance band;
- volumes must match within tolerance × area.

An assembly passes only if every check passes. The reward is the fraction of assemblies passed. The generator verifies that every declared axis is unique, by exact kernel inertia and an axis optimiser, and that every near miss stays at least 1.3 tolerances away.

## Results (Docker validation of this bundle)

| Run | Result |
|---|---|
| Reference (`solve.sh`), twice | Reward 1.0, 17/17 both times; at most 9 s per case against 600 s allowed |
| Untouched stub, twice | Reward 0 |
| Self-check | Reference 11/11 on the example; the stub fails |
| Crash injections | All still produce the four result files with `valid = 0` |
| Heuristic baseline | 6/17; each failure lands on its designed trap |

Bundle SHA-256: `1a6621798adc8657e1d2809762057ecbcaf08878eef9d583886f02cb90804dd6`.

## Running it

You need Docker. From the repository root:

```bash
docker build -t sector-task environment

# Reference solution through the acceptance suite (writes reward.json)
docker run --rm --cpus 4 --memory 8g --network none \
  -v "$PWD/solution:/solution:ro" -v "$PWD/tests:/tests-src:ro" sector-task \
  bash -c "cp -r /tests-src /tests && bash /solution/solve.sh && bash /tests/test.sh; cat /logs/verifier/reward.json"

# The agent's self-check on the worked example, with the reference installed
docker run --rm -v "$PWD/solution:/solution:ro" sector-task \
  bash -c "bash /solution/solve.sh && python3 /app/selfcheck.py"
```

## Reference approach

- **Candidate axes.** The reference reads the STEP file with Gmsh's OpenCASCADE kernel. Candidate axes pass through the assembly centroid along principal directions: of the whole assembly, of each class of look-alike parts, and of each class's cloud of centroids.
- **Candidate orders.** These are the divisors of the greatest common divisor of the off-axis part counts, or every order from 360 down when every part lies on the axis.
- **Verification.** A rotation is accepted only if every part pair matches two ways within the tolerance. The distances are exact projections onto the faces that own the nearest surface samples. The highest accepted order wins.
- **Boundaries.** Each copy's angular extent is pushed to its true extreme on curved faces. The start direction is the middle of the widest remaining gap.
- **Output.** Invariant parts are intersected with an exact wedge, or with a half-space for order 2, and the cut volumes are checked.

The details are in `task.toml` and `solution/`.
