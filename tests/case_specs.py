"""Fixture definitions for the cyclic-sector task.

Each case is built in a local frame whose z axis is the symmetry axis through the origin and is
then placed in the world by a rotation and an offset. All dimensions are in millimetres. The
declared order is re-derived independently from the exact geometry by generate_fixtures, which
also measures how far the within-tolerance and beyond-tolerance perturbations really are.

Keys that only change how a STEP file is built (they never change the geometry):
  "split": f    on a box, build it from two boxes fused at fraction f of its first size, so the
                copy carries split faces and extra edges;
  "seam_deg": a on a cylinder, turn it about its own axis so its seam edge sits elsewhere.
"""
import math

import numpy as np

from truthgeom import rotation, transform_part, unit

Z = np.array([0.0, 0.0, 1.0])


def box(center, size, frame=None):
    return {"type": "box", "center": list(map(float, center)), "size": list(map(float, size)),
            "frame": (np.eye(3) if frame is None else np.asarray(frame, float)).tolist()}


def cyl(base, axis, radius, height, removes=None):
    p = {"type": "cylinder", "base": list(map(float, base)), "axis": unit(axis).tolist(),
         "radius": float(radius), "height": float(height)}
    if removes is not None:
        p["removes"] = float(removes)
    return p


def sph(center, radius):
    return {"type": "sphere", "center": list(map(float, center)), "radius": float(radius)}


def tor(center, axis, major, minor):
    return {"type": "torus", "center": list(map(float, center)), "axis": unit(axis).tolist(),
            "major_radius": float(major), "minor_radius": float(minor)}


def ring_sector(r_in, r_out, height, angle_from, angle_to, z0=0.0):
    return {"type": "ring_sector", "center": [0.0, 0.0, float(z0)], "axis": Z.tolist(), "ref": [1.0, 0.0, 0.0],
            "r_in": float(r_in), "r_out": float(r_out), "height": float(height),
            "angle_from": float(angle_from), "angle_to": float(angle_to)}


def part(name, base, minus=()):
    return {"name": name, "base": base, "minus": list(minus)}


def radial_box(radius, size, z0, lean_deg=0.0, twist_deg=0.0):
    """Blade-like box centred at `radius` on the local x axis, from z0 upwards.
    size = [radial, tangential, axial]; lean rotates it about its own axial direction,
    twist about its own radial direction."""
    frame = np.eye(3)
    if twist_deg:
        frame = frame @ rotation([1.0, 0, 0], math.radians(twist_deg)).T
    if lean_deg:
        frame = frame @ rotation([0, 0, 1.0], math.radians(lean_deg)).T
    return box([radius, 0.0, z0 + size[2] / 2], size, frame)


def hub(name, radius, height, bore=None, z0=0.0, holes=()):
    """Cylinder on the axis, optionally with a bore and axial through-holes (radius, at_radius, angle_deg)."""
    minus = []
    if bore:
        minus.append(cyl([0, 0, z0 - 1.0], Z, bore, height + 2.0, removes=math.pi * bore ** 2 * height))
    for r, at, ang in holes:
        a = math.radians(ang)
        minus.append(cyl([at * math.cos(a), at * math.sin(a), z0 - 1.0], Z, r, height + 2.0,
                         removes=math.pi * r ** 2 * height))
    return part(name, cyl([0, 0, z0], Z, radius, height), minus)


def ring(name, r_in, r_out, height, z0=0.0, holes=()):
    return hub(name, r_out, height, bore=r_in, z0=z0, holes=holes)


def pattern(name, proto, count, angles_deg=None):
    """Copies of a prototype part rotated about the local z axis."""
    if angles_deg is None:
        angles_deg = [360.0 * k / count for k in range(count)]
    out = []
    for k, a in enumerate(angles_deg):
        p = transform_part(proto, rotation(Z, math.radians(a)), [0, 0, 0])
        p["name"] = f"{name}_{k:02d}"
        out.append(p)
    return out


def shift(prim, o):
    out = dict(prim)
    key = "base" if prim["type"] == "cylinder" else "center"
    out[key] = (np.asarray(prim[key], float) + o).tolist()
    return out


def move(p, offset):
    q = dict(p)
    q["base"] = shift(p["base"], offset)
    q["minus"] = [shift(h, offset) for h in p["minus"]]
    return q


def place(parts, axis_dir, origin):
    """Rotate the local frame so that local z becomes axis_dir, then shift by origin."""
    a = unit(axis_dir)
    v = np.cross(Z, a)
    s, c = np.linalg.norm(v), float(np.dot(Z, a))
    if s < 1e-15:
        Q = np.eye(3) if c > 0 else rotation([1.0, 0, 0], math.pi)
    else:
        Q = rotation(v / s, math.atan2(s, c))
    o = np.asarray(origin, float)
    return [move(transform_part(p, Q, [0, 0, 0]), o) for p in parts]


def jitter(parts, amount, seed):
    rng = np.random.default_rng(seed)
    out = []
    for p in parts:
        d = rng.normal(size=3)
        out.append(move(p, d * amount / np.linalg.norm(d)))
    return out


def tilt_about_radial(p, angle_deg_position, angle_rad, centre_radius, centre_z):
    """Turn a copy about its own radial line (through its box centre) by a small angle."""
    a = math.radians(angle_deg_position)
    radial = np.array([math.cos(a), math.sin(a), 0.0])
    centre = np.array([centre_radius * math.cos(a), centre_radius * math.sin(a), centre_z])
    q = transform_part(p, rotation(radial, angle_rad), centre)
    q["name"] = p["name"]
    return q


def with_step(p, **keys):
    """Mark a part's base primitive with STEP-construction keys (split faces, seam position)."""
    q = dict(p)
    q["base"] = dict(p["base"], **keys)
    return q


# ----------------------------------------------------------------------------- the cases
def case_example():
    parts = [hub("hub", 6.0, 8.0, bore=2.0)]
    parts += pattern("blade", part("blade", radial_box(10.0, [7.0, 1.2, 6.0], 1.0)), 8)
    return dict(parts=parts, axis=Z, origin=[0, 0, 0], tol=0.001, order=8,
                note="hub with a bore and eight straight blades about the z axis")


def case_c01():
    blades = pattern("blade", part("blade", radial_box(8.5, [6.0, 1.0, 8.0], 1.0)), 9)
    blades[4] = with_step(blades[4], split=0.37)
    parts = [hub("hub", 5.0, 10.0, bore=1.5)] + blades
    parts.append(part("shroud", tor([0, 0, 5.0], Z, 13.5, 0.6)))
    return dict(parts=parts, axis=[1.0, 2.0, 2.0], origin=[12.5, -4.0, 7.25], tol=0.001, order=9,
                note="nine blades, one with split faces, a hub and a toroidal shroud about a tilted, offset axis")


def case_c02():
    stator = ring("stator", 14.0, 16.0, 6.0, holes=[(0.5, 15.0, 0.0), (0.5, 15.0, 180.0)])
    parts = [hub("rotor", 6.0, 7.0), stator]      # taller rotor: no 2-fold axes across the axis
    parts += pattern("tooth", part("tooth", radial_box(12.3, [3.0, 1.5, 6.0], 0.0)), 12)
    parts += pattern("magnet", part("magnet", cyl([8.0, 0, 0], Z, 0.8, 6.0)), 8)
    return dict(parts=parts, axis=[0.0, 0.6, 0.8], origin=[3.0, 1.0, -2.0], tol=0.001, order=2,
                note="12 teeth and 8 magnets share order 4, but the stator's two bolt holes allow only 2")


def case_c03():
    tol = 0.002
    blades = []
    for k in range(10):
        z = 3.4 if k in (0, 5) else 4.4      # same hole, 1 mm lower on two opposite blades
        hole = cyl([10.5, -1.0, z], [0.0, 1.0, 0.0], 0.4, 2.0, removes=math.pi * 0.4 ** 2 * 1.2)
        b = part("blade", radial_box(9.0, [6.0, 1.2, 6.0], 1.0), [hole])
        b = transform_part(b, rotation(Z, math.radians(36.0 * k)), [0, 0, 0])
        b["name"] = f"blade_{k:02d}"
        blades.append(b)
    blades[3] = tilt_about_radial(blades[3], 108.0, 0.6 * tol / 3.0, 9.0, 4.0)
    parts = [hub("hub", 5.5, 8.0, bore=2.0)] + blades
    return dict(parts=parts, axis=[0.3, -0.2, 1.0], origin=[-6.0, 2.0, 1.5], tol=tol, order=2,
                note="ten drilled blades; two opposite ones have the hole 1 mm lower, and one blade is "
                     "turned by 0.6 x the tolerance: 2-fold")


def case_c04():
    balls = jitter(pattern("ball", part("ball", sph([10.0, 0, 0], 1.6)), 16), 0.0003, seed=4)
    parts = [part("inner_race", tor([0, 0, 0], Z, 7.6, 0.55)),
             part("outer_race", tor([0, 0, 0], Z, 12.4, 0.55))] + balls
    return dict(parts=parts, axis=[1.0, 0.0, 0.3], origin=[0.0, 5.0, 5.0], tol=0.001, order=16,
                note="16 balls between two races, each ball moved by 0.3 um: still 16-fold within 1 um")


def case_c05():
    tol = 0.001
    pins = pattern("pin", part("pin", cyl([10.0, 0, 0.5], Z, 0.8, 7.0)), 16)
    # pin 5 turned about its own radial line so that its ends move by 1.8 x the tolerance; its
    # volume and centroid do not change at all
    pins[5] = tilt_about_radial(pins[5], 22.5 * 5, 1.8 * tol / 3.5, 10.0, 4.0)
    parts = [hub("hub", 6.0, 8.6, bore=2.5)] + pins     # hub taller than the pins: no flip across the axis
    return dict(parts=parts, axis=[0.0, -1.0, 0.2], origin=[2.0, 2.0, 2.0], tol=tol, order=1, near_miss=16,
                note="16 round pins, one of them tilted so its ends move 1.8 x the tolerance (same volume and "
                     "centroid): no symmetry")


def case_c06():
    flange = hub("flange", 12.0, 2.0, holes=[(1.0, 8.0, 45.0 + 90.0 * k) for k in range(4)])
    studs = pattern("stud", part("stud", cyl([15.5, 0, 0], Z, 0.6, 6.0)), 6)
    studs[2] = with_step(studs[2], seam_deg=40.0)
    parts = [flange, hub("shaft", 3.0, 14.0, z0=2.0)] + studs
    return dict(parts=parts, axis=[-0.4, 0.5, 1.0], origin=[4.0, -3.0, 6.0], tol=0.001, order=2,
                note="a one-piece flange with four holes and six studs (one with its seam turned): the "
                     "flange limits the order to 2")


def case_c07():
    vanes = []
    for k in range(12):
        twist = 12.0 if k % 2 == 0 else -12.0
        p = part("vane", radial_box(9.0, [5.0, 0.8, 6.0], 0.5, twist_deg=twist))
        p = transform_part(p, rotation(Z, math.radians(30.0 * k)), [0, 0, 0])
        p["name"] = f"vane_{k:02d}"
        vanes.append(p)
    parts = [hub("hub", 5.5, 7.0, bore=1.8)] + vanes
    return dict(parts=parts, axis=[0.2, 1.0, -0.1], origin=[-1.0, 0.0, 9.0], tol=0.005, order=6,
                note="12 vanes twisted alternately +12 and -12 degrees: mirror images, so only 6-fold")


def case_c08():
    inner = pattern("blade", part("blade", radial_box(9.0, [6.0, 1.0, 5.0], 0.0, lean_deg=32.0)), 10)
    outer = pattern("vane", part("vane", radial_box(16.0, [4.0, 1.2, 5.0], 0.0, lean_deg=-24.0)), 10,
                    angles_deg=[36.0 * k + 15.5 for k in range(10)])
    parts = [hub("hub", 5.0, 5.0, bore=1.5), ring("casing", 19.0, 20.5, 5.0)] + inner + outer
    return dict(parts=parts, axis=[0.5, 0.5, 0.7], origin=[1.0, 1.0, 1.0], tol=0.001, order=10,
                note="two leaning rows leave only a narrow angular gap for the sector boundaries")


def case_c09():
    angles = [a + 120.0 * k for k in range(3) for a in (0.0, 27.0, 61.0, 95.0)]
    blades = pattern("blade", part("blade", radial_box(9.0, [6.0, 1.0, 6.0], 0.5)), 12, angles_deg=angles)
    blades[1] = with_step(blades[1], split=0.5)
    blades[6] = with_step(blades[6], split=0.22)
    parts = [hub("hub", 5.5, 7.0, bore=2.0)] + blades
    return dict(parts=parts, axis=[0.1, 0.0, 1.0], origin=[2.0, -1.0, 0.0], tol=0.001, order=3,
                note="12 blades spaced unevenly in a pattern that repeats every 120 degrees; two have split faces")


def case_c10():
    blades = []
    for k in range(30):
        lean = 8.0 if k % 2 == 0 else 8.6    # identical blades, every other one leaning 0.6 degrees more
        p = part("blade", radial_box(12.0, [8.0, 0.6, 10.0], 1.0, lean_deg=lean))
        p = transform_part(p, rotation(Z, math.radians(12.0 * k)), [0, 0, 0])
        p["name"] = f"blade_{k:02d}"
        blades.append(p)
    parts = [hub("hub", 7.5, 12.0, bore=3.0), ring("shroud", 16.6, 17.6, 12.0)] + blades
    return dict(parts=parts, axis=[1.0, -1.0, 0.5], origin=[10.0, 10.0, -5.0], tol=0.0005, order=15,
                note="30 identical thin blades, alternate ones leaning 0.6 degrees more: 15-fold")


def case_c11():
    blades = pattern("blade", part("blade", radial_box(9.0, [6.0, 1.2, 6.0], 0.5)), 7)
    parts = [hub("hub", 5.5, 7.0, bore=2.0)] + blades
    parts.append(part("bracket", box([0.0, -16.0, 3.5], [3.0, 2.0, 7.0])))
    return dict(parts=parts, axis=[0.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0], tol=0.001, order=1,
                note="seven blades and an off-axis bracket: no symmetry, the sector is the whole assembly")


def case_c12():
    blades = pattern("blade", part("blade", radial_box(10.9, [16.0, 3.0, 0.6], 2.7, twist_deg=20.0)), 2)
    parts = [hub("hub", 2.5, 10.0, bore=1.0)] + blades
    return dict(parts=parts, axis=[0.6, 0.0, 0.8], origin=[-3.0, 4.0, 0.0], tol=0.001, order=2,
                note="a two-blade propeller: the shaft axis is the middle principal axis of inertia")


def case_c13():
    # Hub height chosen so that the assembly's inertia is the same about every axis through its
    # centroid (closed-form box and cylinder inertia, bisection on the axial/transverse ratio).
    blades = pattern("blade", part("blade", radial_box(8.0, [6.0, 1.0, 4.0], 0.5)), 5)
    parts = [hub("hub", 4.0, 11.075398432144464, bore=1.2)] + blades
    return dict(parts=parts, axis=[0.3, 0.8, -0.5], origin=[5.0, -2.0, 3.0], tol=0.001, order=5,
                note="five blades on a long hub whose inertia is the same about every axis")


def case_c14():
    wheel = hub("wheel", 14.0, 3.0, bore=3.0, holes=[(0.9, 10.0, 360.0 * k / 17) for k in range(17)])
    parts = [wheel, hub("shaft", 2.5, 12.0, z0=-4.5), ring("spacer", 4.0, 6.0, 2.0, z0=3.2)]
    return dict(parts=parts, axis=[-0.3, 0.4, 0.86], origin=[1.0, 2.0, 3.0], tol=0.001, order=17,
                note="a one-piece wheel with 17 holes on a shaft with a spacer: no copies, 17-fold")


def case_c15():
    blades = pattern("blade", part("blade", radial_box(9.0, [5.0, 1.0, 5.0], 1.0)), 12)
    hub_part = hub("hub", 5.5, 7.0, bore=1.5, holes=[(0.4, 3.5, 120.0 * k) for k in range(3)])
    cover = ring("cover", 2.0, 12.0, 1.0, z0=7.5, holes=[(0.5, 8.0, 45.0 + 90.0 * k) for k in range(4)])
    parts = [hub_part, cover] + blades
    return dict(parts=parts, axis=[0.0, 0.8, 0.6], origin=[-4.0, 0.0, 2.0], tol=0.001, order=1,
                note="12 blades, a hub with three holes and a cover with four: no common rotation")


def case_c16():
    slit = math.degrees(0.02 / 15.0)        # 0.02 mm wide at the inner radius
    segs = pattern("segment", part("segment", ring_sector(15.0, 18.0, 6.0, slit / 2, 45.0 - slit / 2)), 8)
    magnets = pattern("magnet", part("magnet", radial_box(10.5, [2.0, 1.0, 6.0], 0.0)), 24,
                      angles_deg=[10.0 + 15.0 * k for k in range(24)])
    parts = [hub("rotor", 8.0, 6.0)] + segs + magnets
    return dict(parts=parts, axis=[0.7, -0.2, 0.5], origin=[-2.0, 3.0, 1.0], tol=0.0005, order=8,
                note="eight stator segments with 0.02 mm slits around 24 magnets: the boundaries must "
                     "pass through the slits")


def case_c17():
    tol = 0.002
    blades = pattern("blade", part("blade", radial_box(9.5, [6.0, 1.1, 6.0], 1.0)), 12)
    blades[2] = with_step(blades[2], split=0.3)
    blades[7] = with_step(blades[7], split=0.61)
    blades[9] = tilt_about_radial(blades[9], 270.0, 0.6 * tol / 3.0, 9.5, 4.0)
    pins = pattern("pin", part("pin", cyl([13.0, 0, 2.5], Z, 0.5, 3.0)), 12,
                   angles_deg=[15.0 + 30.0 * k for k in range(12)])
    pins[6] = with_step(pins[6], seam_deg=70.0)
    pins[11] = move(pins[11], 0.5 * tol * unit([0.3, -0.8, 0.5]))
    parts = [hub("hub", 6.0, 8.0, bore=2.0)] + blades + pins
    return dict(parts=parts, axis=[0.5, 0.5, -0.7], origin=[0.0, -5.0, 2.0], tol=tol, order=12,
                note="12 blades (two with split faces, one turned by 0.6 x the tolerance) and 12 pins (one "
                     "with its seam turned, one moved by 0.5 x the tolerance): 12-fold")


CASES = {
    "example": case_example,
    "c01_tilted_axis": case_c01,
    "c02_bolted_stator": case_c02,
    "c03_marked_blades": case_c03,
    "c04_ball_jitter": case_c04,
    "c05_one_pin_tilted": case_c05,
    "c06_flange_holes": case_c06,
    "c07_mirror_vanes": case_c07,
    "c08_narrow_gap": case_c08,
    "c09_uneven_period": case_c09,
    "c10_thirty_blades": case_c10,
    "c11_no_symmetry": case_c11,
    "c12_propeller": case_c12,
    "c13_round_inertia": case_c13,
    "c14_one_piece_wheel": case_c14,
    "c15_hole_patterns": case_c15,
    "c16_segment_slits": case_c16,
    "c17_mixed_copies": case_c17,
}


def build(name):
    spec = CASES[name]()
    spec["parts"] = place(spec["parts"], spec["axis"], spec["origin"])
    spec["axis"] = unit(spec["axis"]).tolist()
    spec["name"] = name
    return spec
