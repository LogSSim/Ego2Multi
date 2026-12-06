"""Build the D435 moving bracket for the existing ZED Mini V7 head ring."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parent
V7_ROOT = ROOT.parent / "zed_mini"
SPEC = importlib.util.spec_from_file_location("zed_v7_mount", V7_ROOT / "build_mount.py")
V7 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(V7)
BASE = V7.BASE
CONFIG = json.loads((V7_ROOT / "design.json").read_text())
CONFIG.update(
    camera_back_y=38.5,
    camera_center_z=24.0,
    camera_size_mm=[90.0, 25.0, 25.0],
    camera_hole_pitch_mm=45.0,
    camera_bore_diameter_mm=3.6,
    camera_pad_thickness_mm=3.2,
    camera_screw_length_mm=6.0,
    camera_washer_thickness_mm=0.5,
)
PART = "d435_camera_tilt_cradle.stl"
CAMERA_REAR = CONFIG["camera_back_y"]
CAMERA_HEIGHT = CONFIG["camera_center_z"]
HOLE_CENTERS = [-CONFIG["camera_hole_pitch_mm"] / 2, CONFIG["camera_hole_pitch_mm"] / 2]
SEAT = CAMERA_REAR - CONFIG["camera_pad_thickness_mm"]


def make_design():
    original = V7.make_design(CONFIG)
    original_cradle = original["camera_tilt_cradle"]["children"]
    moving_disc = original_cradle[0]["children"][0]
    pivot_bore = original_cradle[1]
    stem = BASE.box([5, 29.5, 9.5], [6, 16, 23], 1.0)
    shoulder = BASE.box([4, 34.3, 20], [19, 5.6, 13], 1.3)
    beam = BASE.box([0, 34.9, CAMERA_HEIGHT], [60, 5.8, 14], 1.2)
    pads = []
    cuts = [pivot_bore]
    for x in HOLE_CENTERS:
        pads.append(BASE.cylinder([x, CAMERA_REAR - 2.3, CAMERA_HEIGHT], 5.5, 4.6, "y"))
        cuts.append(BASE.cylinder([x, SEAT - 6, CAMERA_HEIGHT], 4.3, 12, "y"))
        cuts.append(BASE.cylinder(
            [x, CAMERA_REAR, CAMERA_HEIGHT], CONFIG["camera_bore_diameter_mm"] / 2, 20, "y"
        ))
    bracket = BASE.difference(BASE.union(moving_disc, stem, shoulder, beam, *pads), *cuts)
    width, depth, height = CONFIG["camera_size_mm"]
    return {
        "head_base": original["head_base"],
        "camera_tilt_cradle": bracket,
        "camera": BASE.box([0, CAMERA_REAR + depth / 2, CAMERA_HEIGHT], [width, depth, height], 5.0),
    }


def build_cradle_mesh(nodes, spacing=0.25):
    # Match the V7 sampling origin around the moving disc.
    return BASE.sample_mesh(nodes["camera_tilt_cradle"], [[-42, 9, -24], [42, 50, 34]], spacing)


def rotate(points, angle):
    return V7.rotate_pitch(points, angle, CONFIG)


def surface_box(lower, upper, spacing=2):
    lower, upper = np.asarray(lower), np.asarray(upper)
    box = trimesh.creation.box(upper - lower)
    box.apply_translation((upper + lower) / 2)
    vertices, _ = trimesh.remesh.subdivide_to_size(box.vertices, box.faces, max_edge=spacing)
    return vertices


def axial_samples(axis, x, y, z, radius, lower, upper, inner=0):
    transverse = [y, z] if axis == "x" else [x, z]
    points = BASE.cylinder_samples(transverse, radius, lower, upper, inner)
    return points[:, [2, 0, 1]] if axis == "x" else points[:, [0, 2, 1]]


def check_hardware(nodes):
    bolt_seat = -CONFIG["disc_thickness"] - CONFIG["pivot_washer_thickness"]
    nut_seat = -bolt_seat
    py, pz = CONFIG["pivot_y"], CONFIG["pivot_z"]
    m6 = np.vstack([
        axial_samples("x", 0, py, pz, 3, bolt_seat, bolt_seat + CONFIG["pivot_screw_length"]),
        axial_samples("x", 0, py, pz, 5, bolt_seat - 6, bolt_seat),
        axial_samples("x", 0, py, pz, 6, bolt_seat, -8, 3.2),
        axial_samples("x", 0, py, pz, 6, 8, nut_seat, 3.2),
        axial_samples("x", 0, py, pz, 10 / np.sqrt(3), nut_seat, nut_seat + 5),
    ])
    m6_tools = np.vstack([
        axial_samples("x", 0, py, pz, 2.5, -65, bolt_seat - 6),
        axial_samples("x", 0, py, pz, 8, -100, -65),
        axial_samples("x", 0, py, pz, 8, nut_seat, 40),
    ])
    washer_bottom = SEAT - CONFIG["camera_washer_thickness_mm"]
    tip = washer_bottom + CONFIG["camera_screw_length_mm"]
    m3 = []
    m3_tools = []
    for x in HOLE_CENTERS:
        m3.extend([
            axial_samples("y", x, 0, CAMERA_HEIGHT, 1.5, washer_bottom, tip),
            axial_samples("y", x, 0, CAMERA_HEIGHT, 3.5, washer_bottom, SEAT, 1.6),
            axial_samples("y", x, 0, CAMERA_HEIGHT, 2.75, washer_bottom - 3, washer_bottom),
        ])
        m3_tools.extend([
            axial_samples("y", x, 0, CAMERA_HEIGHT, 2.0, washer_bottom - 63, washer_bottom - 3),
            axial_samples("y", x, 0, CAMERA_HEIGHT, 8.0, washer_bottom - 100, washer_bottom - 63),
        ])
    m3 = np.vstack(m3)
    m3_tools = np.vstack(m3_tools)
    cases = []
    for angle in CONFIG["checked_pitch_degrees"]:
        local_m6 = rotate(np.vstack([m6, m6_tools]), -angle)
        world_m3 = rotate(np.vstack([m3, m3_tools]), angle)
        clearances = {
            "m6_hardware_to_cradle_mm": float(V7.field(nodes["camera_tilt_cradle"], local_m6[:len(m6)]).min()),
            "m6_tool_to_cradle_mm": float(V7.field(nodes["camera_tilt_cradle"], local_m6[len(m6):]).min()),
            "m6_tool_and_hardware_to_camera_mm": float(V7.field(nodes["camera"], local_m6).min()),
            "m3_hardware_to_cradle_mm": float(V7.field(nodes["camera_tilt_cradle"], m3).min()),
            "m3_tool_to_cradle_mm": float(V7.field(nodes["camera_tilt_cradle"], m3_tools).min()),
            "m3_tool_and_hardware_to_base_mm": float(V7.field(nodes["head_base"], world_m3).min()),
        }
        if min(clearances.values()) < -0.08:
            raise ValueError(f"Fastener or tool collision at {angle}°: {clearances}")
        cases.append({"pitch_degrees": angle, **clearances})
    return cases


def check_assembly(nodes, mesh):
    base_path = V7_ROOT / "assembly_meshes" / "head_base_preview.stl"
    base_mesh = trimesh.load_mesh(base_path)
    # Use the full-resolution fixed disc where the original serrations mesh.
    fixed_coupon_path = V7_ROOT / "assembly_meshes" / "hinge_fixed_coupon.stl"
    coupon_vertices = trimesh.load_mesh(fixed_coupon_path).vertices
    base_vertices = np.vstack([base_mesh.vertices[base_mesh.vertices[:, 1] > 3][::2], coupon_vertices[::2]])
    moving_vertices = mesh.vertices[::2]
    width, depth, height = CONFIG["camera_size_mm"]
    camera_lower = [-width / 2 - 0.25, CAMERA_REAR, CAMERA_HEIGHT - height / 2 - 0.25]
    camera_upper = [width / 2 + 0.25, CAMERA_REAR + depth + 0.55, CAMERA_HEIGHT + height / 2 + 0.25]
    package = surface_box(camera_lower, camera_upper)
    cable_envelopes = np.vstack([
        surface_box([left, CAMERA_REAR - 4, CAMERA_HEIGHT - 7],
                    [right, CAMERA_REAR + depth + 4, CAMERA_HEIGHT + 7])
        for left, right in [(-80, -44), (44, 80)]
    ])
    local_gap = float(V7.field(BASE.box(
        (np.array(camera_lower) + camera_upper) / 2, np.subtract(camera_upper, camera_lower)
    ), mesh.vertices).min())
    cable_to_bracket = float(V7.field(nodes["camera_tilt_cradle"], cable_envelopes).min())
    if local_gap < -0.08 or cable_to_bracket < 0:
        raise ValueError(f"Camera or side plug envelope hits the bracket: {local_gap}, {cable_to_bracket}")
    checks = {}
    for name, angles, shift in [
        ("locked", CONFIG["checked_pitch_degrees"], 0),
        ("released", range(46), CONFIG["pivot_release_distance"]),
    ]:
        separation = np.array([shift, 0, 0])
        cases = []
        for angle in angles:
            moving_world = rotate(moving_vertices, angle) + separation
            base_local = rotate(base_vertices - separation, -angle)
            part_gap = float(min(V7.field(nodes["head_base"], moving_world).min(),
                                 V7.field(nodes["camera_tilt_cradle"], base_local).min()))
            camera_gap = float(V7.field(nodes["head_base"], rotate(package, angle) + separation).min())
            cable_gap = float(V7.field(nodes["head_base"], rotate(cable_envelopes, angle) + separation).min())
            if part_gap < -0.12 or min(camera_gap, cable_gap) < 0:
                raise ValueError(f"{name} clearance at {angle}°: {part_gap}, {camera_gap}, {cable_gap}")
            cases.append({"pitch_degrees": angle, "parts_mm": part_gap,
                          "camera_to_base_mm": camera_gap, "side_plug_envelopes_to_base_mm": cable_gap})
        checks[name] = cases
    return {"camera_to_cradle_mm": local_gap, "side_plug_envelopes_to_cradle_mm": cable_to_bracket, **checks}


def verify_export(path):
    mesh = trimesh.load_mesh(path)
    count = len(mesh.split(only_watertight=False))
    if (not mesh.is_watertight or not mesh.is_winding_consistent or count != 1
            or mesh.volume <= 0 or mesh.area_faces.min() <= 0 or abs(mesh.bounds[0, 2]) > 1e-5):
        raise ValueError("Export must be a single, closed solid on the print plane")
    return {"watertight": mesh.is_watertight, "components": count, "triangles": len(mesh.faces),
            "print_dimensions_mm": mesh.extents.round(3).tolist(), "volume_cm3": mesh.volume / 1000}


def main():
    nodes = make_design()
    mesh = build_cradle_mesh(nodes)
    protrusion = CONFIG["camera_screw_length_mm"] - CONFIG["camera_washer_thickness_mm"] - CONFIG["camera_pad_thickness_mm"]
    if not 0 < protrusion < 3:
        raise ValueError("M3 screws exceed the D435 thread insertion limit")
    report = {
        "base": V7_ROOT.name + "/head_base.stl",
        "camera_nominal_screw_insertion_mm": round(protrusion, 3),
        "side_plug_envelope_description": "Symmetric straight plug space at both ends; not a cable bend check.",
        "hardware": check_hardware(nodes),
        "assembly": check_assembly(nodes, mesh),
    }
    temporary = ROOT / ".d435_cradle.tmp.stl"
    try:
        V7.export_stl(V7.print_orientation(mesh, "camera_tilt_cradle"), temporary)
        report["stl"] = verify_export(temporary)
        temporary.replace(ROOT / PART)
    finally:
        temporary.unlink(missing_ok=True)
    (ROOT / "geometry_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["stl"], indent=2))


if __name__ == "__main__":
    main()
