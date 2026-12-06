from __future__ import annotations

import argparse
import importlib.util
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.special import ellipe


ROOT = Path(__file__).resolve().parent
BASE_SPEC = importlib.util.spec_from_file_location("base_open_ring_builder", ROOT / "base_open_ring_builder.py")
BASE = importlib.util.module_from_spec(BASE_SPEC)
BASE_SPEC.loader.exec_module(BASE)
ORIGINAL_FIELD = BASE.field


def ring_dimensions(config):
    ratio = config["inner_axis_ratio"]
    reference_long = config["inner_perimeter"] / (4 * ellipe(1 - ratio**2))
    increase = config["diameter_increase_mm"] / 2
    return ratio * reference_long + increase, reference_long + increase


def ring_node(config, height):
    short_axis, long_axis = ring_dimensions(config)
    return {"kind": "open_ring", "axes": [short_axis, long_axis], "center_y": -long_axis,
            "height": height, "wall": config["ring_wall"], "radius": config["ring_edge_radius"],
            "gap": config["rear_gap"], "corner": min(config["end_corner_radius"], height / 2 - 0.25)}


def tooth_height(points, node):
    radial_y = points[..., 1] - node["center"][1]
    radial_z = points[..., 2] - node["center"][2]
    radius = np.hypot(radial_y, radial_z)
    angle = np.arctan2(radial_z, radial_y)
    phase = np.mod(angle * node["teeth"] / (2 * math.pi), 1)
    triangle = 1 - 2 * np.abs(phase - 0.5)
    profile = np.clip(1.15 * triangle + (0.06 if node["moving"] else -0.08), 0, 1)
    taper = np.minimum(np.clip(radius - 5, 0, 1), np.clip(14 - radius, 0, 1))
    return node["tooth_height"] * profile * taper


def field(node, points, cache=None):
    if node["kind"] != "toothed_disc":
        return ORIGINAL_FIELD(node, points, cache)
    offset = points - np.asarray(node["center"])
    radial = np.hypot(offset[..., 1], offset[..., 2])
    face = tooth_height(points, node)
    lower, upper = (-0.6, node["thickness"]) if node["moving"] else (-node["thickness"], node["tooth_height"])
    delta = np.stack([radial - (node["radius"] - 0.6), np.abs(offset[..., 0] - (lower + upper) / 2) - ((upper - lower) / 2 - 0.6)], axis=-1)
    rounded = BASE.rounded_intersection(delta, 0.6)
    face_distance = face - offset[..., 0] if node["moving"] else offset[..., 0] - face
    return np.maximum(rounded, face_distance)


BASE.field = field


def make_design(config):
    short_axis, long_axis = ring_dimensions(config)
    pivot = [0, config["pivot_y"], config["pivot_z"]]
    hole = BASE.cylinder(pivot, config["pivot_hole_diameter"] / 2, 40, "x")
    fixed_disc = {"kind": "toothed_disc", "center": pivot, "radius": config["pivot_radius"],
                  "thickness": config["disc_thickness"], "teeth": config["pivot_teeth"],
                  "tooth_height": config["tooth_height"], "moving": False}
    moving_disc = {**fixed_disc, "moving": True}
    ring = ring_node(config, config["ring_height"])
    bore = {"kind": "head_bore", "axes": [short_axis, long_axis], "center_y": -long_axis}
    root_pad = BASE.box([-5, 0, -1], [34, 10, 30], 1.5)
    arm = BASE.box([-5, 10, -3], [6, 28, 22], 1.5)
    base = BASE.difference(BASE.union(ring, root_pad, arm, fixed_disc), bore, hole)
    bottom = config["tray_bottom_z"]
    top = bottom + config["tray_thickness"]
    tray = BASE.box([0, config["tray_back_y"] + config["tray_depth"] / 2, bottom + config["tray_thickness"] / 2], [config["tray_width"], config["tray_depth"], config["tray_thickness"]], 0.6)
    lip = BASE.box([0, config["camera_back_y"] - 1.5, top + config["rear_lip_height"] / 2 - 1], [config["tray_width"], 3, config["rear_lip_height"] + 2], 0.6)
    stem = BASE.box([5, config["pivot_y"] + 2, 7], [6, 16, 16], 1.0)
    slots = [BASE.capsule([side * config["camera_hole_pitch"] / 2, config["camera_back_y"] + config["camera_hole_from_rear"], top], config["camera_slot_length"], config["camera_slot_width"], 20) for side in [-1, 1]]
    cradle = BASE.difference(BASE.union(moving_disc, stem, tray, lip), hole, *slots)
    return {"head_base": base, "camera_tilt_cradle": cradle,
            "head_fit_ring": ring_node(config, config["fit_ring_height"]),
            "hinge_fixed_coupon": BASE.difference(fixed_disc, hole),
            "hinge_moving_coupon": BASE.difference(moving_disc, hole)}


def rotate_pitch(points, angle, config):
    return BASE.untilt_points(np.asarray(points), -angle, np.array([0, config["pivot_y"], config["pivot_z"]]))


def print_orientation(mesh, name):
    result = mesh.copy()
    if name in {"camera_tilt_cradle", "hinge_moving_coupon"}:
        result.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    elif name == "hinge_fixed_coupon":
        result.apply_transform(trimesh.transformations.rotation_matrix(-math.pi / 2, [0, 1, 0]))
    result.apply_translation([-result.bounds[:, 0].mean(), -result.bounds[:, 1].mean(), -result.bounds[0, 2]])
    return result


def export_stl(mesh, destination):
    result = trimesh.Trimesh(vertices=mesh.vertices.astype(np.float32), faces=mesh.faces, process=True)
    result.update_faces(result.nondegenerate_faces(height=1e-8))
    result.update_faces(result.unique_faces())
    result.remove_unreferenced_vertices()
    if not result.is_watertight or not result.is_winding_consistent or result.volume <= 0:
        raise ValueError(f"Invalid STL precision mesh: {destination.name}")
    result.export(destination)


def validate_print_exports(names):
    results = {}
    for name in names:
        directory = ROOT if name in {"head_base", "camera_tilt_cradle"} else ROOT / "optional_fit_checks"
        mesh = trimesh.load(directory / f"{name}.stl", force="mesh")
        components = len(mesh.split(only_watertight=False))
        if not mesh.is_watertight or not mesh.is_winding_consistent or mesh.volume <= 0 or components != 1:
            raise ValueError(f"Invalid exported print mesh: {name}")
        if abs(mesh.bounds[0, 2]) > 1e-5 or mesh.area_faces.min() <= 0:
            raise ValueError(f"Invalid print floor or degenerate faces: {name}")
        results[name] = {"watertight": True, "connected_components": components,
                         "triangles": len(mesh.faces), "print_dimensions_mm": mesh.extents.tolist(),
                         "minimum_z_mm": float(mesh.bounds[0, 2])}
    return results


def camera_mesh(config):
    top = config["tray_bottom_z"] + config["tray_thickness"]
    body = trimesh.creation.box([125.2, 14.44, 26.6])
    body.apply_translation([0, config["camera_back_y"] + 7.22, top + 13.3])
    components = [body]
    for center_x in [-22.75, 40.25]:
        lens = trimesh.creation.cylinder(radius=10.3, height=15.81, sections=48)
        lens.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        lens.apply_translation([center_x, config["camera_back_y"] + 22.345, top + 13.3])
        components.append(lens)
    camera = trimesh.util.concatenate(components)
    vertices, faces = trimesh.remesh.subdivide_to_size(camera.vertices, camera.faces, max_edge=2.5, max_iter=7)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


def camera_node(config):
    top = config["tray_bottom_z"] + config["tray_thickness"]
    back = config["camera_back_y"]
    body = BASE.box([0, back + 7.22, top + 13.3], [125.2, 14.44, 26.6])
    lenses = [BASE.cylinder([center_x, back + 22.345, top + 13.3], 10.3, 15.81, "y") for center_x in [-22.75, 40.25]]
    return BASE.union(body, *lenses)


def assembly_field(nodes, points, angle, config):
    local_points = rotate_pitch(points, -angle, config)
    return np.minimum(field(nodes["head_base"], points), field(nodes["camera_tilt_cradle"], local_points))


def hardware_access(nodes, config):
    bottom = config["tray_bottom_z"]
    bearing = bottom - 0.4
    results = []
    for angle in config["checked_pitch_degrees"]:
        for center_x in [-28, 28]:
            center_y = config["camera_back_y"] + config["camera_hole_from_rear"]
            screw = BASE.cylinder_samples([center_x, center_y], 1, bearing, bearing + 6)
            head = BASE.cylinder_samples([center_x, center_y], 2, bearing - 2, bearing)
            washer = BASE.cylinder_samples([center_x, center_y], 2.5, bearing, bottom, 1.1)
            hardware = np.vstack([screw, head, washer])
            swept_gap = math.inf
            for travel in np.linspace(0, 70, 71):
                points = rotate_pitch(hardware - [0, 0, travel], angle, config)
                swept_gap = min(swept_gap, float(np.min(assembly_field(nodes, points, angle, config))))
            shaft = BASE.cylinder_samples([center_x, center_y], 2, bearing - 62, bearing - 2)
            handle = BASE.cylinder_samples([center_x, center_y], 8, bearing - 100, bearing - 62)
            tool_gap = float(np.min(assembly_field(nodes, rotate_pitch(np.vstack([shaft, handle]), angle, config), angle, config)))
            results.append({"pitch_degrees": angle, "screw_x_mm": center_x, "hardware_sweep_clearance_mm": swept_gap, "tool_clearance_mm": tool_gap})
            if swept_gap < -0.08 or tool_gap < 0:
                raise ValueError(f"M2 access blocked: {results[-1]}")
    return results


def pivot_hardware_access(nodes, config):
    def surface(radius, lower, upper, inner=0):
        points = BASE.cylinder_samples([0, 0], radius, lower, upper, inner)
        return np.column_stack([points[:, 2], points[:, 0] + config["pivot_y"], points[:, 1] + config["pivot_z"]])

    thickness = config["disc_thickness"]
    washer_thickness = config["pivot_washer_thickness"]
    washer_outer_radius = config["pivot_washer_outer_diameter"] / 2
    washer_inner_radius = config["pivot_washer_inner_diameter"] / 2
    bearing = -thickness - washer_thickness
    head_end = bearing - config["pivot_head_height"]
    nut_start = thickness + washer_thickness
    nut_end = nut_start + config["pivot_nut_thickness"]
    hardware = np.vstack([
        surface(config["pivot_screw_diameter"] / 2, bearing, bearing + config["pivot_screw_length"]),
        surface(config["pivot_head_diameter"] / 2, head_end, bearing),
        surface(washer_outer_radius, bearing, -thickness, washer_inner_radius),
        surface(washer_outer_radius, thickness, nut_start, washer_inner_radius),
        surface(config["pivot_nut_across_flats"] / math.sqrt(3), nut_start, nut_end),
    ])
    driver = np.vstack([
        surface(config["pivot_driver_diameter"] / 2, -65, head_end),
        surface(config["pivot_driver_handle_diameter"] / 2, -100, -65),
    ])
    nut_socket = surface(config["pivot_nut_socket_outer_diameter"] / 2, nut_start, 40)
    results = []
    for angle in config["checked_pitch_degrees"]:
        hardware_gap = float(np.min(assembly_field(nodes, hardware, angle, config)))
        tool_gap = float(np.min(assembly_field(nodes, np.vstack([driver, nut_socket]), angle, config)))
        camera_gap = float(np.min(field(camera_node(config), rotate_pitch(np.vstack([hardware, driver, nut_socket]), -angle, config))))
        if min(hardware_gap, tool_gap, camera_gap) < -0.08:
            raise ValueError(f"M6 hardware/tool interference: {angle}, {hardware_gap}, {tool_gap}, {camera_gap}")
        results.append({"pitch_degrees": angle, "hardware_clearance_mm": hardware_gap, "tool_clearance_mm": tool_gap, "camera_clearance_mm": camera_gap})
    return {"assumptions": "M6 socket head OD10 height6; washers OD12 ID6.4 thickness1.6; nut AF10 height5; hex driver OD5 with OD16 handle, 10mm nut socket assumed OD16", "cases": results}


def validate(meshes, nodes, config):
    short_axis, long_axis = ring_dimensions(config)
    report = {"revision": config["revision"], "units": "mm", "formal_printed_part_count": 2,
              "inner_diameters_mm": [2 * short_axis, 2 * long_axis], "diameter_increase_mm": config["diameter_increase_mm"],
              "reference_complete_ellipse_perimeter_mm": float(4 * long_axis * ellipe(1 - (short_axis / long_axis)**2)),
              "physical_fit_test": False, "physical_load_test": False, "comfort_verified": False,
              "parts": {}, "locked_angle_checks": [], "unlocked_sweep_checks": []}
    for name, mesh in meshes.items():
        components = len(mesh.split(only_watertight=False))
        if not mesh.is_watertight or not mesh.is_winding_consistent or components != 1 or mesh.volume <= 0:
            raise ValueError(f"Invalid mesh: {name}")
        report["parts"][name] = {"watertight": True, "connected_components": components,
                                "triangles": len(mesh.faces), "assembly_bounds_mm": mesh.bounds.tolist(),
                                "print_bounds_mm": print_orientation(mesh, name).bounds.tolist(), "volume_mm3": float(mesh.volume)}
    base_points = meshes["head_base"].vertices
    base_points = base_points[base_points[:, 1] > -10][::2]
    cradle_points = meshes["camera_tilt_cradle"].vertices[::2]
    camera_points = camera_mesh(config).vertices
    cradle_camera_gap = float(np.min(field(camera_node(config), meshes["camera_tilt_cradle"].vertices)))
    head_clearance = float(np.min(BASE.ellipse_distance(meshes["head_base"].vertices, [short_axis, long_axis], -long_axis)))
    if cradle_camera_gap < -0.08 or head_clearance < -0.08:
        raise ValueError(f"Camera or head intrusion: {cradle_camera_gap}, {head_clearance}")
    report["camera_cradle_clearance_mm"] = cradle_camera_gap
    report["head_opening_clearance_mm"] = head_clearance
    for angle in config["checked_pitch_degrees"]:
        moved = rotate_pitch(cradle_points, angle, config)
        inverse = rotate_pitch(base_points, -angle, config)
        clearance = float(min(np.min(field(nodes["head_base"], moved)), np.min(field(nodes["camera_tilt_cradle"], inverse))))
        camera_gap = float(np.min(field(nodes["head_base"], rotate_pitch(camera_points, angle, config))))
        record = {"pitch_degrees": angle, "part_clearance_mm": clearance, "camera_to_base_clearance_mm": camera_gap}
        report["locked_angle_checks"].append(record)
        if clearance < -0.12 or camera_gap < -0.08:
            raise ValueError(f"Locked interference: {record}")
    release = config["pivot_release_distance"]
    for angle in np.arange(0, 46, 1):
        moved = rotate_pitch(cradle_points, angle, config) + [release, 0, 0]
        inverse = rotate_pitch(base_points - [release, 0, 0], -angle, config)
        clearance = float(min(np.min(field(nodes["head_base"], moved)), np.min(field(nodes["camera_tilt_cradle"], inverse))))
        camera_gap = float(np.min(field(nodes["head_base"], rotate_pitch(camera_points, angle, config) + [release, 0, 0])))
        if clearance < -0.12 or camera_gap < -0.08:
            raise ValueError(f"Unlocked interference: {angle}: {clearance}")
        report["unlocked_sweep_checks"].append({"pitch_degrees": int(angle), "axial_separation_mm": release, "part_clearance_mm": clearance, "camera_clearance_mm": camera_gap})
    vertices = meshes["head_base"].vertices
    rear = vertices[vertices[:, 1] < -long_axis]
    gap = float(rear[rear[:, 0] > 0, 0].min() - rear[rear[:, 0] < 0, 0].max())
    if abs(gap - config["rear_gap"]) > 0.2:
        raise ValueError(f"Rear gap incorrect: {gap}")
    report["rear_gap_mm"] = gap
    centers = meshes["head_base"].triangles_center
    rear_faces = meshes["head_base"].faces[centers[:, 1] < -long_axis]
    rear_face_x = vertices[rear_faces, 0]
    if np.any((rear_face_x.min(axis=1) < 0) & (rear_face_x.max(axis=1) > 0)):
        raise ValueError("Unexpected bridge across rear opening")
    report["camera_hardware_access"] = hardware_access(nodes, config)
    report["pivot_hardware_access"] = pivot_hardware_access(nodes, config)
    disc_span = 2 * config["disc_thickness"]
    washer_span = 2 * config["pivot_washer_thickness"]
    projection = config["pivot_screw_length"] - disc_span - washer_span - config["pivot_nut_thickness"]
    if projection - release < 0:
        raise ValueError("Pivot bolt too short to retain full nut engagement during adjustment")
    report["m6_stack"] = {"disc_outer_span_mm": disc_span, "washers_total_mm": washer_span,
                          "hex_nut_thickness_mm": config["pivot_nut_thickness"],
                          "bolt_length_mm": config["pivot_screw_length"], "nominal_thread_projection_mm": projection,
                          "projection_after_release_mm": projection - release, "release_distance_mm": release,
                          "hole_diameter_mm": config["pivot_hole_diameter"],
                          "nut": "external ordinary M6 hex nut, nominal AF10, no captive pocket"}
    report["limitations"] = ["No physical load, retention, slip torque, fatigue or comfort tests.",
                             "15 degree detents only; release the faces by 2 mm before rotating; no mechanical range stops.",
                             "Serrations are implicit sampled geometry with nominal 1.2 mm tooth height and flank clearance.",
                             "Camera M2 engagement must be measured and kept at or below 2.3 mm.",
                             "Original 500 mm reference ellipse restored; actual head grip requires a fit and stability check.",
                             "Geometry checks do not cover fingers, actual tools, cable routing or optical field of view."]
    return report


def bundle():
    archive = ROOT / "zed_mini_adjustable_open_ring_50cm_v7.zip"
    allowed = {".py", ".json", ".md", ".png", ".stl"}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and path.suffix in allowed and "__pycache__" not in path.parts:
                if path.name == "mounting_fit_coupon.stl":
                    continue
                package.write(path, path.relative_to(ROOT))
    print(archive)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--coarse", action="store_true")
    args = parser.parse_args()
    if args.bundle_only:
        bundle()
        return
    config = json.loads((ROOT / "design.json").read_text())
    nodes = make_design(config)
    assembly_dir = ROOT / "assembly_meshes"
    assembly_dir.mkdir(exist_ok=True)
    optional_dir = ROOT / "optional_fit_checks"
    optional_dir.mkdir(exist_ok=True)
    short_axis, long_axis = ring_dimensions(config)
    bounds = {"head_base": [[-short_axis - 7, -2 * long_axis - 7, -24], [short_axis + 7, 47, 24]],
              "camera_tilt_cradle": [[-42, 9, -24], [42, 50, 22]],
              "head_fit_ring": [[-short_axis - 7, -2 * long_axis - 7, -7], [short_axis + 7, 7, 7]],
              "hinge_fixed_coupon": [[-11, 10, -24], [4, 47, 12]],
              "hinge_moving_coupon": [[-3, 10, -24], [11, 47, 12]]}
    meshes = {}
    for name, node in nodes.items():
        if args.validate_only:
            meshes[name] = trimesh.load(assembly_dir / f"{name}.stl", force="mesh")
            continue
        spacing = 0.55 if args.coarse else config["mesh_spacing"]
        print(f"Generating {name} at {spacing} mm", flush=True)
        mesh = BASE.sample_mesh(node, bounds[name], spacing)
        meshes[name] = mesh
        if not args.coarse:
            destination = ROOT if name in {"head_base", "camera_tilt_cradle"} else optional_dir
            export_stl(print_orientation(mesh, name), destination / f"{name}.stl")
            export_stl(mesh, assembly_dir / f"{name}.stl")
            if name in {"head_base", "camera_tilt_cradle"}:
                export_stl(BASE.sample_mesh(node, bounds[name], 0.5), assembly_dir / f"{name}_preview.stl")
    report = validate(meshes, nodes, config)
    if not args.coarse:
        report["print_export_checks"] = validate_print_exports(nodes)
    (ROOT / "geometry_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"inner_diameters": report["inner_diameters_mm"], "locked_angles": report["locked_angle_checks"], "rear_gap": report["rear_gap_mm"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()

