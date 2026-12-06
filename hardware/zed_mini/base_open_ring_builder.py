from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes
from scipy.special import ellipe


ROOT = Path(__file__).resolve().parent


def box(center, size, radius=0.0):
    return {"kind": "box", "center": center, "size": size, "radius": radius}


def cylinder(center, radius, length, axis="z"):
    return {"kind": "cylinder", "center": center, "radius": radius, "length": length, "axis": axis}


def capsule(center, length, diameter, depth):
    return {"kind": "capsule", "center": center, "length": length, "diameter": diameter, "depth": depth}


def union(*children):
    return {"kind": "union", "children": list(children)}


def difference(body, *cuts):
    return {"kind": "difference", "children": [body, *cuts]}


def tilt(node, config):
    return {"kind": "tilt", "child": node, "degrees": config["fixed_pitch_degrees"], "center": [0, config["camera_back_y"], config["tray_top_z"]]}


def untilt_points(points, degrees, center):
    angle = math.radians(degrees)
    rotation = np.array([[1, 0, 0], [0, math.cos(angle), -math.sin(angle)], [0, math.sin(angle), math.cos(angle)]])
    return (points - center) @ rotation.T + center


def rounded_box(points, center, size, radius):
    delta = np.abs(points - np.asarray(center)) - (np.asarray(size) / 2 - radius)
    return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(np.max(delta, axis=-1), 0) - radius


def prism_field(node, points):
    polygon = np.asarray(node["polygon"])
    plane_points = points[..., 1:]
    distance_squared = np.full(points.shape[:-1], np.inf)
    inside = np.ones(points.shape[:-1], dtype=bool)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = end - start
        delta = plane_points - start
        fraction = np.clip(np.sum(delta * edge, axis=-1) / np.dot(edge, edge), 0, 1)
        nearest = delta - fraction[..., None] * edge
        distance_squared = np.minimum(distance_squared, np.sum(nearest ** 2, axis=-1))
        inside &= edge[0] * delta[..., 1] - edge[1] * delta[..., 0] >= 0
    planar_distance = np.sqrt(distance_squared) * np.where(inside, -1, 1)
    axial_distance = np.abs(points[..., 0] - node["center_x"]) - node["thickness"] / 2
    delta = np.stack([planar_distance, axial_distance], axis=-1)
    return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(np.max(delta, axis=-1), 0) - node["radius"]



def ring_dimensions(config):
    ratio = config["inner_axis_ratio"]
    long_axis = config["inner_perimeter"] / (4 * ellipe(1 - ratio ** 2))
    return ratio * long_axis, long_axis


def ellipse_distance(points, axes, center_y):
    horizontal = np.abs(points[..., 0])
    vertical = np.abs(points[..., 1] - center_y)
    short_axis, long_axis = axes
    angle = np.arctan2(short_axis * vertical, long_axis * horizontal)
    for iteration in range(9):
        sine = np.sin(angle)
        cosine = np.cos(angle)
        value = (long_axis ** 2 - short_axis ** 2) * sine * cosine + short_axis * horizontal * sine - long_axis * vertical * cosine
        derivative = (long_axis ** 2 - short_axis ** 2) * (cosine ** 2 - sine ** 2) + short_axis * horizontal * cosine + long_axis * vertical * sine
        safe_derivative = np.where(np.abs(derivative) < 1e-9, 1e-9, derivative)
        angle = np.clip(angle - value / safe_derivative, 0, math.pi / 2)
    distances = np.sqrt((short_axis * np.cos(angle) - horizontal) ** 2 + (long_axis * np.sin(angle) - vertical) ** 2)
    inside = (horizontal / short_axis) ** 2 + (vertical / long_axis) ** 2 < 1
    return distances * np.where(inside, -1, 1)


def ring_node(config, height):
    short_axis, long_axis = ring_dimensions(config)
    return {"kind": "open_ring", "axes": [short_axis, long_axis], "center_y": -long_axis, "height": height, "wall": config["ring_wall"], "radius": config["ring_edge_radius"], "gap": config["rear_gap"], "corner": min(config["end_corner_radius"], height / 2 - 0.25)}


def rounded_intersection(distances, radius):
    return np.linalg.norm(np.maximum(distances, 0), axis=-1) + np.minimum(np.max(distances, axis=-1), 0) - radius


def open_ring_field(node, points, distance):
    radius = node["radius"]
    corner = node["corner"]
    radial_core = np.abs(distance - node["wall"] / 2) - (node["wall"] / 2 - radius)
    end_delta = np.stack([node["gap"] / 2 + corner - np.abs(points[..., 0]), np.abs(points[..., 2]) - (node["height"] / 2 - corner)], axis=-1)
    end_core = rounded_intersection(end_delta, corner - radius)
    height_core = np.abs(points[..., 2]) - (node["height"] / 2 - radius)
    axial_core = np.where(points[..., 1] < node["center_y"], end_core, height_core)
    return rounded_intersection(np.stack([radial_core, axial_core], axis=-1), radius)

def field(node, points, cache=None):
    kind = node["kind"]
    if kind == "union":
        return np.minimum.reduce([field(child, points, cache) for child in node["children"]])
    if kind == "difference":
        return np.maximum(field(node["children"][0], points, cache), -np.minimum.reduce([field(child, points, cache) for child in node["children"][1:]]))
    if kind == "tilt":
        return field(node["child"], untilt_points(points, node["degrees"], np.asarray(node["center"])))
    if kind in {"ring", "open_ring", "head_bore"}:
        key = (tuple(node["axes"]), node["center_y"])
        if cache is not None and key in cache:
            distance = cache[key]
        else:
            distance = ellipse_distance(points, node["axes"], node["center_y"])
            if cache is not None:
                cache[key] = distance
        if kind == "head_bore":
            return distance
        if kind == "open_ring":
            return open_ring_field(node, points, distance)
        delta = np.stack([distance - node["wall"] / 2, points[..., 2]], axis=-1)
        half_size = np.array([node["wall"] / 2, node["height"] / 2])
        rounded_delta = np.abs(delta) - (half_size - node["radius"])
        return np.linalg.norm(np.maximum(rounded_delta, 0), axis=-1) + np.minimum(np.max(rounded_delta, axis=-1), 0) - node["radius"]
    if kind == "box":
        return rounded_box(points, node["center"], node["size"], node["radius"])
    if kind == "prism":
        return prism_field(node, points)
    if kind in {"cylinder", "capsule"}:
        delta = points - np.asarray(node["center"])
        axis = "xyz".index(node.get("axis", "z"))
        radial = delta[..., [index for index in range(3) if index != axis]].copy()
        radius = node["radius"] if kind == "cylinder" else node["diameter"] / 2
        depth = node["length"] if kind == "cylinder" else node["depth"]
        if kind == "capsule":
            radial[..., 0] = np.maximum(np.abs(radial[..., 0]) - (node["length"] - node["diameter"]) / 2, 0)
        return np.maximum(np.linalg.norm(radial, axis=-1) - radius, np.abs(delta[..., axis]) - depth / 2)
    raise ValueError(kind)



def make_design(config):
    if not 0 <= config["fixed_pitch_degrees"] <= 35:
        raise ValueError("Pitch outside supported geometry range")
    if not 0 < config["ring_edge_radius"] < config["ring_wall"] / 2:
        raise ValueError("Ring edge radius must be smaller than half the wall")
    if not config["ring_edge_radius"] < config["end_corner_radius"] <= config["ring_height"] / 2:
        raise ValueError("Invalid terminal corner radius")
    if not 10 <= config["rear_gap"] <= 60:
        raise ValueError("Rear gap outside supported 10 to 60 mm range")
    ring = ring_node(config, config["ring_height"])
    bore = {"kind": "head_bore", "axes": ring["axes"], "center_y": ring["center_y"]}
    top = config["tray_top_z"]
    thickness = config["tray_thickness"]
    camera_back = config["camera_back_y"]
    tray_mid = config["tray_back_y"] + config["tray_depth"] / 2
    tray = box([0, tray_mid, top - thickness / 2], [config["tray_width"], config["tray_depth"], thickness], 0.6)
    lip_height = config["rear_lip_height"]
    lip = box([0, camera_back - 1.5, top + lip_height / 2 - 1], [config["tray_width"], 3, lip_height + 2], 0.6)
    camera_holes = [capsule([side * config["camera_hole_pitch"] / 2, camera_back + config["camera_hole_from_rear"], top], config["camera_slot_length"], config["camera_slot_width"], 20) for side in [-1, 1]]
    platform = tilt(difference(union(tray, lip), *camera_holes), config)
    angle = math.radians(config["fixed_pitch_degrees"])
    rib_front = camera_back + 16
    rib_top_front = top - math.tan(angle) * (rib_front - camera_back) - thickness / math.cos(angle) + 1.5
    rib_polygon = [[-3, -12], [4, -12], [rib_front, rib_top_front - 4], [rib_front, rib_top_front], [3, 15], [-3, 15]]
    ribs = [{"kind": "prism", "polygon": rib_polygon, "center_x": side * config["rib_center_x"], "thickness": config["rib_thickness"] - 1.6, "radius": 0.8} for side in [-1, 1]]
    mount = difference(union(ring, platform, *ribs), bore)
    coupon_plate = box([0, 7.5, thickness / 2], [76, 15, thickness], 0.5)
    coupon_lip = box([0, 1.5, thickness + lip_height / 2 - 1], [76, 3, lip_height + 2], 0.5)
    coupon_holes = [capsule([side * config["camera_hole_pitch"] / 2, 3 + config["camera_hole_from_rear"], 3], config["camera_slot_length"], config["camera_slot_width"], 16) for side in [-1, 1]]
    return {"onepiece_mount": mount, "head_fit_ring": ring_node(config, config["fit_ring_height"]), "mounting_fit_coupon": difference(union(coupon_plate, coupon_lip), *coupon_holes)}


def sample_mesh(node, bounds, spacing):
    lower, upper = np.asarray(bounds)
    lower = lower - spacing * 0.137
    axes = [np.arange(lower[index], upper[index] + spacing / 2, spacing, dtype=np.float32) for index in range(3)]
    grid = np.empty(tuple(len(axis) for axis in axes), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(axes[0], axes[1], indexing="ij")
    cache = {}
    for index, height in enumerate(axes[2]):
        grid[:, :, index] = field(node, np.stack([grid_x, grid_y, np.full_like(grid_x, height)], axis=-1), cache)
    vertices, faces, normals, values = marching_cubes(grid, 0, spacing=(spacing, spacing, spacing), allow_degenerate=False)
    mesh = trimesh.Trimesh(vertices=vertices.astype(np.float64) + lower, faces=faces, process=True)
    mesh.update_faces(mesh.nondegenerate_faces(height=1e-8))
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    return mesh


def print_orientation(mesh, name):
    result = mesh.copy()
    result.apply_translation([-result.bounds[:, 0].mean(), -result.bounds[:, 1].mean(), -result.bounds[0, 2]])
    return result


def scad_value(value):
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(scad_value(item) for item in value) + "]"
    return f"{value:.8g}"


def scad_node(node):
    kind = node["kind"]
    if kind in {"union", "difference"}:
        return kind + "(){\n" + "\n".join(scad_node(child) for child in node["children"]) + "\n}"
    if kind == "tilt":
        center = node["center"]
        return f"translate({scad_value(center)}) rotate([{-node['degrees']},0,0]) translate({scad_value([-item for item in center])})" + scad_node(node["child"])
    if kind == "box":
        return f"translate({scad_value(node['center'])}) rounded_box({scad_value(node['size'])},{node['radius']});"
    if kind == "cylinder":
        rotation = {"x": [0, 90, 0], "y": [90, 0, 0], "z": [0, 0, 0]}[node["axis"]]
        return f"translate({scad_value(node['center'])}) rotate({scad_value(rotation)}) cylinder(h={node['length']},r={node['radius']},center=true);"
    if kind == "capsule":
        centers = [[node["center"][0] + sign * (node["length"] - node["diameter"]) / 2, *node["center"][1:]] for sign in [-1, 1]]
        return "hull(){" + "\n".join(scad_node(cylinder(center, node["diameter"] / 2, node["depth"])) for center in centers) + "}"
    if kind == "ring":
        return f"ellipse_ring({scad_value(node['axes'])},{node['center_y']},{node['height']},{node['wall']},{node['radius']});"
    if kind == "open_ring":
        return f"open_ellipse_ring({scad_value(node['axes'])},{node['center_y']},{node['height']},{node['wall']},{node['radius']},{node['gap']},{node['corner']});"
    if kind == "head_bore":
        return f"translate([0,{node['center_y']},0]) linear_extrude(height=150,center=true) scale({scad_value(node['axes'])}) circle(r=1,$fn=360);"
    if kind == "prism":
        return f"translate([{node['center_x']},0,0]) minkowski(){{multmatrix([[0,0,1,0],[1,0,0,0],[0,1,0,0],[0,0,0,1]]) linear_extrude(height={node['thickness']},center=true) polygon({scad_value(node['polygon'])}); sphere(r={node['radius']},$fn=24);}}"
    raise ValueError(kind)


def write_scad(nodes, config):
    source = '''$fn=96;
part="onepiece_mount";

module rounded_box(size,radius) {
    if (radius==0) cube(size,center=true);
    else minkowski() {
        cube([for (extent=size) extent-2*radius],center=true);
        sphere(r=radius,$fn=24);
    }
}


module ellipse_ring(axes,center_y,height,wall,radius) {
    translate([0,center_y,0]) minkowski() {
        linear_extrude(height=height-2*radius,center=true) difference() {
            offset(delta=wall-radius) scale(axes) circle(r=1,$fn=360);
            offset(delta=radius) scale(axes) circle(r=1,$fn=360);
        }
        sphere(r=radius,$fn=32);
    }
}

module open_ellipse_ring(axes,center_y,height,wall,radius,gap,corner) {
    minkowski() {
        intersection() {
            translate([0,center_y,0]) linear_extrude(height=height-2*radius,center=true) difference() {
                offset(delta=wall-radius) scale(axes) circle(r=1,$fn=720);
                offset(delta=radius) scale(axes) circle(r=1,$fn=720);
            }
            union() {
                translate([-300,center_y,-150]) cube([600,600,300]);
                for (side=[-1,1]) scale([side,1,1]) rotate([90,0,0]) linear_extrude(height=600,center=true)
                    offset(r=corner-radius,$fn=64)
                        translate([gap/2+corner,-height/2+corner]) square([300,height-2*corner]);
            }
        }
        sphere(r=radius,$fn=48);
    }
}
'''
    for name, node in nodes.items():
        source += f"\nmodule {name}() {{\n{scad_node(node)}\n}}\nif(part==\"{name}\") {name}();\n"
    (ROOT / "zed_mini_open_ring.scad").write_text(source, encoding="utf-8")




def cylinder_samples(center, radius, lower, upper, inner_radius=0.0):
    angles = np.linspace(0, 2 * math.pi, 96, endpoint=False)
    rings = []
    for height in np.linspace(lower, upper, max(3, int((upper - lower) / 0.3) + 1)):
        rings.append(np.column_stack([center[0] + radius * np.cos(angles), center[1] + radius * np.sin(angles), np.full(len(angles), height)]))
        if inner_radius:
            rings.append(np.column_stack([center[0] + inner_radius * np.cos(angles), center[1] + inner_radius * np.sin(angles), np.full(len(angles), height)]))
    for height in [lower, upper]:
        for radial in np.linspace(inner_radius, radius, 8):
            rings.append(np.column_stack([center[0] + radial * np.cos(angles), center[1] + radial * np.sin(angles), np.full(len(angles), height)]))
    return np.vstack(rings)


def hardware_access(nodes, config):
    top = config["tray_top_z"]
    underside = top - config["tray_thickness"]
    washer_thickness = config["m2_washer_nominal_thickness"]
    bearing = underside - washer_thickness
    head_bottom = bearing - config["m2_head_height_for_check"]
    center = np.array([0, config["camera_back_y"], top])
    slot_travel = (config["camera_slot_length"] - config["camera_slot_width"]) / 2
    results = []
    for side in [-1, 1]:
        for slot_offset in [-slot_travel, 0.0, slot_travel]:
            center_x = side * config["camera_hole_pitch"] / 2 + slot_offset
            center_y = config["camera_back_y"] + config["camera_hole_from_rear"]
            washer = cylinder_samples([center_x, center_y], config["m2_washer_outer_diameter"] / 2, bearing, underside, config["m2_washer_inner_diameter"] / 2)
            screw_head = cylinder_samples([center_x, center_y], config["m2_head_diameter_for_check"] / 2, head_bottom, bearing)
            shaft = cylinder_samples([center_x, center_y], 1.0, bearing, bearing + config["m2_screw_length"])
            hardware = np.vstack([washer, screw_head, shaft])
            smallest = math.inf
            approach = math.inf
            for travel in np.linspace(70, 0, 141):
                points = hardware - np.array([0, 0, travel])
                points = untilt_points(points, -config["fixed_pitch_degrees"], center)
                clearance = float(np.min(field(nodes["onepiece_mount"], points)))
                smallest = min(smallest, clearance)
                if travel > 0:
                    approach = min(approach, clearance)
            shaft_points = cylinder_samples([center_x, center_y], config["tool_shaft_diameter_for_check"] / 2, head_bottom - config["tool_free_shaft_length_for_check"], head_bottom)
            handle_points = cylinder_samples([center_x, center_y], config["tool_handle_diameter_for_check"] / 2, head_bottom - config["tool_free_shaft_length_for_check"] - 70, head_bottom - config["tool_free_shaft_length_for_check"])
            shaft_gap = float(np.min(field(nodes["onepiece_mount"], untilt_points(shaft_points, -config["fixed_pitch_degrees"], center))))
            handle_gap = float(np.min(field(nodes["onepiece_mount"], untilt_points(handle_points, -config["fixed_pitch_degrees"], center))))
            result = {"side": side, "slot_offset_mm": float(slot_offset), "hardware_sweep_minimum_mm": smallest, "hardware_approach_minimum_mm": approach, "driver_shaft_surface_clearance_mm": shaft_gap, "driver_handle_surface_clearance_mm": handle_gap}
            results.append(result)
            if smallest < -0.05 or approach < 0.05 or min(shaft_gap, handle_gap) < 0.1:
                raise ValueError(f"Hardware or tool blocked: {result}")
    return {"assumptions": {"screw_shank_diameter_mm": 2.0, "screw_length_mm": config["m2_screw_length"], "screw_head_diameter_mm": config["m2_head_diameter_for_check"], "screw_head_height_mm": config["m2_head_height_for_check"], "washer_od_mm": config["m2_washer_outer_diameter"], "washer_thickness_mm": washer_thickness, "driver_shaft_diameter_mm": config["tool_shaft_diameter_for_check"], "driver_free_shaft_length_mm": config["tool_free_shaft_length_for_check"], "driver_handle_diameter_mm": config["tool_handle_diameter_for_check"], "insertion_travel_mm": 70, "insertion_step_mm": 0.5, "ring_angular_samples": 96, "check_type": "sampled hardware and tool surfaces"}, "cases": results}


def validate(meshes, nodes, config):
    short_axis, long_axis = ring_dimensions(config)
    report = {"revision": config["revision"], "units": "mm", "fixed_pitch_degrees": config["fixed_pitch_degrees"], "mesh_spacing_mm": config["mesh_spacing"], "physical_camera_fit_test": False, "physical_load_test": False, "comfort_verified": False, "formal_printed_part_count": 1, "inner_ellipse_axes_mm": [short_axis, long_axis], "reference_closed_ellipse_perimeter_mm": float(4 * long_axis * ellipe(1 - (short_axis / long_axis) ** 2)), "parts": {}}
    for name, mesh in meshes.items():
        count = len(mesh.split(only_watertight=False))
        if not mesh.is_watertight or not mesh.is_winding_consistent or count != 1 or mesh.volume <= 0:
            raise ValueError(f"Invalid mesh: {name}")
        report["parts"][name] = {"watertight": bool(mesh.is_watertight), "winding_consistent": bool(mesh.is_winding_consistent), "connected_components": count, "assembly_bounds_mm": mesh.bounds.tolist(), "print_bounds_mm": print_orientation(mesh, name).bounds.tolist(), "volume_mm3": float(mesh.volume), "solid_petg_mass_g_at_1_27": float(mesh.volume * 0.00127), "triangles": len(mesh.faces)}
    back = config["camera_back_y"]
    top = config["tray_top_z"]
    camera_body = box([0, back + 7.22, top + 13.3], [125.2, 14.44, 26.6])
    lenses = [cylinder([center_x, back + 22.345, top + 13.3], 10.3, 15.81, "y") for center_x in [-22.75, 40.25]]
    camera = tilt(union(camera_body, *lenses), config)
    camera_gap = float(np.min(field(camera, meshes["onepiece_mount"].vertices)))
    report["camera_envelope_check"] = {"minimum_sampled_surface_distance_mm": camera_gap, "intersection_detected": camera_gap < -0.15}
    if camera_gap < -0.15:
        raise ValueError("Printed structure intrudes into camera")
    report["hardware_access"] = hardware_access(nodes, config)
    inner_clearance = float(np.min(ellipse_distance(meshes["onepiece_mount"].vertices, [short_axis, long_axis], -long_axis)))
    if inner_clearance < -0.15:
        raise ValueError("Structure protrudes into the head opening")
    report["skin_interface"] = {"minimum_sampled_ring_inner_clearance_mm": inner_clearance, "added_padding": False, "rigid_printed_ring": True}
    vertices = meshes["onepiece_mount"].vertices
    rear_vertices = vertices[vertices[:, 1] < -long_axis]
    left_end = rear_vertices[rear_vertices[:, 0] < 0, 0].max()
    right_end = rear_vertices[rear_vertices[:, 0] > 0, 0].min()
    gap = float(right_end - left_end)
    if not config["rear_gap"] - 0.15 <= gap <= config["rear_gap"] + 0.3:
        raise ValueError(f"Rounded rear gap incorrect: {gap}")
    rear_centers = meshes["onepiece_mount"].triangles_center
    rear_faces = meshes["onepiece_mount"].faces[rear_centers[:, 1] < -long_axis]
    face_x = vertices[rear_faces, 0]
    if np.any((face_x.min(axis=1) < 0) & (face_x.max(axis=1) > 0)):
        raise ValueError("Unexpected geometry bridges the rear opening")
    report["rear_opening"] = {"location": "back of head, negative Y", "nominal_clear_gap_mm": config["rear_gap"], "mesh_minimum_x_clear_gap_mm": gap, "bridging_faces": 0, "edge_round_radius_mm": config["ring_edge_radius"], "terminal_height_corner_radius_mm": config["end_corner_radius"], "ring_is_closed": False}
    report["m2_nominal_projection_mm"] = [config["m2_screw_length"] - config["tray_thickness"] - 0.5, config["m2_screw_length"] - config["tray_thickness"] - 0.3]
    report["m2_max_projection_into_camera_mm"] = 2.3
    report["limitations"] = ["Prototype only: no physical fit, retention, fatigue, strength, or comfort validation.", "500 mm refers to the reference complete ellipse, not the open band's physical inner arc length.", "Rear opening changes retention and bending; the narrow sample cannot validate full-height clamping or repeated spreading.", "Rounded edges reduce sharp features but do not guarantee injury-free wear; remove printing seams and support marks.", "STL is sampled at 0.25 mm; nominal rounded fields are approximations, not CAD fillet certification.", "Tool checks sample assumed rigid surfaces, not fingers, head, cable or all commercially available tools.", "OpenSCAD was not compiled here; the nominal Minkowski source and implicit STL can differ slightly.", "The 6.5 mm camera rear-to-hole offset comes from the older official camera STEP and requires physical confirmation."]
    (ROOT / "geometry_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def bundle():
    archive = ROOT / "zed_mini_open_ring_50cm_v5.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as package:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file() and path.suffix != ".zip" and "__pycache__" not in path.parts:
                package.write(path, path.relative_to(ROOT))
    print(archive)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.bundle_only:
        bundle()
        return
    config = json.loads((ROOT / "design.json").read_text())
    nodes = make_design(config)
    assembly_dir = ROOT / "assembly_meshes"
    assembly_dir.mkdir(exist_ok=True)
    write_scad(nodes, config)
    short_axis, long_axis = ring_dimensions(config)
    ring_bounds = [[-short_axis - 7, -2 * long_axis - 7, -24], [short_axis + 7, 42, 24]]
    bounds = {"onepiece_mount": ring_bounds, "head_fit_ring": [[-short_axis - 7, -2 * long_axis - 7, -7], [short_axis + 7, 7, 7]], "mounting_fit_coupon": [[-42, -3, -3], [42, 18, 10]]}
    if args.validate_only:
        meshes = {name: trimesh.load(assembly_dir / f"{name}.stl", force="mesh") for name in nodes}
        print(json.dumps(validate(meshes, nodes, config), indent=2), flush=True)
        return
    optional_dir = ROOT / "optional_fit_checks"
    optional_dir.mkdir(exist_ok=True)
    meshes = {}
    for name, node in nodes.items():
        print(f"Generating {name}", flush=True)
        mesh = sample_mesh(node, bounds[name], config["mesh_spacing"])
        meshes[name] = mesh
        print_dir = ROOT if name == "onepiece_mount" else optional_dir
        print_orientation(mesh, name).export(print_dir / f"{name}.stl")
        mesh.export(assembly_dir / f"{name}.stl")
        sample_mesh(node, bounds[name], config["preview_spacing"]).export(assembly_dir / f"{name}_preview.stl")
    print(json.dumps(validate(meshes, nodes, config), indent=2), flush=True)


if __name__ == "__main__":
    main()

