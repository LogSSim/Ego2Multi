from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/zed-v7-matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.special import ellipe


ROOT = Path(__file__).resolve().parent
INK = "#233948"
TEAL = "#268da0"
ORANGE = "#e99249"
BACKGROUND = "#f5f6f3"


def translated(mesh, center):
    result = mesh.copy()
    result.apply_translation(center)
    return result


def box(extents, center):
    return translated(trimesh.creation.box(extents=extents), center)


def cylinder(radius, length, center, axis="z", sections=48):
    mesh = trimesh.creation.cylinder(radius=radius, height=length, sections=sections)
    if axis == "y":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1, 0, 0)))
    elif axis == "x":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0)))
    return translated(mesh, center)


def washer(center, inner=1.1, outer=2.5, thickness=0.4, axis="z"):
    mesh = trimesh.creation.annulus(r_min=inner, r_max=outer, height=thickness, sections=40)
    if axis == "x":
        mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0)))
    return translated(mesh, center)


def rounded_housing():
    outline = []
    for center_x, center_z, start in [(57.8, 36.4, 0), (-57.8, 36.4, 90), (-57.8, 19.4, 180), (57.8, 19.4, 270)]:
        for angle in np.radians(np.linspace(start, start + 90, 13)):
            outline.append([center_x + 4.8 * math.cos(angle), center_z + 4.8 * math.sin(angle)])
    outline = np.array(outline)
    count = len(outline)
    rear = np.column_stack((outline[:, 0], np.full(count, 26.0), outline[:, 1]))
    front = np.column_stack((outline[:, 0], np.full(count, 40.44), outline[:, 1]))
    vertices = np.vstack((rear, front, [0, 26, 27.9], [0, 40.44, 27.9]))
    faces = []
    for index in range(count):
        following = (index + 1) % count
        faces.extend(((index, following, count + following), (index, count + following, count + index), (2 * count, following, index), (2 * count + 1, count + index, count + following)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    mesh.fix_normals()
    vertices, faces = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=4.5, max_iter=7)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)


def tilted(mesh, config, pitch):
    result = mesh.copy()
    transform = trimesh.transformations.rotation_matrix(math.radians(-pitch), (1, 0, 0), point=[0, config["pivot_y"], config["pivot_z"]])
    result.apply_transform(transform)
    return result


def place_camera(mesh, config, pitch):
    top = config["tray_bottom_z"] + config["tray_thickness"]
    return tilted(translated(mesh, [0, config["camera_back_y"] - 26, top - 14.6]), config, pitch)


def render_mesh(axis, mesh, color):
    light = np.array((0.4, 0.6, 0.7))
    light /= np.linalg.norm(light)
    brightness = 0.65 + 0.35 * np.clip(mesh.face_normals @ light, 0.0, 1.0)
    rgba = np.repeat(np.array(colors.to_rgba(color))[None], len(mesh.faces), axis=0)
    rgba[:, :3] *= brightness[:, None]
    if not hasattr(axis, "_mesh_faces"):
        axis._mesh_faces = []
        axis._mesh_colors = []
    axis._mesh_faces.append(mesh.triangles)
    axis._mesh_colors.append(rgba)


def flush_meshes(axis):
    faces = np.concatenate(axis._mesh_faces, axis=0)
    rgba = np.concatenate(axis._mesh_colors, axis=0)
    axis.add_collection3d(Poly3DCollection(faces, facecolors=rgba, linewidths=0, antialiased=False, zsort="average"))
    axis._mesh_faces = []
    axis._mesh_colors = []


def load_parts():
    return {name: trimesh.load(ROOT / "assembly_meshes" / f"{name}_preview.stl", force="mesh") for name in ["head_base", "camera_tilt_cradle"]}


def camera(axis, config, pitch):
    render_mesh(axis, place_camera(rounded_housing(), config, pitch), "#939c9f")
    for center_x in (-22.75, 40.25):
        render_mesh(axis, place_camera(cylinder(10.25, 14.8, (center_x, 47.84, 27.9), "y"), config, pitch), "#b6bdbe")
        render_mesh(axis, place_camera(cylinder(9, 1.5, (center_x, 55.5, 27.9), "y"), config, pitch), "#171f25")
        render_mesh(axis, place_camera(cylinder(6.4, 0.4, (center_x, 56.3, 27.9), "y"), config, pitch), "#315565")
    render_mesh(axis, place_camera(box((1.2, 5.2, 7), (62.6, 32, 27.9)), config, pitch), "#1a2730")


def m2_hardware(axis, config, pitch):
    bearing = config["tray_bottom_z"] - 0.4
    center_y = config["camera_back_y"] + config["camera_hole_from_rear"]
    for center_x in [-28, 28]:
        render_mesh(axis, tilted(washer((center_x, center_y, bearing + 0.2)), config, pitch), "#bec7cb")
        render_mesh(axis, tilted(cylinder(1, 6, (center_x, center_y, bearing + 3)), config, pitch), "#8e9ca3")
        render_mesh(axis, tilted(cylinder(2, 2, (center_x, center_y, bearing - 1)), config, pitch), "#627d8b")


def pivot_hardware(axis, config, exploded=False):
    center_y, center_z = config["pivot_y"], config["pivot_z"]
    disc_thickness = config["disc_thickness"]
    washer_thickness = config["pivot_washer_thickness"]
    washer_inner = config["pivot_washer_inner_diameter"] / 2
    washer_outer = config["pivot_washer_outer_diameter"] / 2
    left = -disc_thickness - washer_thickness / 2 - (13 if exploded else 0)
    right = disc_thickness + washer_thickness / 2 + (22 if exploded else 0)
    render_mesh(axis, washer((left, center_y, center_z), washer_inner, washer_outer, washer_thickness, "x"), "#bec7cb")
    render_mesh(axis, washer((right, center_y, center_z), washer_inner, washer_outer, washer_thickness, "x"), "#bec7cb")
    bearing = left - washer_thickness / 2 - (5 if exploded else 0)
    screw_length = config["pivot_screw_length"]
    head_height = config["pivot_head_height"]
    render_mesh(axis, cylinder(config["pivot_screw_diameter"] / 2, screw_length, (bearing + screw_length / 2, center_y, center_z), "x"), "#8e9ca3")
    render_mesh(axis, cylinder(config["pivot_head_diameter"] / 2, head_height, (bearing - head_height / 2, center_y, center_z), "x"), "#627d8b")
    nut_thickness = config["pivot_nut_thickness"]
    nut_center = right + washer_thickness / 2 + nut_thickness / 2 + (5 if exploded else 0)
    render_mesh(axis, cylinder(config["pivot_nut_across_flats"] / math.sqrt(3), nut_thickness, (nut_center, center_y, center_z), "x", sections=6), "#8e9ca3")


def assembly(axis, parts, config, pitch, show_camera=True):
    render_mesh(axis, parts["head_base"], TEAL)
    render_mesh(axis, tilted(parts["camera_tilt_cradle"], config, pitch), ORANGE)
    pivot_hardware(axis, config)
    m2_hardware(axis, config, pitch)
    if show_camera:
        camera(axis, config, pitch)
    flush_meshes(axis)


def setup_axis(axis, limits, elev, azim):
    axis.set_xlim(limits[0])
    axis.set_ylim(limits[1])
    axis.set_zlim(limits[2])
    axis.set_box_aspect(tuple(high - low for low, high in limits))
    axis.set_proj_type("ortho")
    axis.view_init(elev=elev, azim=azim)
    axis.set_axis_off()
    axis.set_facecolor(BACKGROUND)


def title(figure, subtitle):
    figure.text(.05, .93, "ZED MINI", fontsize=30, weight="bold", color=INK)
    figure.text(.05, .876, subtitle, fontsize=15, color="#56717b")
    figure.text(.95, .933, "PITCH ADJUSTABLE / V7", fontsize=11, color=TEAL, ha="right", weight="bold")


def preview(parts, config):
    pitch = config["preview_pitch_degrees"]
    reference_long = config["inner_perimeter"] / (4 * ellipe(1 - config["inner_axis_ratio"] ** 2))
    inner_width = 2 * reference_long * config["inner_axis_ratio"] + config["diameter_increase_mm"]
    inner_depth = 2 * reference_long + config["diameter_increase_mm"]
    figure = plt.figure(figsize=(15, 9), dpi=160, facecolor=BACKGROUND)
    title(figure, "Original-size open head band / two printed parts / one M6 pitch joint")
    main = figure.add_axes([0, .18, .59, .65], projection="3d")
    assembly(main, parts, config, pitch)
    setup_axis(main, ((-88, 88), (-188, 76), (-31, 64)), 34, -64)
    figure.text(.06, .80, "OPEN HEAD BAND + MOVING CAMERA TRAY", fontsize=12, weight="bold", color=INK)
    figure.text(.06, .18, f"Inner diameters restored: {inner_width:.1f} × {inner_depth:.1f} mm", fontsize=11, color=INK)
    figure.text(.06, .135, "30 mm rear opening / 40 mm band height", fontsize=11, color=INK)
    detail = figure.add_axes([.57, .32, .40, .43], projection="3d")
    assembly(detail, parts, config, pitch)
    setup_axis(detail, ((-88, 88), (-188, 76), (-31, 64)), 29, 50)
    figure.text(.60, .79, f"{pitch:g}° DOWNWARD PITCH SHOWN", fontsize=12, weight="bold", color=INK)
    figure.text(.60, .29, "0° / 15° / 30° / 45° indexed positions", fontsize=11, color=INK)
    figure.text(.60, .245, f"M6 × {config['pivot_screw_length']:g} bolt + ordinary M6 nut + 2 washers", fontsize=10, color=INK)
    figure.text(.60, .20, "Camera: 2 × M2 screws + 2 washers", fontsize=10, color=INK)
    figure.text(.60, .157, "R1.5 contact edges / R6 rear-end corners", fontsize=10, color="#56717b")
    figure.text(.05, .074, "●  HEAD BAND + FIXED DISC", fontsize=10, color=TEAL, weight="bold")
    figure.text(.36, .074, "●  CAMERA TRAY + MOVING DISC", fontsize=10, color=ORANGE, weight="bold")
    figure.text(.05, .035, "Fit prototype. Model geometry shown; camera and metal hardware are schematic. Physical clamping and fit require testing.", fontsize=9, color="#6c7f86")
    figure.savefig(ROOT / "preview.png", facecolor=BACKGROUND, dpi=160)
    plt.close(figure)


def review(parts, config):
    figure = plt.figure(figsize=(15, 9), dpi=160, facecolor=BACKGROUND)
    title(figure, "Horizontal M6 axis / 16 mm disc stack retained / loosen before adjusting")
    detail_base = parts["head_base"].submesh([parts["head_base"].triangles_center[:, 1] > -6], append=True, repair=False)
    exploded = figure.add_axes([.00, .20, .56, .59], projection="3d")
    render_mesh(exploded, detail_base, TEAL)
    render_mesh(exploded, translated(parts["camera_tilt_cradle"], [22, 0, 0]), ORANGE)
    pivot_hardware(exploded, config, exploded=True)
    flush_meshes(exploded)
    exploded.plot([-36, 48], [config["pivot_y"]] * 2, [config["pivot_z"]] * 2, color="#78909b", linestyle=(0, (3, 4)), linewidth=1)
    setup_axis(exploded, ((-43, 65), (-9, 54), (-26, 25)), 25, 46)
    figure.text(.06, .80, "TWO PRINTED PARTS / AXIAL EXPLODED VIEW", fontsize=11, weight="bold", color=INK)
    figure.text(.06, .18, "M6 bolt → washer → fixed / moving discs → washer → nut", fontsize=10, color=INK)
    figure.text(.06, .13, f"Two discs: {2 * config['disc_thickness']:g} mm total / M6 nut required", fontsize=10, color="#56717b")
    fixed_disc = parts["head_base"].submesh([(parts["head_base"].triangles_center[:, 1] > 13) & (parts["head_base"].triangles_center[:, 0] > -1)], append=True, repair=False)
    face = figure.add_axes([.59, .28, .35, .46], projection="3d")
    render_mesh(face, fixed_disc, TEAL)
    flush_meshes(face)
    setup_axis(face, ((-1.5, 2), (11, 45), (-23, 11)), 5, 5)
    figure.text(.60, .80, "24 TEETH / 15° PER POSITION", fontsize=12, weight="bold", color=INK)
    figure.text(.60, .25, f"Disc Ø{2 * config['pivot_radius']:g} mm / M6 clearance hole Ø{config['pivot_hole_diameter']:g} mm", fontsize=10, color=INK)
    figure.text(.60, .205, "Nominal tooth height: 1.2 mm", fontsize=10, color=INK)
    figure.text(.60, .16, "Separate faces about 2 mm before turning.", fontsize=10, color=INK)
    figure.text(.06, .074, "Adjustment shown: 0° / 15° / 30° / 45°. There are no mechanical travel stops.", fontsize=10, color=INK)
    figure.text(.06, .035, "The exploded gap is exaggerated. Printed tooth fit, locking torque and fatigue remain unverified; do not turn under clamping load.", fontsize=9, color="#6c7f86")
    figure.savefig(ROOT / "design_review.png", facecolor=BACKGROUND, dpi=160)
    plt.close(figure)


def main():
    config = json.loads((ROOT / "design.json").read_text())
    parts = load_parts()
    preview(parts, config)
    review(parts, config)
    print("Rendered preview.png and design_review.png")


if __name__ == "__main__":
    main()

