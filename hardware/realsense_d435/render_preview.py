from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as colors
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.collections import PolyCollection
from matplotlib.patches import Circle, FancyBboxPatch, RegularPolygon

import build_mount


ROOT = Path(__file__).resolve().parent
BACKGROUND = "#edf2f1"
INK = "#172b32"
MUTED = "#48616b"
TEAL = "#3c8890"
ORANGE = "#d99a51"
CAMERA = "#8999a0"
WHITE = "#fcfdfc"


def add_panel(figure, left, width, title, footer):
    card = FancyBboxPatch(
        (left, 0.105), width, 0.705, boxstyle="round,pad=0.010,rounding_size=0.014",
        transform=figure.transFigure, facecolor=WHITE, edgecolor="#d7e3e1", zorder=0,
    )
    figure.add_artist(card)
    figure.text(left + 0.018, 0.762, title, fontsize=14, weight="bold", color=INK)
    figure.text(left + 0.018, 0.134, footer, fontsize=10, color=MUTED)
    axis = figure.add_axes([left + 0.015, 0.19, width - 0.030, 0.54])
    axis.set_aspect("equal")
    axis.set_axis_off()
    return axis


def draw_meshes(axis, parts, right, up, towards, light):
    """Render the visible surfaces with a common orthographic projection."""
    triangles, depths, face_colors = [], [], []
    projection = np.stack((right, up), axis=1)
    light = light / np.linalg.norm(light)
    for mesh, color in parts:
        normals = mesh.face_normals
        visible = normals @ towards > 1e-6
        normals = normals[visible]
        faces = mesh.triangles[visible]
        shade = 0.68 + 0.32 * np.clip(normals @ light, 0.0, 1.0)
        triangles.append(faces @ projection)
        depths.append(faces.mean(axis=1) @ towards)
        face_colors.append(shade[:, None] * np.array(colors.to_rgb(color)))

    depth_order = np.argsort(np.concatenate(depths))
    collection = PolyCollection(
        np.concatenate(triangles)[depth_order],
        facecolors=np.concatenate(face_colors)[depth_order],
        edgecolors="face", linewidths=0.16, antialiased=False,
    )
    axis.add_collection(collection)


def pitch_mesh(mesh, pitch, config):
    result = mesh.copy()
    result.vertices = build_mount.V7.rotate_pitch(mesh.vertices, pitch, config)
    return result


def camera_mesh(nodes, config):
    width, depth, height = config["camera_size_mm"]
    back = config["camera_back_y"]
    center = config["camera_center_z"]
    return build_mount.V7.BASE.sample_mesh(
        nodes["camera"],
        [[-width / 2 - 2, back - 2, center - height / 2 - 2],
         [width / 2 + 2, back + depth + 2, center + height / 2 + 2]],
        spacing=0.65,
    )


def camera_face(config):
    """Stylized optical windows for the assembled view."""
    width, depth, height = config["camera_size_mm"]
    front = config["camera_back_y"] + depth
    center = config["camera_center_z"]
    parts = []
    for fraction, size in [(-0.36, 0.12), (-0.19, 0.175), (0.13, 0.15), (0.36, 0.175)]:
        window = trimesh.creation.cylinder(radius=height * size, height=0.25, sections=36)
        window.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
        window.apply_translation([width * fraction, front + 0.125, center])
        parts.append((window, "#254550"))
    return parts


def draw_assembly(axis, base, cradle, camera, config):
    pitch = 30
    azimuth, elevation = np.radians((61, 34))
    toward = np.array([np.cos(elevation) * np.cos(azimuth),
                       np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.cross(toward, right)
    parts = [(base, TEAL)] + [(pitch_mesh(mesh, pitch, config), color) for mesh, color in
                             [(cradle, ORANGE), (camera, CAMERA), *camera_face(config)]]
    draw_meshes(axis, parts, right, up, toward, np.array([-0.25, 0.48, 0.82]))
    projected = np.vstack([mesh.vertices for mesh, _ in parts]) @ np.stack((right, up), axis=1)
    low, high = projected.min(axis=0) - 6, projected.max(axis=0) + 6
    axis.set_xlim(low[0], high[0])
    axis.set_ylim(low[1], high[1])


def draw_back(axis, cradle, camera, config):
    draw_meshes(
        axis, [(camera, CAMERA), (cradle, ORANGE)],
        np.array([1, 0, 0]), np.array([0, 0, 1]), np.array([0, -1, 0]),
        np.array([-0.28, -0.72, 0.64]),
    )
    half_pitch = config["camera_hole_pitch_mm"] / 2
    hole_z = config["camera_center_z"]
    top = hole_z + config["camera_size_mm"][2] / 2
    dimension_z = top + 8.0
    for x in [-half_pitch, half_pitch]:
        axis.add_patch(Circle((x, hole_z), 2.7, facecolor="#ecf1f0", edgecolor=INK, lw=0.9))
        axis.add_patch(RegularPolygon((x, hole_z), 6, radius=1.25, facecolor=INK))
        axis.plot([x, x], [hole_z + 3.5, dimension_z + 2], lw=0.8,
                  color=INK, linestyle=(0, (3, 3)), zorder=3)

    axis.annotate("", (-half_pitch, dimension_z), (half_pitch, dimension_z),
                  arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.1})
    axis.text(0, dimension_z + 2.5, f"{2 * half_pitch:g} mm", ha="center", va="bottom",
              fontsize=13, color=INK, weight="bold")
    half_view = config["camera_size_mm"][0] / 2 + 8
    axis.set_xlim(-half_view, half_view)
    axis.set_ylim(config["pivot_z"] - 21, dimension_z + 11)


def main():
    available_fonts = {font.name for font in fonts.fontManager.ttflist}
    chinese_fonts = ["Noto Sans CJK SC", "Noto Sans SC", "Microsoft YaHei", "PingFang SC",
                     "Noto Sans CJK JP", "Droid Sans Fallback"]
    plt.rcParams["font.family"] = [font for font in chinese_fonts if font in available_fonts] + ["DejaVu Sans"]
    config = build_mount.CONFIG
    nodes = build_mount.make_design()
    base = trimesh.load(
        build_mount.V7.ROOT / "assembly_meshes" / "head_base_preview.stl", force="mesh",
    )
    cradle = build_mount.build_cradle_mesh(nodes, spacing=0.5)
    camera = camera_mesh(nodes, config)

    figure = plt.figure(figsize=(14, 7.4), dpi=145, facecolor=BACKGROUND)
    figure.text(0.043, 0.900, "RealSense D435 头戴支架", fontsize=29, weight="bold", color=INK)
    figure.text(0.045, 0.849, "沿用 ZED V7 头圈及 M6 齿盘接口", fontsize=13, color=MUTED)
    left = add_panel(figure, 0.045, 0.500, "佩戴装配 · 下俯 30°", "下俯档位  0° / 15° / 30° / 45°")
    right = add_panel(figure, 0.570, 0.385, "相机与活动托架 · 背面", "两颗 M3 螺丝从托架背面穿入 D435 机身")
    draw_assembly(left, base, cradle, camera, config)
    draw_back(right, cradle, camera, config)
    figure.text(0.045, 0.052, "●  V7 头圈", color=TEAL, fontsize=10, weight="bold")
    figure.text(0.145, 0.052, "●  D435 托架", color="#986326", fontsize=10, weight="bold")
    figure.text(0.955, 0.052, "相机外观为示意，固定孔距按官方图纸。", ha="right", color=MUTED, fontsize=9)
    figure.savefig(ROOT / "preview.png", facecolor=BACKGROUND)
    plt.close(figure)


if __name__ == "__main__":
    main()
