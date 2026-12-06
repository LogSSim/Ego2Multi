import base64
import json
from pathlib import Path

import numpy as np
import open3d as o3d


ROOT = Path(__file__).resolve().parent


def part_payload(name, triangle_target):
    source = ROOT / "assembly_meshes" / f"{name}_preview.stl"
    mesh = o3d.io.read_triangle_mesh(str(source))
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    simplified = mesh.simplify_quadric_decimation(triangle_target)
    simplified.remove_duplicated_triangles()
    simplified.remove_degenerate_triangles()
    simplified.remove_unreferenced_vertices()
    vertices = np.asarray(simplified.vertices)
    faces = np.asarray(simplified.triangles)
    integer_encoding = name == "camera_tilt_cradle"
    scale = 0.002 if integer_encoding else 1.0
    encoded_vertices = np.rint(vertices / scale).astype("<i2") if integer_encoding else vertices.astype("<f4")
    indices = faces.astype("<u2")
    assert len(vertices) < 65536
    assert not integer_encoding or np.abs(vertices).max() / scale < 32767
    assert simplified.is_watertight()
    assert simplified.euler_poincare_characteristic() == mesh.euler_poincare_characteristic()
    quantized_vertices = encoded_vertices.astype(float) * scale
    quantized_mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(quantized_vertices), o3d.utility.Vector3iVector(faces))
    assert quantized_mesh.is_watertight(), f"Quantized mesh is not watertight: {name}"
    triangles = quantized_vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) / 2
    assert areas.min() > 1e-8
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(quantized_mesh))
    distances = scene.compute_distance(o3d.core.Tensor(np.asarray(mesh.vertices).astype("float32"))).numpy()
    return {
        "source": f"assembly_meshes/{name}_preview.stl",
        "position_scale_mm": scale,
        "position_component_type": "Int16" if integer_encoding else "Float32",
        "vertex_count": len(vertices),
        "triangle_count": len(faces),
        "source_triangle_count": len(mesh.triangles),
        "watertight": quantized_mesh.is_watertight(),
        "euler_characteristic": quantized_mesh.euler_poincare_characteristic(),
        "bounds_mm": [quantized_vertices.min(axis=0).round(3).tolist(), quantized_vertices.max(axis=0).round(3).tolist()],
        "max_source_vertex_error_mm": round(float(distances.max()), 6),
        "p99_source_vertex_error_mm": round(float(np.quantile(distances, 0.99)), 6),
        "positions": base64.b64encode(encoded_vertices.tobytes()).decode("ascii"),
        "indices": base64.b64encode(indices.tobytes()).decode("ascii"),
    }


def main():
    config = json.loads((ROOT / "design.json").read_text())
    parts = {name: part_payload(name, target) for name, target in [("head_base", 16000), ("camera_tilt_cradle", 10000)]}
    vertices = np.frombuffer(base64.b64decode(parts["head_base"]["positions"]), dtype="<f4").reshape(-1, 3) * parts["head_base"]["position_scale_mm"]
    rear = vertices[vertices[:, 1] < -130]
    gap = float(rear[rear[:, 0] > 0, 0].min() - rear[rear[:, 0] < 0, 0].max())
    assert abs(gap - config["rear_gap"]) < 0.3
    payload = {
        "revision": config["revision"], "units": "mm",
        "purpose": "Display only; use separate root STLs for printing.",
        "coordinate_system": "Neutral assembly; Z up, forward +Y, pitch axis X.",
        "position_encoding": "base64 little-endian XYZ with per-part component type and scale",
        "index_encoding": "base64 little-endian Uint16 triangle indices",
        "pivot": [0, config["pivot_y"], config["pivot_z"]],
        "pitch_degrees": config["checked_pitch_degrees"],
        "default_pitch_degrees": config["preview_pitch_degrees"],
        "rear_gap_mm": gap,
        "parts": parts,
    }
    target = ROOT / "viewer_geometry.json"
    target.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    assert target.stat().st_size < 450000
    print(json.dumps({name: {key: value for key, value in part.items() if key not in ("positions", "indices")} for name, part in parts.items()}, indent=2))
    print(f"Payload bytes: {target.stat().st_size}")


if __name__ == "__main__":
    main()

