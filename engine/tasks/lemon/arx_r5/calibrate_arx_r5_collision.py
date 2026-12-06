"""Build ARX R5 finger colliders from the visual meshes in the figure asset."""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull


def read_mesh(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        values = line.split()
        if values and values[0] == "v":
            vertices.append([float(value) for value in values[1:4]])
        elif values and values[0] == "f":
            indices = [int(value.split("/")[0]) for value in values[1:]]
            faces.append([index - 1 if index > 0 else len(vertices) + index for index in indices])
    return np.asarray(vertices), faces


def clip_polygon(polygon, x, sign):
    clipped = []
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0), strict=True):
        a, b = sign * (start[0] - x), sign * (end[0] - x)
        if a >= 0:
            clipped.append(start)
        if (a < 0 < b) or (b < 0 < a):
            clipped.append(start + a / (a - b) * (end - start))
    return np.asarray(clipped)


def write_hull(path, vertices, faces, low, high):
    points = []
    for face in faces:
        polygon = clip_polygon(vertices[face], low, 1)
        points.extend(clip_polygon(polygon, high, -1))
    points = np.unique(np.round(points, 9), axis=0)
    hull = ConvexHull(points)
    indices = {int(index): i for i, index in enumerate(hull.vertices, 1)}
    with path.open("w") as stream:
        for x, y, z in points[hull.vertices]:
            stream.write(f"v {x:.9f} {y:.9f} {z:.9f}\n")
        for corner_indices, plane in zip(hull.simplices, hull.equations, strict=True):
            a, b, c = corner_indices
            if np.cross(points[b] - points[a], points[c] - points[a]) @ plane[:3] < 0:
                b, c = c, b
            stream.write(f"f {indices[a]} {indices[b]} {indices[c]}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--keep-single-hulls", action="store_true")
    args = parser.parse_args()
    tree = ET.parse(args.original)
    mesh_dir = args.original.parent / tree.find("compiler").get("meshdir")
    if args.out.parent.resolve() != args.original.parent.resolve():
        raise ValueError("Write the calibrated model beside the original mesh directory")

    # The gear racks pass one another. Their convex approximations overlap
    # even at a wide opening. The slide limits prevent the pad faces crossing.
    ET.SubElement(tree.find("contact"), "exclude", body1="link7", body2="link8")
    if not args.keep_single_hulls:
        spans = ((-.020, .003), (.003, .047), (.047, .072))
        for link in ("link7", "link8"):
            body = tree.find(f".//body[@name='{link}']")
            old = body.find(f"geom[@name='{link}_collider_0']")
            body.remove(old)
            vertices, faces = read_mesh(mesh_dir / f"{link}_visual_0.obj")
            for index, (low, high) in enumerate(spans):
                name = f"{link}_collider_{index}"
                write_hull(mesh_dir / f"{name}.obj", vertices, faces, low, high)
                ET.SubElement(tree.find("asset"), "mesh", name=name, file=f"{name}.obj")
                ET.SubElement(body, "geom", dict(old.attrib, name=name, mesh=name))
    ET.indent(tree, space="  ")
    tree.write(args.out, encoding="unicode")


if __name__ == "__main__":
    main()
