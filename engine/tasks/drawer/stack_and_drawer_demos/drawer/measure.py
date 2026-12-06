"""Measure the cabinet and upper-drawer travel in the shared AprilTag frame."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.optimize import minimize_scalar

from geometry import detect, marker_pose
from skill_marker_geometry import consensus


IMAGE_SIZE = (640, 360)
ENDPOINT_SAMPLES = 7


def load_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def resize_stereo(camera):
    result = dict(camera)
    for eye in ("left", "right"):
        result[eye] = dict(camera[eye])
        matrix = np.array(camera[eye]["K"])
        matrix[:2] *= .5
        result[eye]["K"] = matrix.tolist()
    return result


def project(points, intrinsic, camera):
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    projected = optical @ intrinsic.T
    return projected[..., :2] / projected[..., 2:3]


def rays(pixels, intrinsic, camera):
    point = np.c_[pixels, np.ones(len(pixels))]
    return point @ np.linalg.inv(intrinsic).T @ camera[:3, :3].T


def on_plane(pixels, intrinsic, camera, normal, offset):
    view = rays(pixels, intrinsic, camera)
    origin = camera[:3, 3]
    distance = (offset - origin @ normal) / (view @ normal)
    return origin + distance[:, None] * view


def top_outline(rgb, intrinsic, camera, midpoint, wide=False):
    red, green, blue = rgb.astype("i2").transpose(2, 0, 1)
    center = project(midpoint + [0., 0., .155], intrinsic, camera)
    yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    br, gr, bg = (27, 17, 5) if wide else (36, 23, 8)
    vertical = (-70, 145) if wide else (-70, 70)
    mask = ((blue - red > br) & (green - red > gr) & (blue - green > bg)
            & (abs(xx - center[0]) < 116) & (yy - center[1] > vertical[0])
            & (yy - center[1] < vertical[1]))
    mask = cv2.morphologyEx(mask.astype("u1"), cv2.MORPH_CLOSE, np.ones((3, 3), "u1"))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = [c for c in contours if 1000 < cv2.contourArea(c) < 8500]
    if wide:
        candidates = [c for c in candidates if cv2.contourArea(c) > .65 * np.prod(cv2.boundingRect(c)[2:])]
    if not candidates:
        raise ValueError("Cabinet's blue top is missing")
    contour = max(candidates, key=cv2.contourArea)
    return contour[:, 0, :], cv2.boundingRect(contour)


def measure_top(left, right, stereo, marker_from_left, midpoint, wide=False):
    intrinsics = [np.asarray(stereo[eye]["K"]) for eye in ("left", "right")]
    right_shift = np.eye(4)
    right_shift[0, 3] = stereo["stereo_baseline_m"]
    cameras = [marker_from_left, marker_from_left @ right_shift]
    (first, bounds), (second, _) = [
        top_outline(image, intrinsic, camera, midpoint, wide=wide)
        for image, intrinsic, camera in zip((left, right), intrinsics, cameras, strict=True)
    ]
    boundary = np.ones(right.shape[:2], "u1")
    boundary[second[:, 1], second[:, 0]] = 0
    distance = cv2.distanceTransform(boundary, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    vertical = np.array((0., 0., 1.))

    def score(height):
        world = on_plane(first, intrinsics[0], cameras[0], vertical, height)
        uv = project(world, intrinsics[1], cameras[1]).astype("f4")
        error = cv2.remap(distance, uv[:, 0, None], uv[:, 1, None], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=100).ravel()
        return float(np.mean(np.sort(error)[:int(.85 * len(error))]))

    grid = np.linspace(.075, .230, 32)
    center = grid[np.argmin([score(z) for z in grid])]
    fit = minimize_scalar(score, bounds=(center - .006, center + .006), method="bounded")
    height = float(fit.x)
    world = on_plane(first, intrinsics[0], cameras[0], vertical, height)
    center, lengths, angle = cv2.minAreaRect(world[:, :2].astype("f4"))
    axis = np.array((np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))))
    if abs(axis[0]) < abs(axis[1]):
        axis, lengths = np.array((axis[1], -axis[0])), lengths[::-1]
    axis *= np.sign(axis[0])
    basis = np.array([[axis[0], -axis[1]], [axis[1], axis[0]]])
    low, high = np.quantile((world[:, :2] - center) @ basis, (.01, .99), axis=0)
    center = np.array(center) + basis @ ((low + high) / 2)
    return dict(center=center, axis=axis, dimensions=np.r_[high-low, height],
                edge_error_px=float(fit.fun), bounds=bounds)


def knob_pixel(rgb, bounds, opened, wide=False):
    red, green, blue = rgb.astype("i2").transpose(2, 0, 1)
    u, v, width, height = bounds
    yy, xx = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    bottom = v + height - 1
    lower, upper = (24, 62) if opened else (2, 23)
    if wide and opened:
        lower, upper = max(12, .30 * height), max(62, 1.30 * height)
    br, bg, gr = (22, 8, 4) if wide and opened else (29, 15, 8)
    mask = ((blue - red > br) & (blue - green > bg) & (green - red > gr)
            & (abs(xx - (u + width/2)) < .24*width)
            & (yy > bottom + lower) & (yy < bottom + upper))
    _, _, components, centers = cv2.connectedComponentsWithStats(mask.astype("u1"))
    viable = [i for i in range(1, len(centers)) if 12 <= components[i, 4] <= 220]
    if not viable:
        raise ValueError("Upper drawer knob is not visible")
    if wide and not opened:
        return centers[min(viable, key=lambda i: centers[i, 1])]
    offset = .74 * height if wide else 42 if opened else 11
    target = bottom + offset
    return centers[min(viable, key=lambda i: abs(centers[i, 1] - target))]


def estimate_props(rgb, intrinsic, camera, cabinet_xy):
    """Locate the visible distractors and give their collision proxies a table footprint."""
    image = rgb.astype("i2")
    red, green, blue = image.transpose(2, 0, 1)
    filters = {
        "red_cube": ((red-green > 42) & (red-blue > 38), "box", (.027,.026,.025), (.75,.06,.035,1)),
        "green_cube": ((green-red > 44) & (green-blue > 39), "box", (.025,.024,.024), (.16,.78,.06,1)),
        "lemon": ((red > 142) & (green > 124) & (green-blue > 54), "ellipsoid", (.033,.025,.021),
                  (.84,.75,.04,1)),
        "grapes": ((red-green > 22) & (blue-green >= 0) & (red < 118), "ellipsoid", (.072,.040,.025),
                   (.26,.055,.10,1)),
        "blue_cup": ((blue-red > 26) & (green-red > 17), "cylinder", (.049,.043),
                     (.33,.62,.73,1)),
    }
    yy, xx = np.indices(rgb.shape[:2])
    uv = np.c_[xx.ravel(), yy.ravel()]
    result = {}
    for name, (mask, kind, size, rgba) in filters.items():
        z = size[-1]
        xyz = on_plane(uv, intrinsic, camera, (0., 0., 1.), z).reshape(*rgb.shape[:2], 3)
        preferred = ((xyz[..., 0] > -.53) & (xyz[..., 0] < .085)
                     & (xyz[..., 1] > -.15) & (xyz[..., 1] < .58)
                     & (np.linalg.norm(xyz[..., :2]-cabinet_xy, axis=-1) > .13))
        if name == "blue_cup":
            preferred &= xyz[..., 1] < .072
        mask = cv2.morphologyEx((mask & preferred).astype("u1"), cv2.MORPH_CLOSE,
                                np.ones((5,5), "u1"))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if len(stats) < 2:
            continue
        component = 1 + np.argmax(stats[1:, 4])
        if stats[component, 4] < 75:
            continue
        point = np.median(xyz[labels == component], axis=0)
        result[name] = dict(type=kind, pos=point.tolist(), size=list(size), rgba=list(rgba))
    return result


def capture_endpoints(folder):
    with h5py.File(folder / "episode.hdf5") as capture:
        count = int(capture.attrs["committed_frames"])
        meta = json.loads(capture.attrs["metadata_json"])
        first = np.arange(0, ENDPOINT_SAMPLES * 2, 2)
        last = count - 1 - first[::-1]
        indices = np.r_[first, last]
        images = {
            role: np.array([[capture[f"data/{role}_{eye}_rgb"][i, ::2, ::2]
                             for eye in ("left", "right")] for i in indices])
            for role in ("head", "fix") if role in meta["cameras"]
        }
    return meta, indices, images


def estimate(name, meta, indices, images, first_count, fixed_reference=None):
    head = resize_stereo(meta["cameras"]["head"])
    stereo, errors = detect(images["head"], head)
    both = np.isfinite(stereo).all(axis=(1, 2, 3))
    if not both.any():
        raise ValueError(f"No simultaneous marker observations in {name}")
    known = (np.linalg.inv(stereo[both, 0]) @ stereo[both, 1])[0]
    selected, valid, relation, evidence = marker_pose(stereo, known)
    cameras = np.full_like(selected, np.nan)
    cameras[valid > 0] = np.linalg.inv(selected[valid > 0])
    intrinsic = np.asarray(head["left"]["K"])
    wide = "fix" not in images
    tops, rejected = [], []
    for index in np.flatnonzero(valid):
        camera = cameras[index]
        pair = images["head"][index]
        try:
            top = measure_top(*pair, head, camera, relation[:3, 3]/2, wide=wide)
            knob = knob_pixel(pair[0], top["bounds"], opened=index < first_count, wide=wide)
        except ValueError as error:
            rejected.append((int(indices[index]), str(error)))
            continue
        tops.append((index, camera, top, knob))
    if sum(i < first_count for i, *_ in tops) < 2 or sum(i >= first_count for i, *_ in tops) < 2:
        raise ValueError(f"Insufficient visible endpoints for {name}: {rejected}")
    plausible = [row for row in tops if row[2]["edge_error_px"] < 2.5]
    if sum(i < first_count for i, *_ in plausible) >= 2 and sum(i >= first_count for i, *_ in plausible) >= 2:
        tops = plausible
    center = np.median([t["center"] for _, _, t, _ in tops], axis=0)
    axis = np.median([t["axis"] for _, _, t, _ in tops], axis=0)
    axis /= np.linalg.norm(axis)
    dimensions = np.median([t["dimensions"] for _, _, t, _ in tops], axis=0)
    depth, width, height = dimensions
    inward = np.r_[axis, 0.]
    width_axis = np.r_[-axis[1], axis[0], 0.]
    # The center of the round knob sits ahead of the face's outer surface.
    face = center @ axis - depth / 2
    knob_standoff = .015
    closed = np.array([on_plane([uv], intrinsic, camera, inward, face - knob_standoff)[0]
                       for i, camera, _, uv in tops if i >= first_count])
    knob_z = float(np.median(closed[:, 2]))
    opened = np.array([on_plane([uv], intrinsic, camera, (0., 0., 1.), knob_z)[0]
                       for i, camera, _, uv in tops if i < first_count])
    travel = float(face - knob_standoff - np.median(opened @ inward))
    handle_y = float(np.median(closed @ width_axis) - center @ width_axis[:2])
    if not (.04 < travel < .15 and .085 < height < .24 and .055 < knob_z < height+.008
            and abs(handle_y) < width/4):
        raise ValueError(f"Implausible drawer measurements for {name}: {travel=}, {height=}, {knob_z=}, {handle_y=}")
    if "fix" in images:
        fix = resize_stereo(meta["cameras"]["fix"])
        measured_fix, _ = detect(images["fix"], fix)
        detected = np.isfinite(measured_fix).all(axis=(2, 3))
        fix_backup = measured_fix[detected[:, 1], 1]
        if detected[:, 0].any():
            fix_backup = np.concatenate([fix_backup, measured_fix[detected[:, 0], 0] @ relation])
        fix_fields = dict(fix_intrinsic=meta["cameras"]["fix"]["left"]["K"],
                          fix_stereo_visible=int(np.count_nonzero(detected)))
    elif fixed_reference is not None:
        fix_backup = np.empty((0, 4, 4))
        fix_fields = dict(fix_intrinsic=fixed_reference["fix_intrinsic"],
                          T_marker_fix=fixed_reference["T_marker_fix"], fix_stereo_visible=0,
                          fix_calibration_reference=fixed_reference["episode"])
    else:
        raise ValueError(f"Head-only capture {name} needs the fixed simulation camera calibration")
    result = dict(
        episode=name, center_xy_m=center.tolist(), yaw_rad=float(np.arctan2(axis[1], axis[0])),
        cabinet_depth_m=float(depth), cabinet_width_m=float(width), cabinet_height_m=float(height),
        handle_height_m=knob_z, handle_offset_y_m=handle_y, handle_standoff_m=knob_standoff,
        recorded_travel_m=travel, open_handle_xyz_m=np.median(opened, axis=0).tolist(),
        closed_handle_xyz_m=np.median(closed, axis=0).tolist(),
        head_intrinsic=np.asarray(meta["cameras"]["head"]["left"]["K"]).tolist(),
        T_marker_head=cameras[np.flatnonzero(valid)[0]].tolist(),
        T_primary_backup=relation.tolist(), marker_relation_fit=evidence,
        marker_valid_frames=int(np.count_nonzero(valid)),
        marker_stereo_p50_px=float(np.nanmedian(errors)) * 2,
        endpoint_frames=[int(indices[i]) for i, *_ in tops],
        top_edge_p50_px=float(np.median([t["edge_error_px"] for _, _, t, _ in tops])) * 2,
        open_travel_range_m=(face - knob_standoff - opened @ inward).tolist(),
        closed_knob_z_samples_m=closed[:, 2].tolist(),
        fixture_note="Table plane at the marker, flat; cabinet sides and a linear sliding top tray.",
        props=estimate_props(images["head"][tops[0][0], 0], intrinsic, tops[0][1], center),
        **fix_fields,
    )
    return result, fix_backup


def run(captures, samples, out):
    cv2.setNumThreads(1)
    rows, fixed = {}, {}
    if samples is not None:
        with np.load(samples) as archive:
            for field in archive.files:
                if field.endswith("_frame_index"):
                    name = field.removesuffix("_frame_index")
                    images = {kind: np.stack([archive[f"{name}_{kind}_{eye}_rgb"]
                                              for eye in ("left", "right")], 1) for kind in ("head", "fix")}
                    rows[name], fixed[name] = estimate(name, json.loads(str(archive[name+"_metadata"])),
                                                        archive[field], images, 3)
    else:
        for folder in sorted(captures.glob("episode_20261201_*")):
            name = folder.name
            rows[name], fixed[name] = estimate(name, *capture_endpoints(folder), ENDPOINT_SAMPLES)
    references = [values for values in fixed.values() if len(values) >= 3]
    if not references:
        raise ValueError("No visible fixed-camera calibration samples")
    reference, quality = consensus(np.concatenate(references), translation_limit=.025,
                                   angle_limit_deg=8.)
    for name, row in rows.items():
        relation = np.asarray(row["T_primary_backup"])
        row["T_marker_fix"] = (relation @ np.linalg.inv(reference)).tolist()
        row["fix_backup_calibration"] = quality
        row["fix_calibration_episodes"] = [episode for episode in fixed if len(fixed[episode]) >= 3]
        write_json(out / (name + ".json"), row)
        print(name, "travel_mm", round(row["recorded_travel_m"] * 1000, 1),
              "cabinet_mm", [round(row[f"cabinet_{axis}_m"]*1000, 1) for axis in ("depth", "width", "height")],
              "handle height", round(row["handle_height_m"]*1000, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--captures", type=Path)
    inputs.add_argument("--samples", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.captures, args.samples, args.out)
