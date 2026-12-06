"""Fit the two block resets, task props, and camera poses from calibrated stereo RGB-D."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from geometry import MARKER_SIZE_M, detect, marker_pose
from scene_fit import fit_shape, pose_views, principal_extent
from transport import digest, json_write

ROLES = ("head", "fix")
OBJECTS = ("red", "green", "lemon", "grapes", "bowl")
SAMPLE_ROWS = (0, 2, 4, 6, 8, 10)


def measured_camera(file, frames, camera, role):
    images = [file["data/" + role + "_" + key][list(frames)]
              for key in ("left_rgb", "right_rgb", "depth_m")]
    tag_options, errors = detect(zip(*images[:2]), camera)
    visible = np.isfinite(tag_options[:, 0]).all(axis=(1, 2))
    if np.count_nonzero(np.isfinite(tag_options).all(axis=(2, 3)).all(axis=1)) >= 3:
        poses, source, _, _ = marker_pose(tag_options)
    else:
        poses, source = tag_options[:, 0], visible.astype(np.uint8)
    if not np.any(source):
        raise ValueError(f"No calibrated tabletop tag in {role} reset frames")
    first = int(np.flatnonzero(source)[0])
    matrix = np.linalg.inv(poses[first])
    return images, poses, dict(
        K=camera["left"]["K"], T_marker_camera=matrix.tolist(),
        camera_serial=camera.get("serial_number", camera.get("serial")), image_size=[1280, 720],
        source_row=int(frames[first]), marker_sources=source.tolist(),
        primary_median_error_px=float(np.median(errors[visible, 0])) if visible.any() else None,
    )


def reconstruct(file, metadata):
    samples = [row for row in SAMPLE_ROWS if row < len(file["frames"])]
    captures = {}
    for role in ROLES:
        camera = metadata["cameras"][role]
        captures[role] = (*measured_camera(file, samples, camera, role), camera)
    output = dict(tag_edge_m=MARKER_SIZE_M, sampled_rows=samples,
                  cameras={role: captures[role][2] for role in ROLES})

    for name in OBJECTS:
        clouds, colors, observations = [], [], []
        observed_roles = {}
        for role, (images, poses, _, camera) in captures.items():
            cloud, color, contours = pose_views(*images, camera, poses, name)
            if len(cloud):
                observed_roles[role] = len(cloud)
                clouds.append(cloud)
                colors.append(color)
                observations.extend(contours)
        if not clouds:
            if name in ("red", "green"):
                raise ValueError(f"Neither camera measured the {name} block")
            output["cup" if name == "bowl" else name] = None
            continue

        points = np.concatenate(clouds)
        center, yaw, extent = principal_extent(points)
        fit = fit_shape(points, observations, name) if name in ("red", "green") else None
        low, high = np.quantile(points, [.05, .95], axis=0)
        output["cup" if name == "bowl" else name] = dict(
            initial_xyz_depth_m=center.tolist(), yaw_depth_rad=yaw,
            horizontal_extent_m=extent.tolist(), bounds_z_m=[float(low[2]), float(high[2])],
            color_rgb=np.median(np.concatenate(colors), axis=0).astype(int).tolist(),
            fit=fit, points_by_camera=observed_roles,
        )
        if name in ("red", "green") and fit is None:
            raise ValueError(f"No {name} stereo silhouette fit")
    separation = np.linalg.norm(np.subtract(output["red"]["fit"]["parameters"][:2],
                                            output["green"]["fit"]["parameters"][:2]))
    if separation < .055:
        raise ValueError("The two cubes are not observed as separate tabletop objects at reset")
    return output


def fit_episode(data, out, episode, inventory):
    source = data / episode / "episode.hdf5"
    provenance = out / "transfer" / f"{episode}.verified.json"
    original = json.loads(provenance.read_text())["files"]["episode.hdf5"]
    target = out / "reset_geometry" / f"{episode}.json"
    if target.is_file():
        previous = json.loads(target.read_text())
        if previous["capture_original_sha256"] == original["sha256"]:
            return previous
    with h5py.File(source, "r") as capture:
        metadata = json.loads(capture.attrs["metadata_json"])
        if metadata != inventory["metadata"] or len(capture["frames"]) != inventory["frames"]:
            raise ValueError(f"Capture metadata does not match the upload inventory for {episode}")
        geom = reconstruct(capture, metadata)
    geom.update(episode=episode, source_frames=inventory["frames"],
                capture_original_sha256=original["sha256"],
                original_receipt_sha256=digest(provenance))
    json_write(target, geom)
    return geom


def batch(data, out, entries, split):
    (out / "reset_geometry").mkdir(exist_ok=True)
    records = {}
    errors = {}
    with ThreadPoolExecutor(max_workers=6) as workers:
        jobs = {ep: workers.submit(fit_episode, data, out, ep, row) for ep, row in entries.items()}
        for ep, job in jobs.items():
            try:
                records[ep] = job.result()
                print(ep, "measured reset", flush=True)
            except Exception as err:
                errors[ep] = str(err)
                print(ep, errors[ep], flush=True)
    sizes = [records[ep][color]["fit"]["parameters"][3] for ep in split["train"] if ep in records
             for color in ("red", "green")]
    if not sizes:
        raise ValueError("No source measurements for block size")
    dimensions = dict(edge_m=float(np.median(sizes)), cube_mass_kg=.045,
                      fit_edge_range_m=[float(min(sizes)), float(max(sizes))],
                      geometry_reference_episodes=[ep for ep in split["train"] if ep in records])
    json_write(out / "dimensions.json", dimensions)
    json_write(out / "geometry_status.json", dict(reconstructed=len(records), errors=errors, complete=True))
    return records, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cli = parser.parse_args()
    cv2.setNumThreads(1)
    inventory = json.loads((cli.out / "transfer/inventory.json").read_text())
    split = json.loads((cli.out / "split.json").read_text())
    batch(cli.data, cli.out, inventory["episodes"], split)
