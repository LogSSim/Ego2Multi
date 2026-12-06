"""Extract recorded actions while retaining real primary-tag frames in single-tag captures."""
from pathlib import Path
import subprocess
import sys

import numpy as np


def recover_wilor(target):
    import prepare
    from prepare_new_capture_batch import sha, write

    sys.path.insert(0, str(prepare.ROOT / "scripts"))
    from estimate_hand_pose_wilor_official import load_model, process_episode

    name = "hand_pose_wilor_official.npz"
    source = target / name
    with np.load(source, allow_pickle=False) as packed:
        original = dict(packed)
    present = original["output_present"][:, 0] & np.isfinite(original["mano_betas"][:, 0]).all(1)
    if present.all():
        return
    folder = target / "detector_640"
    folder.mkdir(exist_ok=True)
    for field in ("metadata.json", "frames.jsonl", "frames"):
        link = folder / field
        if not link.exists():
            link.symlink_to((target / field).resolve(), target_is_directory=field == "frames")
    fallback = folder / name
    if not fallback.is_file():
        runtime = load_model()
        runtime[2].overrides["imgsz"] = 640
        process_episode(folder, runtime, .3, None, "left", (0., 0., 1., 1.), write_overlay=False)
    with np.load(fallback, allow_pickle=False) as packed:
        retry = dict(packed)
    ids = original["frame_index"]
    missing = ~present
    for key in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "camera_matrix",
                "mano_faces", "operation_hand", "inference_hand"):
        np.testing.assert_array_equal(original[key], retry[key])
    detected = retry["output_present"][:, 0] & np.isfinite(retry["mano_betas"][:, 0]).all(1)
    if not detected[missing].all() or not np.all(retry["detection_confidence"][missing, 0] >= .3):
        raise ValueError(f"Missing genuine WiLoR detections at 640 px: {ids[missing & ~detected].tolist()}")
    # Require the independent track to agree with the original hand on both
    # measured sides of each gap before accepting observations inside it.
    neighbors = present & (np.r_[False, missing[:-1]] | np.r_[missing[1:], False])
    a, b = original["hand_bbox"][neighbors, 0], retry["hand_bbox"][neighbors, 0]
    overlap = np.maximum(0., np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2])).prod(1)
    union = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - overlap
    if not neighbors.any() or not np.all(overlap / union >= .35):
        raise ValueError("Independent WiLoR tracks did not identify the same hand around the gap")
    for key, values in original.items():
        if values.ndim > 0 and len(values) == len(ids) and key not in ("mano_faces", "camera_matrix"):
            result = values.astype(np.result_type(values, retry[key]), copy=True)
            result[missing] = retry[key][missing]
            original[key] = result
    copied = folder / "original_incomplete.npz"
    if not copied.is_file():
        copied.hardlink_to(source)
    pending = source.with_name("hand_pose_wilor_official.recovered.npz")
    np.savez_compressed(pending, **original)
    write(folder / "recovery.json", dict(source_sha256=sha(copied), recovered_sha256=sha(pending),
          fallback_sha256=sha(fallback), measured_frame_ids=ids[missing].tolist(), detector_input_px=640,
          confidence_threshold=.3, minimum_neighbor_iou=float(np.min(overlap / union))))
    pending.replace(source)


def main():
    import prepare
    from prepare_stack import main as prepare_stack

    calibrate_pair = prepare.marker_pose

    def marker_pose(transforms):
        visible = np.isfinite(transforms).all(axis=(2, 3))
        common = int(visible.all(axis=1).sum())
        if common >= 3:
            return calibrate_pair(transforms)
        primary = visible[:, 0]
        if not primary.any():
            raise ValueError("No stereo observation of the primary marker")
        evidence = dict(samples=common, primary_stereo_frames=int(primary.sum()),
                        backup_stereo_frames=int(visible[:, 1].sum()), backup_transform_available=False)
        return transforms[:, 0].copy(), primary.astype('u1'), np.full((4, 4), np.nan), evidence

    components = prepare.hand_components

    def hand_components(name, batch, stage, calibration, out):
        try:
            components(name, batch, stage, calibration, out)
        except RuntimeError as error:
            if stage != "wilor" or "missing actual detections" not in str(error):
                raise
            target = batch / "work_v6" / "episodes" / name
            subprocess.run([sys.executable, __file__, "recover-wilor", str(target)], check=True)
            components(name, batch, stage, calibration, out)

    prepare.hand_components = hand_components
    prepare.marker_pose = marker_pose
    prepare_stack()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "recover-wilor":
        recover_wilor(Path(sys.argv[2]))
    else:
        main()
