"""Record one head-mounted ZED stereo RGB-D episode in schema-2 HDF5."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Iterable, NamedTuple


class HeadFrame(NamedTuple):
    left_rgb: object
    right_rgb: object
    depth_m: object
    image_timestamp_ns: int


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_episode(
    output: Path,
    frames: Iterable[HeadFrame],
    camera: dict,
    settings: dict,
) -> int:
    """Write RGB uint8, left-aligned depth float32, and one record per frame."""
    import h5py
    import numpy as np

    width, height = camera["left"]["image_size"]
    if width < 1 or height < 1 or list(camera["right"]["image_size"]) != [width, height]:
        raise ValueError("Both rectified images must have the same positive dimensions")
    output.mkdir(parents=True, exist_ok=False)
    partial = output / "episode.hdf5.partial"
    started = time.monotonic()
    metadata = {
        "schema_version": 2,
        "session_id": output.name,
        "status": "recording",
        "error": None,
        "created_utc": utc_now(),
        "saved_pairs": 0,
        "color_order": "RGB",
        "coordinate_system": "IMAGE",
        "depth_unit": "m",
        "video_fps": settings["fps"],
        "timestamp_note": "ZED SDK TIME_REFERENCE.IMAGE in nanoseconds, shared by the stereo pair",
        "cameras": {"head": camera},
        "settings": settings,
    }
    fields = (
        ("head_left_rgb", (height, width, 3), np.dtype("uint8")),
        ("head_right_rgb", (height, width, 3), np.dtype("uint8")),
        ("head_depth_m", (height, width), np.dtype("<f4")),
    )
    count = 0
    previous_timestamp = 0
    with h5py.File(partial, "x") as store:
        store.attrs.update(schema_version=2, committed_frames=0,
                           metadata_json=json.dumps(metadata, allow_nan=False))
        records = store.create_dataset("frames", shape=(0,), maxshape=(None,),
                                       dtype=h5py.string_dtype("utf-8"))
        data = store.create_group("data")
        datasets = [
            data.create_dataset(name, shape=(0, *shape), maxshape=(None, *shape),
                                chunks=(1, *shape), dtype=dtype)
            for name, shape, dtype in fields
        ]
        for frame in frames:
            timestamp = int(frame.image_timestamp_ns)
            if timestamp <= previous_timestamp:
                raise ValueError("ZED image timestamps must be positive and strictly increasing")
            for array, (name, shape, dtype), dataset in zip(frame[:3], fields, datasets):
                array = np.asarray(array)
                if array.shape != shape or array.dtype != dtype:
                    raise ValueError(f"{name}: expected {shape} {dtype}, got {array.shape} {array.dtype}")
                dataset.resize(count + 1, axis=0)
                dataset[count] = array
            records.resize(count + 1, axis=0)
            records[count] = json.dumps({"index": count, "head": {"image_timestamp_ns": timestamp}})
            previous_timestamp = timestamp
            count += 1
        if count == 0:
            raise RuntimeError("No frames recorded. Check the camera or use a longer duration.")
        ended = utc_now()
        metadata.update(status="completed", saved_pairs=count, ended_utc=ended,
                        saved_utc=ended, elapsed_seconds=time.monotonic() - started)
        store.attrs.update(committed_frames=count, metadata_json=json.dumps(metadata, allow_nan=False))
    partial.replace(output / "episode.hdf5")
    return count


def _camera_metadata(camera_info) -> dict:
    config = camera_info.camera_configuration
    calibration = config.calibration_parameters
    size = [int(config.resolution.width), int(config.resolution.height)]

    def rectified(eye) -> dict:
        if eye.fx <= 0 or eye.fy <= 0:
            raise ValueError("ZED returned invalid camera intrinsics")
        return {
            "K": [[float(eye.fx), 0, float(eye.cx)],
                  [0, float(eye.fy), float(eye.cy)], [0, 0, 1]],
            "image_size": size,
            "rectified": True,
        }

    baseline = float(calibration.get_camera_baseline())
    if not math.isfinite(baseline) or baseline <= 0:
        raise ValueError("ZED returned an invalid stereo baseline")
    return {
        "serial": int(camera_info.serial_number),
        "left": rectified(calibration.left_cam),
        "right": rectified(calibration.right_cam),
        "stereo_baseline_m": baseline,
        # Preserve the SDK's rectified stereo transform with metre translations.
        "stereo_transform_m": calibration.stereo_transform.m.tolist(),
    }


def _capture_frames(camera, sl, resolution, seconds):
    import numpy as np

    left, right, depth = sl.Mat(), sl.Mat(), sl.Mat()
    runtime = sl.RuntimeParameters()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status = camera.grab(runtime)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED grab failed: {status}")
        if time.monotonic() >= deadline:
            break
        timestamp = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        for label, status in (
            ("left RGB", camera.retrieve_image(left, sl.VIEW.LEFT, resolution=resolution)),
            ("right RGB", camera.retrieve_image(right, sl.VIEW.RIGHT, resolution=resolution)),
            ("depth", camera.retrieve_measure(depth, sl.MEASURE.DEPTH, resolution=resolution)),
        ):
            if status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f"Could not retrieve {label}: {status}")
        yield HeadFrame(
            np.ascontiguousarray(left.get_data()[..., 2::-1]),
            np.ascontiguousarray(right.get_data()[..., 2::-1]),
            np.asarray(depth.get_data(), dtype="<f4"),
            int(timestamp),
        )


def record_zed(output: Path, seconds: float, resolution: str, fps: int) -> int:
    # Keep SDK and array dependencies out of the help path.
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    try:
        import h5py  # Ensure the output writer is available before opening the camera.
        import numpy
        import pyzed.sl as sl
    except ImportError as error:
        raise RuntimeError("Install the ZED SDK with its matching Python API (pyzed), NumPy and h5py.") from error

    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, resolution)
    init.camera_fps = fps
    init.depth_mode = sl.DEPTH_MODE.NEURAL
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    camera = sl.Camera()
    try:
        status = camera.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Could not open ZED camera: {status}")
        info = camera.get_camera_information()
        actual = info.camera_configuration
        settings = {
            "camera": "head",
            "zed_resolution": resolution,
            "fps": float(actual.fps),
            "requested_fps": fps,
            "zed_depth_mode": "NEURAL",
        }
        frames = _capture_frames(camera, sl, actual.resolution, seconds)
        return write_episode(output, frames, _camera_metadata(info), settings)
    finally:
        camera.close()


def positive_seconds(value: str) -> float:
    seconds = float(value)
    if seconds <= 0 or not math.isfinite(seconds):
        raise argparse.ArgumentTypeError("seconds must be a positive finite number")
    return seconds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this episode")
    parser.add_argument("--seconds", type=positive_seconds, required=True, help="Recording time after opening the camera")
    parser.add_argument("--resolution", choices=("VGA", "HD720", "HD1080", "HD2K"), default="HD720")
    parser.add_argument("--fps", type=int, default=15, help="Requested camera frame rate (default: 15)")
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps must be positive")
    try:
        output = args.output.expanduser()
        count = record_zed(output, args.seconds, args.resolution, args.fps)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"ZED recording failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "ZED recording interrupted. Any partial file was retained.\n")
    print(f"Recorded {count} frames to {output / 'episode.hdf5'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
