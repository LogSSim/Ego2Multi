#!/usr/bin/env python3
"""Stage a selected stereo camera for the existing left-hand nn_v5 pipeline.

Each invocation owns one source episode and one independent staging batch.
Camera fields, intrinsics and timestamps are copied without resizing under the
legacy ``zed`` aliases. Marker conversion and trajectory postprocessing run
separately. The original workers currently support the anatomical left hand.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Configuration:
    source_episode: Path
    batch: Path
    camera_role: str = "head"
    reference_camera_role: str = "fix"
    hand_calibration: Path | None = None

    @property
    def episode(self):
        return self.source_episode.name

    def validate(self):
        if self.batch == self.source_episode or self.batch.is_relative_to(self.source_episode):
            raise ValueError("Staging batch must be outside the original episode")
        if not self.episode.startswith("episode_"):
            raise ValueError("Source basename must begin with episode_ for the original workers")
        for area in (self.batch / "grasp", self.batch / "work_v6/episodes", self.batch / "nn_v5/episodes"):
            if area.exists() and any(path.is_dir() and path.name != self.episode for path in area.iterdir()):
                raise ValueError("Use an independent staging batch for each source episode")
        for role in (self.camera_role, self.reference_camera_role):
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", role):
                raise ValueError("Camera roles must be recorder field prefixes")
        if self.hand_calibration is not None:
            calibration = load_json(self.hand_calibration)
            if calibration.get("hand") != "left":
                raise ValueError("The current nn_v5 adapter requires a left-hand calibration")
            lengths = np.asarray(calibration["bone_lengths_m"], float)
            offsets = np.asarray(calibration["palm_base_offsets_m"], float)
            if lengths.shape != (15,) or offsets.shape != (5, 3) or not np.isfinite(offsets).all() or not np.isfinite(lengths).all() or (lengths <= 0).any():
                raise ValueError("Invalid fixed hand dimensions")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text())


def source_metadata(config: Configuration) -> dict:
    metadata = load_json(config.source_episode / "metadata.json")
    if metadata.get("status") != "completed" or metadata.get("error") is not None:
        raise RuntimeError("Source capture is not completed")
    if int(metadata.get("saved_pairs", -1)) <= 0:
        raise RuntimeError("Source capture has no saved frame pairs")
    cameras = metadata.get("cameras", {})
    if config.camera_role not in cameras:
        raise RuntimeError(f"Camera role {config.camera_role!r} is absent from metadata")
    camera = cameras[config.camera_role]
    if not (camera["left"].get("rectified") and camera["right"].get("rectified")):
        raise RuntimeError("Selected camera is not a rectified stereo pair")
    if not 0 < float(camera.get("stereo_baseline_m", 0.0)) < np.inf:
        raise RuntimeError("Selected camera has no positive finite stereo baseline")
    for eye in ("left", "right"):
        matrix = np.asarray(camera[eye]["K"], float)
        size = np.asarray(camera[eye]["image_size"], int)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
            raise RuntimeError("Invalid rectified camera matrix")
        if size.shape != (2,) or (size <= 0).any():
            raise RuntimeError("Invalid calibrated image size")
    if camera["left"]["image_size"] != camera["right"]["image_size"]:
        raise RuntimeError("Original stereo workers require equal image dimensions")
    return metadata


def source_records(config: Configuration, metadata: dict) -> list[dict]:
    records = [json.loads(line) for line in (config.source_episode / "frames.jsonl").read_text().splitlines() if line.strip()]
    if len(records) != int(metadata["saved_pairs"]):
        raise RuntimeError("frames.jsonl and saved_pairs disagree")
    if [int(row["index"]) for row in records] != list(range(len(records))):
        raise RuntimeError("Source frame indices are not contiguous")
    for row in records:
        if config.camera_role not in row or "file" not in row:
            raise RuntimeError("Source frame record lacks selected-camera timestamp or file")
        path = (config.source_episode / row["file"]).resolve()
        if path.parent != (config.source_episode / "frames").resolve() or path.suffix != ".npz":
            raise RuntimeError("Recorded NPZ must be directly inside the source frames directory")
    timestamps = np.asarray([row[config.camera_role]["image_timestamp_ns"] for row in records], np.int64)
    if (np.diff(timestamps) <= 0).any():
        raise RuntimeError("Selected-camera timestamps must increase strictly")
    return records


def transformed_metadata(config: Configuration, metadata: dict) -> dict:
    """Make a legacy-compatible metadata view without changing the source."""
    output = deepcopy(metadata)
    output.setdefault("settings", {})["camera"] = "zed"
    output["settings"]["camera_alias"] = config.camera_role
    output["settings"]["output"] = str(config.batch / "grasp")
    output["cameras"]["zed"] = deepcopy(metadata["cameras"][config.camera_role])
    output["zed_source_camera"] = config.camera_role
    output["reference_camera_role"] = config.reference_camera_role
    output["adapter"] = {
        "version": 2,
        "source_episode": str(config.source_episode),
        "source_camera": config.camera_role,
        "legacy_field_aliases": {
            "zed_left_rgb": f"{config.camera_role}_left_rgb",
            "zed_right_rgb": f"{config.camera_role}_right_rgb",
            "zed_depth_m": f"{config.camera_role}_depth_m",
            "zed.image_timestamp_ns": f"{config.camera_role}.image_timestamp_ns",
        },
        "marker_frame_conversion": "performed after camera-frame nn_v5 extraction",
        "raw_source_unchanged": True,
    }
    return output


def transformed_record(config: Configuration, record: dict) -> dict:
    output = deepcopy(record)
    output["zed"] = deepcopy(record[config.camera_role])
    output["zed_source_camera"] = config.camera_role
    return output


def verified_frame_write(target_path: Path, values: dict, attempts: int = 3) -> None:
    fingerprints = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in values.items()}
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_name("." + target_path.name + ".tmp.npz")
    errors = []
    for attempt in range(1, attempts + 1):
        try:
            np.savez_compressed(temporary, **values)
            for unused_pass in range(2):
                with np.load(temporary, allow_pickle=False) as staged:
                    if set(staged.files) != set(values):
                        raise RuntimeError("Staged archive fields differ from input")
                    for key, original in values.items():
                        actual = staged[key]
                        if actual.dtype != original.dtype or actual.shape != original.shape:
                            raise RuntimeError(f"Staged array schema differs: {key}")
                        if actual.tobytes() != original.tobytes():
                            raise RuntimeError(f"Staged array bytes differ: {key}")
                        if hashlib.sha256(actual.tobytes()).hexdigest() != fingerprints[key]:
                            raise RuntimeError(f"Staged array hash differs: {key}")
            if any(hashlib.sha256(value.tobytes()).hexdigest() != fingerprints[key]
                   for key, value in values.items()):
                raise RuntimeError("Input array changed during staging compression")
            temporary.replace(target_path)
            return
        except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error) as error:
            errors.append(f"{type(error).__name__}: {error}")
            failures = target_path.parent.parent / "verification_failures"
            failures.mkdir(parents=True, exist_ok=True)
            name = f"{target_path.stem}.{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.attempt_{attempt}"
            if temporary.exists():
                temporary.replace(failures / f"{name}.npz")
            write_json(failures / f"{name}.json", dict(target=str(target_path), attempt=attempt,
                       error=errors[-1], input_sha256=fingerprints))
    raise RuntimeError(f"Staged frame failed {attempts} strict verification attempts: {target_path}: {errors}")


def frame_output(config: Configuration, camera: dict, source_path: Path, target_path: Path) -> None:
    """Copy selected-camera fields under the original zed field names."""
    with np.load(source_path, allow_pickle=False) as source:
        required = tuple(f"{config.camera_role}_{suffix}" for suffix in ("left_rgb", "right_rgb", "depth_m"))
        missing = [key for key in required if key not in source.files]
        if missing:
            raise RuntimeError(f"{source_path} missing {missing}")
        left, right, depth = (np.asarray(source[key]) for key in required)
        width, height = camera["left"]["image_size"]
        if left.shape != (height, width, 3) or right.shape != left.shape or left.dtype != np.uint8 or right.dtype != np.uint8:
            raise RuntimeError(f"Unexpected calibrated RGB schema in {source_path}")
        if depth.shape != (height, width) or depth.dtype != np.float32:
            raise RuntimeError(f"Unexpected optical-Z depth schema in {source_path}")
        values = {
            "zed_left_rgb": left,
            "zed_right_rgb": right,
            "zed_depth_m": depth,
        }
        for suffix in ("image_timestamp_ns", "host_unix_ns", "host_monotonic_ns"):
            key = f"{config.camera_role}_{suffix}"
            if key in source.files:
                values[f"zed_{suffix}"] = np.asarray(source[key])
    verified_frame_write(target_path, values)


def prepare(config: Configuration) -> dict:
    config.validate()
    metadata = source_metadata(config)
    records = source_records(config, metadata)
    destination = config.batch / "grasp" / config.episode
    report_path = config.batch / "prepare_report.json"
    old_report = load_json(report_path) if report_path.exists() else {}
    metadata_sha = sha256(config.source_episode / "metadata.json")
    records_sha = sha256(config.source_episode / "frames.jsonl")
    if old_report and (old_report.get("source_metadata_sha256") != metadata_sha or
                       old_report.get("source_frames_jsonl_sha256") != records_sha):
        raise RuntimeError("Source identity or calibration changed since staging")
    calibration_sha = sha256(config.hand_calibration) if config.hand_calibration else None
    if old_report and (old_report.get("source_episode") != str(config.source_episode)
                       or old_report.get("source_camera") != config.camera_role):
        raise RuntimeError("Staging batch belongs to another source or camera role")
    if old_report.get("hand_calibration_sha256") is not None and calibration_sha != old_report["hand_calibration_sha256"]:
        raise RuntimeError("Pass the same hand calibration used to prepare this batch")
    old_rows = {row["file"]: row for row in old_report.get("files", [])}
    source_hashes = {}
    source_stats = {}
    for row in records:
        source = config.source_episode / row["file"]
        before = source.stat()
        source_hashes[row["file"]] = sha256(source)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source frame changed while hashing: {source}")
        source_stats[row["file"]] = after
        previous = old_rows.get(row["file"])
        if previous and previous.get("source_sha256") != source_hashes[row["file"]]:
            raise RuntimeError(f"Source frame changed since staging: {source}")
    staged_camera = metadata["cameras"][config.camera_role]
    frames = destination / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    staged_metadata = transformed_metadata(config, metadata)
    (destination / "metadata.json").write_text(json.dumps(staged_metadata, indent=2, ensure_ascii=False) + "\n")
    (destination / "frames.jsonl").write_text("".join(json.dumps(transformed_record(config, row), ensure_ascii=False) + "\n" for row in records))
    rows = []
    report = {
        "status": "preparing", "version": 2, "episode": config.episode, "frames": len(records),
        "source_episode": str(config.source_episode), "staged_episode": str(destination),
        "source_camera": config.camera_role, "reference_camera": config.reference_camera_role, "files": rows,
        "source_metadata_sha256": metadata_sha,
        "source_frames_jsonl_sha256": records_sha,
        "camera_aliases": staged_metadata["adapter"]["legacy_field_aliases"],
        "raw_source_unchanged": True, "prepared_utc": now(),
        "hand": "left",
        "hand_calibration_assumption": "Explicit operator-specific left-hand calibration; operator identity must match the source recording",
        "hand_calibration_path": str(config.hand_calibration) if config.hand_calibration else None,
        "hand_calibration_sha256": calibration_sha,
    }
    for row in records:
        source = config.source_episode / row["file"]
        target = frames / Path(row["file"]).name
        before = source_stats[row["file"]]
        source_sha = source_hashes[row["file"]]
        relative = str(target.relative_to(destination))
        previous = old_rows.get(relative)
        reusable = bool(previous and target.is_file() and target.stat().st_size == previous["bytes"] and
                        sha256(target) == previous["sha256"])
        if not reusable:
            frame_output(config, staged_camera, source, target)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f"Source frame changed while staging: {source}")
        with np.load(source, allow_pickle=False) as original, np.load(target, allow_pickle=False) as staged:
            for suffix in ("left_rgb", "right_rgb", "depth_m"):
                target_key, source_key = f"zed_{suffix}", f"{config.camera_role}_{suffix}"
                if not np.array_equal(staged[target_key], original[source_key], equal_nan=True):
                    raise RuntimeError(f"Camera alias differs from source: {source} {source_key}")
        rows.append({"file": relative, "bytes": target.stat().st_size, "sha256": sha256(target),
                     "source_file": row["file"], "source_bytes": before.st_size, "source_sha256": source_sha})
        write_json(report_path, report)
        if (int(row["index"]) + 1) % 25 == 0 or int(row["index"]) + 1 == len(records):
            print(f"Staged {config.camera_role} frames {int(row['index']) + 1}/{len(records)}", flush=True)
    target = config.batch / "work_v6/episodes" / config.episode
    target.mkdir(parents=True, exist_ok=True)
    for filename in ("metadata.json", "frames.jsonl", "frames"):
        link = target / filename
        if link.exists() or link.is_symlink():
            if link.is_symlink() and link.resolve() == (destination / filename).resolve():
                continue
            raise RuntimeError(f"Unexpected existing staging entry: {link}")
        link.symlink_to(os.path.relpath(destination / filename, target), target_is_directory=filename == "frames")
    (config.batch / "nn_v5/episodes" / config.episode).mkdir(parents=True, exist_ok=True)
    raw_alias = config.batch / "raw/policy_data"
    raw_alias.parent.mkdir(parents=True, exist_ok=True)
    if not raw_alias.exists():
        raw_alias.symlink_to("../grasp", target_is_directory=True)
    if raw_alias.resolve() != (config.batch / "grasp").resolve():
        raise RuntimeError("Unexpected raw/policy_data staging alias")
    status = {
        "episode": config.episode, "stage": "ready", "processing_state": "ready", "frames": len(records),
        "source": str(config.source_episode), "source_camera": config.camera_role, "reference_camera": config.reference_camera_role,
        "source_metadata_sha256": metadata_sha, "source_frames_jsonl_sha256": records_sha,
        "source_camera_calibration": staged_camera, "prepared_utc": now(),
    }
    batch_status = {
        "status": "ready", "total_episodes": 1, "total_frames": len(records),
        "episodes": {config.episode: status}, "source_camera": config.camera_role, "reference_camera": config.reference_camera_role,
        "method": "unchanged nn_v5 WiLoR + Sapiens2 stereo + fixed-length kinematic fit",
        "raw_source_unchanged": True,
    }
    if not (config.batch / "batch_status.json").exists():
        write_json(config.batch / "batch_status.json", batch_status)
    report.update(status="passed", prepared_utc=now())
    write_json(report_path, report)
    return report


def worker(config: Configuration, kind: str) -> int:
    prepare(config)
    if kind not in {"wilor", "sapiens", "fit"}:
        raise ValueError(kind)
    if kind == "fit":
        if config.hand_calibration is None:
            raise ValueError("Fit requires an explicit --hand-calibration for the recorded operator")
    import process_grasp_nn_v5 as original
    args = argparse.Namespace(batch=config.batch, episode=[config.episode], worker=kind,
                              hand_calibration=config.hand_calibration, skip_visualization=True)
    code = int(original.worker(args))
    status = load_json(config.batch / "batch_status.json")["episodes"][config.episode]
    if status.get("stage") == "failed":
        print(json.dumps(status, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1
    return code


def run(config: Configuration, runtimes: dict[str, Path]) -> int:
    if config.hand_calibration is None:
        raise ValueError("Run requires an explicit --hand-calibration for the recorded operator")
    prepare(config)
    for kind in ("wilor", "sapiens", "fit"):
        command = [str(runtimes[kind]), str(Path(__file__).resolve()), "--mode", "worker", "--worker", kind]
        command.extend(["--source-episode", str(config.source_episode), "--batch", str(config.batch),
                        "--camera-role", config.camera_role, "--reference-camera-role", config.reference_camera_role,
                        "--hand-calibration", str(config.hand_calibration)])
        log = config.batch / "logs" / f"{config.camera_role}_{kind}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                   __EGL_VENDOR_LIBRARY_DIRS="/usr/share/glvnd/egl_vendor.d",
                   __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            write_json(config.batch / "batch_status.json", dict(load_json(config.batch / "batch_status.json"), status="failed", failed_worker=kind, failed_log=str(log), failed_utc=now()))
            return result.returncode
    completed = dict(load_json(config.batch / "batch_status.json"), status="completed", completed_utc=now())
    for key in ("failed_worker", "failed_log", "failed_utc"):
        completed.pop(key, None)
    write_json(config.batch / "batch_status.json", completed)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "worker", "run"), required=True)
    parser.add_argument("--worker", choices=("wilor", "sapiens", "fit"))
    parser.add_argument("--source-episode", type=Path, required=True)
    parser.add_argument("--batch", type=Path, required=True,
                        help="Independent staging/output batch for this one source episode")
    parser.add_argument("--camera-role", default="head", help="Camera prefix in capture metadata, records and NPZ")
    parser.add_argument("--reference-camera-role", default="fix", help="Provenance only; never used for hand inference")
    parser.add_argument("--hand", choices=("left",), default="left", help="The original workers currently support left only")
    parser.add_argument("--hand-calibration", type=Path)
    parser.add_argument("--wilor-python", type=Path, default=ROOT / "preours/.egoforce_env/bin/python")
    parser.add_argument("--sapiens-python", type=Path, default=ROOT / "preours/.sapiens2_runtime/bin/python")
    parser.add_argument("--fit-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    config = Configuration(args.source_episode.resolve(), args.batch.resolve(), args.camera_role,
                           args.reference_camera_role,
                           args.hand_calibration.resolve() if args.hand_calibration else None)
    if args.mode == "prepare":
        result = prepare(config)
        print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2, ensure_ascii=False))
        return 0
    if args.mode == "worker":
        if not args.worker:
            parser.error("--worker is required with --mode worker")
        return worker(config, args.worker)
    return run(config, dict(wilor=args.wilor_python.absolute(), sapiens=args.sapiens_python.absolute(),
                            fit=args.fit_python.absolute()))


if __name__ == "__main__":
    raise SystemExit(main())
