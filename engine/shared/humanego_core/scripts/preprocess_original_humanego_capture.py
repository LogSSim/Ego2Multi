#!/usr/bin/env python3
"""Apply the original HumanEgo DINO-SAM2 + LaMa arm-removal pipeline.

The input may be a schema-2 capture directory containing ``episode.hdf5`` or a
losslessly converted episode directory containing ``metadata.json``,
``frames.jsonl`` and per-frame NPZ files.  This adapter only changes the I/O
format: the detector prompt, threshold, SAM2 call, LaMa dilation, input size,
and blending are taken from the tracked HumanEgo implementation.

The original implementation consumes OpenCV BGR images.  Grounding DINO
converts that image to RGB internally, while SAM2 receives the image passed to
``predictor.set_image``.  We preserve that behavior and record it in the
output metadata.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DINOSAM_SOURCE = ROOT / "preprocess" / "DINOSAM.py"
LAMA_SOURCE = ROOT / "preprocess" / "Lama.py"
DEFAULT_DINO = ROOT / "cfg" / "preprocess" / "base" / "DINOSAM.yaml"
DEFAULT_LAMA = ROOT / "cfg" / "preprocess" / "base" / "Lama.yaml"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n")
    temporary.replace(path)


def text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


class SourceReader:
    """Read one capture without changing the source files."""

    def __init__(self, source: Path, camera: str):
        self.source = source.resolve()
        self.camera = camera
        self.h5 = None
        self.records: list[dict] = []
        self.metadata: dict
        self.image_key: str
        if (self.source / "episode.hdf5").is_file():
            self._open_hdf5(self.source / "episode.hdf5")
        elif (self.source / "metadata.json").is_file() and (self.source / "frames.jsonl").is_file():
            self._open_converted()
        else:
            raise ValueError("source must contain episode.hdf5 or metadata.json + frames.jsonl")

    @staticmethod
    def _validate_metadata(metadata: dict, count: int) -> None:
        if metadata.get("status") != "completed" or metadata.get("error") is not None:
            raise ValueError("source capture must be completed without an error")
        if int(metadata.get("saved_pairs", count)) != count:
            raise ValueError("source frame count differs from metadata saved_pairs")

    def _select_key(self, keys) -> str:
        candidates = [f"{self.camera}_left_rgb", f"{self.camera}_rgb"]
        if self.camera == "head":
            candidates += ["left_rgb", "rgb"]
        for candidate in candidates:
            if candidate in keys:
                return candidate
        raise KeyError(f"No RGB field for camera {self.camera!r}; available fields: {sorted(keys)}")

    def _open_hdf5(self, path: Path) -> None:
        import h5py
        self.h5 = h5py.File(path, "r")
        if int(self.h5.attrs.get("schema_version", -1)) != 2:
            raise ValueError("only schema-2 HDF5 captures are supported")
        self.metadata = json.loads(text(self.h5.attrs["metadata_json"]))
        count = len(self.h5["frames"])
        if int(self.h5.attrs.get("committed_frames", -1)) != count:
            raise ValueError("committed_frames differs from HDF5 frames length")
        self._validate_metadata(self.metadata, count)
        self.records = [json.loads(text(value)) for value in self.h5["frames"]]
        self.image_key = self._select_key(self.h5["data"].keys())

    def _open_converted(self) -> None:
        self.metadata = json.loads((self.source / "metadata.json").read_text())
        self.records = [json.loads(line) for line in
                        (self.source / "frames.jsonl").read_text().splitlines() if line.strip()]
        self._validate_metadata(self.metadata, len(self.records))
        if not self.records:
            raise ValueError("source has no frames")
        first = self.source / self.records[0]["file"]
        with np.load(first, allow_pickle=False) as data:
            self.image_key = self._select_key(data.files)

    def __len__(self) -> int:
        return len(self.records)

    def frame(self, row: int) -> tuple[int, np.ndarray]:
        record = self.records[row]
        if self.h5 is not None:
            image = np.asarray(self.h5["data"][self.image_key][row])
        else:
            with np.load(self.source / record["file"], allow_pickle=False) as data:
                image = np.asarray(data[self.image_key]).copy()
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"frame {row}: expected HxWx3 uint8 RGB, got {image.shape} {image.dtype}")
        return int(record.get("index", row)), image

    def close(self) -> None:
        if self.h5 is not None:
            self.h5.close()


def load_original_engines(dino_config: Path, lama_config: Path, device: str):
    """Import and instantiate the tracked HumanEgo model classes lazily."""
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(ROOT))
    from preprocess.DINOSAM import DINOSAMEngine
    from preprocess.Lama import LamaEngine
    from utils.utils_io import load_cfg

    dino = DINOSAMEngine(load_cfg(str(dino_config)))
    lama = LamaEngine(str(lama_config))
    if device == "cuda" and dino.device != "cuda":
        raise RuntimeError("CUDA was requested but Grounding DINO/SAM2 selected CPU")
    if device == "cuda" and "CUDAExecutionProvider" not in lama.session.get_providers():
        raise RuntimeError("CUDA was requested but LaMa selected CPU")
    dino.dino_model.eval()
    return dino, lama


def overlay(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    result = image_bgr.copy()
    selected = mask > 0
    result[selected] = (0.55 * result[selected] + 0.45 * np.array([40, 60, 255])).astype(np.uint8)
    return result


def labeled(image: np.ndarray, title: str, width: int = 640) -> np.ndarray:
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    panel = np.zeros((height + 30, width, 3), np.uint8)
    panel[30:] = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (240, 240, 240), 1, cv2.LINE_AA)
    return panel


def comparison(image: np.ndarray, mask: np.ndarray, cleaned: np.ndarray,
               row: int, frame_index: int) -> np.ndarray:
    return np.hstack((labeled(image, f"Original | row {row} frame {frame_index}"),
                      labeled(overlay(image, mask), "GroundingDINO + SAM2 | arm mask"),
                      labeled(cleaned, "LaMa | HumanEgo original")))


def encode_video(images: list[Path], destination: Path, fps: float) -> dict:
    if not images:
        return {"status": "no_frames"}
    first = cv2.imread(str(images[0]))
    if first is None:
        raise ValueError(f"cannot decode {images[0]}")
    height, width = first.shape[:2]
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg") or (str(ROOT / "preours/.env/bin/ffmpeg") if (ROOT / "preours/.env/bin/ffmpeg").is_file() else None)
    if ffmpeg:
        temporary = destination.with_suffix(".partial.mp4")
        command = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(temporary)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        try:
            for path in images:
                frame = cv2.imread(str(path))
                if frame is None or frame.shape != first.shape:
                    raise ValueError(f"cannot decode comparison frame {path}")
                process.stdin.write(frame.tobytes())
            process.stdin.close()
            code = process.wait()
            if code:
                raise RuntimeError(f"ffmpeg exited with {code}")
            temporary.replace(destination)
        finally:
            if process.poll() is None:
                process.kill()
            if temporary.exists() and not destination.exists():
                temporary.unlink()
        return {"status": "written", "codec": "h264", "pix_fmt": "yuv420p",
                "frames": len(images), "fps": fps, "width": width, "height": height}
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("ffmpeg unavailable and OpenCV could not open MP4 writer")
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"cannot decode comparison frame {path}")
        writer.write(frame)
    writer.release()
    return {"status": "written", "codec": "opencv-mp4v", "frames": len(images),
            "fps": fps, "width": width, "height": height}


def process(args) -> dict:
    source = Path(args.source_episode).resolve()
    output = Path(args.output).resolve()
    if output == source or source in output.parents:
        raise ValueError("output must be outside source")
    if output.exists() and not args.resume:
        raise FileExistsError("output exists; use a new output directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    reader = SourceReader(source, args.camera)
    dino_config, lama_config = Path(args.dinosam_config).resolve(), Path(args.lama_config).resolve()
    prompt = args.prompt
    if prompt is None:
        import yaml
        prompt = yaml.safe_load(dino_config.read_text()).get("dinosam_prompt", {}).get(
            "arm", "human arms . human hands .")
    signature_data = {
        "source": str(source), "source_image_key": reader.image_key, "camera": args.camera,
        "source_identity_sha256": sha256(source / "episode.hdf5") if (source / "episode.hdf5").is_file() else sha256(source / "conversion_report.json"),
        "prompt": prompt, "dinosam_config_sha256": sha256(dino_config),
        "lama_config_sha256": sha256(lama_config),
        "dinosam_source_sha256": sha256(DINOSAM_SOURCE), "lama_source_sha256": sha256(LAMA_SOURCE),
        "algorithm": "tracked HumanEgo DINOSAM + Lama; no object protection; no resize",
        "color_contract": "source arrays are RGB; adapter converts to BGR before original classes",
    }
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    report_path = output / "report.json"
    if report_path.is_file() and args.resume:
        previous = json.loads(report_path.read_text())
        if previous.get("signature") != signature:
            raise ValueError("existing output was created with a different source/configuration")
    frame_dir = output / "frames"
    frame_dir.mkdir(exist_ok=True)
    selected = list(range(len(reader)))
    if args.max_frames is not None:
        selected = selected[:max(0, args.max_frames)]
    dino = lama = None
    if selected:
        dino, lama = load_original_engines(dino_config, lama_config, args.device)
    comparisons: list[Path] = []
    records = []
    try:
        for row in selected:
            frame_index, source_rgb = reader.frame(row)
            image = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2BGR)
            target = frame_dir / f"{row:06d}"
            target.mkdir(exist_ok=True)
            quality_path = target / "quality.json"
            expected = [target / name for name in
                        ("rgb_original.png", "mask_arm.png", "mask_arm_dilated.png", "rgb_WoArm.png", "comparison.png")]
            cached = quality_path.is_file() and all(path.is_file() for path in expected)
            quality = json.loads(quality_path.read_text()) if cached else None
            if cached and quality.get("signature") == signature:
                mask = cv2.imread(str(target / "mask_arm.png"), cv2.IMREAD_GRAYSCALE)
                cleaned = cv2.imread(str(target / "rgb_WoArm.png"))
            else:
                # This is the exact call order of the original DINOSAM.process_single:
                # set_image receives BGR, then predict_frame_internal converts only
                # the DINO image to RGB and uses SAM2 on the already-set image.
                dino.predictor.set_image(image)
                mask, confidence, boxes, box_confidences = dino.predict_frame_internal(image, prompt)
                mask = np.zeros(image.shape[:2], np.uint8) if mask is None else np.asarray(mask, np.uint8) * (255 if np.asarray(mask).max() <= 1 else 1)
                cleaned = lama.inpaint(image, mask)
                dilation = int(lama.cfg.lama_mask_dilation)
                expanded = cv2.dilate(mask, np.ones((dilation, dilation), np.uint8), iterations=2)
                cv2.imwrite(str(target / "rgb_original.png"), image)
                cv2.imwrite(str(target / "mask_arm.png"), mask)
                cv2.imwrite(str(target / "mask_arm_dilated.png"), expanded)
                cv2.imwrite(str(target / "rgb_WoArm.png"), cleaned)
                cv2.imwrite(str(target / "comparison.png"), comparison(image, mask, cleaned, row, frame_index))
                quality = dict(signature=signature, row=row, frame_index=frame_index,
                               prompt=prompt, mask_status="segmented" if boxes is not None else "no_detection",
                               box_count=0 if boxes is None else len(boxes),
                               box_confidence=[] if box_confidences is None else np.asarray(box_confidences).tolist(),
                               average_box_confidence=None if confidence is None else float(confidence),
                               mask_fraction=float((mask > 0).mean()),
                               dilated_mask_fraction=float((expanded > 0).mean()),
                               source_rgb_to_original_bgr=True,
                               sam2_input="BGR passed to original predictor.set_image",
                               dino_input="original method converts BGR to RGB",
                               lama_input="BGR", object_protection=False)
                write_json(quality_path, quality)
            comparisons.append(target / "comparison.png")
            records.append(quality)
            if (row + 1) % 25 == 0 or row == selected[-1]:
                print(json.dumps(dict(camera=args.camera, processed=row+1, total=len(selected), mask_fraction=quality["mask_fraction"])), flush=True)
    finally:
        reader.close()
        if dino is not None:
            dino.cleanup()
    metadata = dict(status="complete" if len(selected) == len(reader) else "partial",
                    generated_utc=datetime.now(timezone.utc).isoformat(), signature=signature,
                    source_metadata=reader.metadata, source_image_key=reader.image_key,
                    rows=selected, frames_processed=len(selected), frames_source=len(reader),
                    preprocessing=signature_data, frames=records)
    write_json(output / "metadata.json", metadata)
    fps = float(reader.metadata.get("settings", {}).get("fps", args.fps))
    video = encode_video(comparisons, output / "comparison.mp4", fps) if comparisons else {"status": "no_frames"}
    metadata["video"] = video
    write_json(output / "metadata.json", metadata)
    write_json(report_path, dict(status=metadata["status"], signature=signature,
                                 frames_processed=len(selected), frames_source=len(reader),
                                 source_image_key=reader.image_key, video=video,
                                 code_sha256=sha256(Path(__file__)), generated_utc=metadata["generated_utc"]))
    return dict(status=metadata["status"], output=str(output), frames_processed=len(selected),
                frames_source=len(reader), video=video)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-episode", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--camera", choices=("head", "fix"), default="head")
    parser.add_argument("--dinosam-config", type=Path, default=DEFAULT_DINO)
    parser.add_argument("--lama-config", type=Path, default=DEFAULT_LAMA)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Process only the first N frames for a smoke review")
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    # Reuse local model files and the existing isolated CUDA runtime only.
    # The original DINOSAM/Lama methods and their model settings stay unchanged.
    sys.path.insert(0, str(ROOT / "preours"))
    from post_process import prepare_cuda_runtime
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.device == "cuda":
        prepare_cuda_runtime()
    import torch
    torch.set_num_threads(4)
    print(json.dumps(process(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
