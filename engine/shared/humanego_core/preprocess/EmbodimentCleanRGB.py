"""Shared human/robot RGB canonicalization for the ACT visual-gap experiment.

Grounding DINO -> SAM2 -> LaMa -> the original HumanEgo four-segment
virtual gripper. ``process`` accepts only the current RGB and current flange
state; neither future actions, depth, nor object labels enter this pipeline.
RGB arrays stay RGB at this API boundary. The original renderer is BGR.

This is a deployable perception adapter, not the TODO reference perception in
inference/run_inference.py. Its output must be used at BOTH train and test time.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREPROCESSING_ID = "humanego_lama_virtual_gripper_v1"


@dataclass(frozen=True)
class CleanRGBConfig:
    dino_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam2_repo_id: str = "facebook/sam2-hiera-tiny"
    sam2_filename: str = "sam2_hiera_tiny.pt"
    sam2_config: str = "configs/sam2/sam2_hiera_t.yaml"
    lama_repo_id: str = "Carve/LaMa-ONNX"
    lama_filename: str = "lama_fp32.onnx"
    human_prompt: str = "human hands . human arms . sleeves ."
    robot_prompt: str = "robot arm . robot gripper . robotic fingers ."
    # Task configuration, shared unchanged by human training and robot inference.
    # Generic "object ." also labels robot links and must not be used here.
    protected_object_prompt: str = "yellow ball . blue ring ."
    max_protected_object_area_fraction: float = 0.08
    box_threshold: float = 0.22
    # At policy resolution the upstream 9px x2 dilation would eat small objects.
    # Use a 3px x1 edge margin, fixed identically for both embodiments.
    mask_dilation_px: int = 3
    lama_input_size: int = 512
    gripper_open_m: float = 0.085
    gripper_closed_m: float = 0.0
    gripper_finger_length_m: float = 0.080
    gripper_root_depth_m: float = 0.080
    points_per_segment: int = 6
    point_radius_at_320: int = 2


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def flange_transform(state10: np.ndarray) -> np.ndarray | None:
    """Decode interleaved row-major R[:,:2]; invalid observations skip overlay."""
    state = np.asarray(state10, np.float64)
    if state.shape != (10,):
        raise ValueError("current_state10 must be XYZ + interleaved rot6 + grasp")
    if not np.isfinite(state).all() or not 0 <= state[9] <= 1:
        return None
    columns = state[3:9].reshape(3, 2)
    x = columns[:, 0]
    if np.linalg.norm(x) < 1e-8:
        return None
    x = x / np.linalg.norm(x)
    y = columns[:, 1] - np.dot(x, columns[:, 1]) * x
    if np.linalg.norm(y) < 1e-8:
        return None
    y = y / np.linalg.norm(y)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    transform[:3, 3] = state[:3]
    return transform


def render_virtual_gripper(
    rgb: np.ndarray, state10: np.ndarray, camera_matrix: np.ndarray,
    T_base_zed: np.ndarray, T_flange_pinch_open: np.ndarray,
    config: CleanRGBConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render the *current* pinch pose with original VisualKpts Y-approach basis.

    T_camera_pinch = inv(T_base_zed) @ T_base_flange @ T_flange_pinch_open.
    X is finger spread, +Y is root-to-fingertips, Z is the palm normal.
    No additional axis conversion, target pose, trail, or object overlay is used.
    """
    cfg = config or CleanRGBConfig()
    canvas = np.asarray(rgb).copy()
    flange = flange_transform(state10)
    if flange is None:
        return canvas, {"gripper_rendered": False, "reason": "invalid_current_state"}
    K = np.asarray(camera_matrix, np.float64)
    base = np.asarray(T_base_zed, np.float64)
    tool = np.asarray(T_flange_pinch_open, np.float64)
    if K.shape != (3, 3) or base.shape != (4, 4) or tool.shape != (4, 4):
        raise ValueError("expected K3x3, T_base_zed4x4, T_flange_pinch_open4x4")
    if not all(np.isfinite(a).all() for a in (K, base, tool)):
        raise ValueError("nonfinite rendering calibration")
    pinch = np.linalg.inv(base) @ flange @ tool
    is_closed = float(state10[9]) > .5
    half = (cfg.gripper_closed_m if is_closed else cfg.gripper_open_m) / 2
    fl, rd = cfg.gripper_finger_length_m, cfg.gripper_root_depth_m
    # Exactly the four segments from VisualKptsEngine._get_segments... .
    local = np.array([[0, -(fl+rd), 0], [-half, -fl, 0],
                      [half, -fl, 0], [-half, 0, 0], [half, 0, 0]])
    camera = local @ pinch[:3, :3].T + pinch[:3, 3]
    segments = ((0, 1), (0, 2), (1, 3), (2, 4))
    # RGB versions of original VisualKpts warm/cool endpoint gradients.
    colors = ((255,255,255), (255,255,255), (255,0,255), (255,0,255)) if is_closed else (
        (255,255,0), (255,160,0), (255,60,0), (255,0,0))
    radius = max(1, round(cfg.point_radius_at_320 * canvas.shape[1]/320))
    drawn, in_image = 0, 0
    projected = []
    for i, (left, right) in enumerate(segments):
        start, end = (colors[3], colors[2]) if i < 2 else (colors[1], colors[0])
        for fraction, point in zip(np.linspace(0, 1, cfg.points_per_segment),
                                   np.linspace(camera[left], camera[right], cfg.points_per_segment)):
            if point[2] <= .10:
                continue
            uvh = K @ point
            u, v = uvh[:2] / uvh[2]
            if not np.isfinite([u, v]).all() or max(abs(u), abs(v)) > 1e6:
                continue
            projected.append([float(u), float(v)])
            color = tuple(int(a+(b-a)*fraction) for a,b in zip(start,end))
            cv2.circle(canvas, (round(u), round(v)), radius, color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (round(u), round(v)), max(1, radius//2),
                       (255,255,255), -1, cv2.LINE_AA)
            drawn += 1
            in_image += int(0 <= u < canvas.shape[1] and 0 <= v < canvas.shape[0])
    return canvas, {"gripper_rendered": in_image > 0, "gripper_closed": is_closed,
                    "gripper_points_projected": drawn, "gripper_points_in_image": in_image,
                    "T_camera_pinch_current": pinch.tolist(), "gripper_uv": projected}


class CleanImageEngine:
    """Persistent RGB-only segmentation/inpainting engine; no temporal cache."""

    def __init__(self, device="cuda", config: CleanRGBConfig | None = None,
                 cache_dir: str | Path | None = None, threads: int = 4):
        self.config = config or CleanRGBConfig()
        self.device = device
        cache = Path(cache_dir or ROOT / "preours/post_cache/hub")
        # Keep the known CUDA-compatible ORT isolated from the user's environment.
        ort_deps = ROOT / "preours/post_deps"
        if ort_deps.is_dir():
            sys.path.insert(0, str(ort_deps))
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from huggingface_hub import hf_hub_download, snapshot_download
        import onnxruntime as ort
        torch.set_num_threads(threads)
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for clean RGB but unavailable")
        self.torch = torch
        def cached(repository, filename):
            return hf_hub_download(repository, filename, cache_dir=str(cache), local_files_only=True)
        dino_path = snapshot_download(self.config.dino_model_id, cache_dir=str(cache), local_files_only=True)
        sam_path = cached(self.config.sam2_repo_id, self.config.sam2_filename)
        lama_path = cached(self.config.lama_repo_id, self.config.lama_filename)
        self.processor = AutoProcessor.from_pretrained(dino_path, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(
            dino_path, local_files_only=True).to(device).eval()
        self.predictor = SAM2ImagePredictor(build_sam2(self.config.sam2_config, sam_path, device=device))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if str(device).startswith("cuda"):
            # Importing Torch first loads CUDA/cuDNN shared libraries for ORT.
            providers = [("CUDAExecutionProvider", {"device_id": int(str(device).split(":")[-1])
                if ":" in str(device) else 0, "cudnn_conv_algo_search": "HEURISTIC",
                "gpu_mem_limit": 4*1024**3, "use_tf32": 0}), "CPUExecutionProvider"]
        self.inpainter = ort.InferenceSession(lama_path, sess_options=opts, providers=providers)
        if str(device).startswith("cuda") and "CUDAExecutionProvider" not in self.inpainter.get_providers():
            raise RuntimeError("LaMa CUDA initialization failed; configure CUDA library paths before launch")
        self.inpainter.disable_fallback()
        self.contract = {"id": PREPROCESSING_ID, "config": asdict(self.config),
            "rgb_order": "RGB", "requires_current_state10": True,
            "uses_depth": False, "uses_future": False,
            "mask_detection": "GroundingDINO per-frame text boxes then SAM2 image masks",
            "mask_fallback": "none; missing mask is explicitly flagged for QA",
            "object_preservation": "same-frame task-object DINO/SAM2 masks subtracted after dilation; visible protected pixels preserved exactly",
            "renderer_basis": "pinch X=spread,+Y=approach,Z=palm normal",
            "renderer_pose": "inv(T_base_zed) @ T_base_flange_current @ T_flange_pinch_open",
            "image_size_contract": "canonicalize already resized policy RGB; K scaled to that RGB",
            "target_pose_used": False, "temporal_history_used": False,
            "provenance": {"dino_model_sha256": sha256(Path(dino_path)/"model.safetensors"),
                "sam2_sha256": sha256(sam_path), "lama_sha256": sha256(lama_path)},
            "runtime": {"torch": torch.__version__, "onnxruntime": ort.__version__,
                "lama_providers": self.inpainter.get_providers(), "device": device}}

    @classmethod
    def from_default(cls, device="cuda", **kwargs):
        return cls(device=device, **kwargs)

    def runtime_contract(self) -> dict:
        return self.contract

    def verify_contract(self, expected: dict) -> None:
        """Check image semantics/model identity while allowing a different device."""
        for key in ("id", "config", "provenance"):
            if expected.get(key) != self.contract[key]:
                raise ValueError(f"train/deploy visual preprocessing differs: {key}")

    def segment(self, rgb: np.ndarray, domain: str, *, protect_objects=False,
                reuse_image_embedding=False) -> tuple[np.ndarray, dict]:
        if domain not in ("human", "robot"):
            raise ValueError("domain must be human or robot")
        prompt = (self.config.protected_object_prompt if protect_objects else
                  self.config.human_prompt if domain == "human" else self.config.robot_prompt)
        inputs = self.processor(images=rgb, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            output = self.detector(**inputs)
            confidence = output.logits.sigmoid()[0].amax(-1)
            selected = confidence > self.config.box_threshold
            boxes = output.pred_boxes[0][selected]
            confidence = confidence[selected]
        h, w = rgb.shape[:2]
        if not len(boxes):
            return np.zeros((h,w), np.uint8), {"mask_status": "no_detection", "box_count": 0,
                "boxes_xyxy": [], "box_confidence": [], "prompt": prompt}
        center = boxes[:, :2]
        half = boxes[:, 2:] / 2
        xyxy = self.torch.cat((center-half, center+half), -1)
        xyxy = (xyxy * boxes.new_tensor([w,h,w,h])).detach().cpu().numpy()
        xyxy[:, [0,2]] = xyxy[:, [0,2]].clip(0, w-1)
        xyxy[:, [1,3]] = xyxy[:, [1,3]].clip(0, h-1)
        if protect_objects:
            small = ((xyxy[:,2]-xyxy[:,0])*(xyxy[:,3]-xyxy[:,1]) / (h*w)
                     <= self.config.max_protected_object_area_fraction)
            xyxy = xyxy[small]
            confidence = confidence[self.torch.as_tensor(small,device=confidence.device)]
            if not len(xyxy):
                return np.zeros((h,w),np.uint8), {"mask_status": "no_small_object",
                    "box_count": 0,"boxes_xyxy": [],"box_confidence": [],"prompt": prompt}
        with self.torch.inference_mode():
            if not reuse_image_embedding:
                self.predictor.set_image(rgb)  # SAM2 expects RGB, unlike upstream BGR call.
            masks, scores, _ = self.predictor.predict(box=xyxy, multimask_output=False)
        masks = np.asarray(masks).reshape(-1,h,w)
        if protect_objects:
            retained = (masks>0).mean(axis=(1,2)) <= self.config.max_protected_object_area_fraction
            masks = masks[retained]
            xyxy = xyxy[retained]
            confidence = confidence[self.torch.as_tensor(retained,device=confidence.device)]
            scores = np.asarray(scores).reshape(-1)[retained]
        mask = np.any(masks > 0, axis=0).astype(np.uint8)*255
        return mask, {"mask_status": "segmented", "box_count": len(xyxy), "prompt": prompt,
            "boxes_xyxy": xyxy.tolist(), "box_confidence": confidence.detach().cpu().tolist(),
            "sam_mask_confidence": np.asarray(scores).reshape(-1).tolist()}

    def inpaint(self, rgb: np.ndarray, mask: np.ndarray,
                protected_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        margin = self.config.mask_dilation_px
        expanded = cv2.dilate(mask, np.ones((margin,margin), np.uint8), iterations=1)
        if protected_mask is not None:
            expanded[protected_mask > 0] = 0
        if not expanded.any():
            return rgb.copy(), expanded
        size = self.config.lama_input_size
        image = cv2.resize(rgb,(size,size), interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
        image = image.transpose(2,0,1)[None]
        binary = cv2.resize(expanded,(size,size),interpolation=cv2.INTER_NEAREST)[None,None].astype(np.float32)/255
        names = self.inpainter.get_inputs()
        output = self.inpainter.run(None, {names[0].name: image, names[1].name: binary})[0]
        output = output[0].transpose(1,2,0)
        output = np.clip(output*255 if output.max() <= 1.1 else output,0,255).astype(np.uint8)
        output = cv2.resize(output,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_LINEAR)
        # Preserve every unmasked pixel exactly (object/background outside mask).
        result = rgb.copy()
        result[expanded > 0] = output[expanded > 0]
        return result, expanded

    def process(self, rgb, current_state10, camera_matrix, T_base_zed,
                T_flange_pinch_open, domain="human") -> dict:
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must be HxWx3 uint8 RGB")
        start = time.perf_counter()
        mask, diag = self.segment(rgb, domain)
        protection, object_diag = self.segment(rgb,domain,protect_objects=True,
            reuse_image_embedding=diag['box_count'] > 0)
        segmented = time.perf_counter()
        cleaned, expanded = self.inpaint(rgb, mask, protection)
        inpainted = time.perf_counter()
        rendered, render_diag = render_virtual_gripper(cleaned,current_state10,
            camera_matrix,T_base_zed,T_flange_pinch_open,self.config)
        diag.update(render_diag)
        diag.update(domain=domain, mask_fraction=float((expanded>0).mean()),
            object_preservation=object_diag, protected_object_pixels=int((protection>0).sum()),
            protected_object_pixels_unchanged=bool(np.array_equal(cleaned[protection>0],rgb[protection>0])),
            mask_pixels=int((expanded>0).sum()), segmentation_s=segmented-start,
            inpainting_s=inpainted-segmented, elapsed_s=time.perf_counter()-start,
            outside_mask_unchanged=bool(np.array_equal(cleaned[expanded==0],rgb[expanded==0])),
            inpainting_is_synthesized=True, visual_preprocessing_id=PREPROCESSING_ID)
        return {"cleaned_rgb": cleaned, "rendered_rgb": rendered,
                "mask": expanded, "segmentation_mask": mask,
                "protected_object_mask": protection, "diagnostics": diag}


class CleanRGBObservationAdapter:
    """Live-camera adapter with exactly the training resize/render order.

    Calibration is fixed renderer configuration, not a neural-network input.
    The caller supplies synchronized *current* robot flange feedback as state10.
    This class opens no camera, robot connection, or hardware SDK.
    """
    def __init__(self, engine: CleanImageEngine, camera_matrix: np.ndarray,
                 T_base_zed: np.ndarray, T_flange_pinch_open: np.ndarray,
                 source_image_hw=(720,1280), policy_image_hw=(180,320),
                 expected_contract: dict | None = None):
        self.engine = engine
        self.source_image_hw = tuple(source_image_hw)
        self.policy_image_hw = tuple(policy_image_hw)
        self.T_base_zed = np.asarray(T_base_zed,np.float64).copy()
        self.T_flange_pinch_open = np.asarray(T_flange_pinch_open,np.float64).copy()
        self.camera_matrix = np.asarray(camera_matrix,np.float64).copy()
        scale_y,scale_x = np.asarray(self.policy_image_hw) / np.asarray(self.source_image_hw)
        self.camera_matrix[0] *= scale_x
        self.camera_matrix[1] *= scale_y
        if expected_contract is not None:
            engine.verify_contract(expected_contract)

    def __call__(self, rgb: np.ndarray, current_state10: np.ndarray,
                 domain="robot") -> dict:
        if tuple(np.asarray(rgb).shape[:2]) != self.source_image_hw:
            raise ValueError("live RGB size differs from calibrated source_image_hw")
        height,width = self.policy_image_hw
        resized = cv2.resize(np.asarray(rgb),(width,height),interpolation=cv2.INTER_AREA)
        return self.engine.process(resized,current_state10,self.camera_matrix,
            self.T_base_zed,self.T_flange_pinch_open,domain=domain)

