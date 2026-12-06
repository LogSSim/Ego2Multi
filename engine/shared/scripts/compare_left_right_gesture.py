#!/usr/bin/env python3
"""Compare the cached left/right ZED hand landmarks and export right-camera poses.

The right image is inferred independently with Sapiens2.  Metric 3-D points are
the existing stereo/kinematic fit in the left optical frame; they are translated
by the calibrated stereo baseline into the right optical frame before applying
the new ``T_base_zed_right``.  This is intentional: the capture contains depth
aligned to the left eye, not a right-eye depth image.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from estimate_hand_pose_sapiens2 import EDGES, STANDARD_NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "our_data/policy_data/grasp"
DEFAULT_NN = ROOT / "our_data/policy_data/nn_v5"
DEFAULT_LEFT_CALIB = ROOT / "our_data/policy_data/act_training/deploy_act_grasp_nn_v5_zed_rgb_2000/calibration/extrinsics_zed.yaml"
DEFAULT_RIGHT_CALIB = ROOT / "our_data/policy_data/right_calibration_20261028/extrinsics_zed_right.yaml"
FPS = 15
BLUE = (255, 180, 20)
GREEN = (80, 230, 90)
YELLOW = (0, 220, 255)
RED = (40, 50, 245)
WHITE = (245, 245, 245)
MUTED = (175, 180, 185)


def finite(x):
    return np.isfinite(x).all(axis=-1)


def load_calibration(path: Path, key: str) -> tuple[np.ndarray, np.ndarray]:
    d = yaml.safe_load(path.read_text())
    t = np.asarray(d[key], dtype=np.float64)
    k = np.asarray(d["camera"]["K"], dtype=np.float64)
    if t.shape != (4, 4) or k.shape != (3, 3):
        raise ValueError(f"invalid calibration {path}")
    return t, k


def project(xyz: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    good = finite(xyz) & (xyz[..., 2] > 1e-5)
    uv = np.full(xyz.shape[:-1] + (2,), np.nan, np.float32)
    q = xyz[good] @ k.T
    uv[good] = (q[:, :2] / q[:, 2:3]).astype(np.float32)
    return uv, good


def transform_points(t: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    flat = xyz.reshape(-1, 3)
    out = np.full_like(flat, np.nan, dtype=np.float64)
    ok = np.isfinite(flat).all(1)
    h = np.concatenate([flat[ok], np.ones((ok.sum(), 1))], 1)
    out[ok] = (h @ t.T)[:, :3]
    return out.reshape(xyz.shape).astype(np.float32)


def put(img, text, xy, scale=.5, color=WHITE, thick=1):
    cv2.putText(img, str(text), tuple(map(int, xy)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thick, cv2.LINE_AA)


def draw_panel(rgb, uv_fit, uv_obs, obs_valid, side, frame, episode, error, tips, out_size):
    h, w = rgb.shape[:2]
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for a, b in EDGES:
        if np.isfinite(uv_fit[[a, b]]).all():
            cv2.line(im, tuple(np.round(uv_fit[a]).astype(int)), tuple(np.round(uv_fit[b]).astype(int)), GREEN, 2, cv2.LINE_AA)
    for j, p in enumerate(uv_obs):
        if np.isfinite(p).all():
            col = YELLOW if bool(obs_valid[j]) else MUTED
            cv2.circle(im, tuple(np.round(p).astype(int)), 4, col, -1, cv2.LINE_AA)
    if np.isfinite(uv_fit[[4, 8]]).all():
        c = uv_fit[[4, 8]].mean(0)
        cv2.circle(im, tuple(np.round(c).astype(int)), 8, RED, 2, cv2.LINE_AA)
    put(im, f"{side} eye | frame {frame}", (16, 28), .65, WHITE, 2)
    put(im, f"fit-observed median {error:.2f}px | tips {'OK' if tips else 'missing'}", (16, 55), .48, WHITE, 1)
    im = cv2.resize(im, out_size, interpolation=cv2.INTER_AREA)
    return im


def json_clean(x):
    if isinstance(x, dict): return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [json_clean(v) for v in x]
    if isinstance(x, np.ndarray): return json_clean(x.tolist())
    if isinstance(x, (np.bool_, bool)): return bool(x)
    if isinstance(x, (np.integer, int)): return int(x)
    if isinstance(x, (np.floating, float)): return float(x) if np.isfinite(x) else None
    return x


def summarize(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    return dict(n=int(x.size), median=float(np.median(x)) if x.size else None,
                mean=float(np.mean(x)) if x.size else None,
                p95=float(np.percentile(x, 95)) if x.size else None)


def process_episode(ep: Path, nn_ep: Path, out_ep: Path, t_left, k_left, t_right, k_right, render=True):
    obs = np.load(nn_ep / "stereo_observations.npz", allow_pickle=False)
    fit = np.load(nn_ep / "nn_v5_stereo_fit.npz", allow_pickle=False)
    records = [json.loads(s) for s in (ep / "frames.jsonl").read_text().splitlines() if s.strip()]
    n = len(records)
    if len(fit["keypoints_camera_m_standard21"]) != n:
        raise ValueError(f"frame mismatch in {ep.name}")
    xyz_left = fit["keypoints_camera_m_standard21"].astype(np.float32)
    baseline = float(obs["stereo_baseline_m"])
    xyz_right = xyz_left.copy(); xyz_right[..., 0] -= baseline
    uv_left, good_left = project(xyz_left, k_left)
    uv_right, good_right = project(xyz_right, k_right)
    base_left = transform_points(t_left, xyz_left)
    base_right = transform_points(t_right, xyz_right)
    left_obs = obs["keypoints_left_2d_px"]
    right_obs = obs["keypoints_right_2d_px"]
    left_valid = np.asarray(obs["keypoint_valid_left"], bool) & finite(left_obs)
    right_valid = np.asarray(obs["keypoint_valid_right"], bool) & finite(right_obs)
    stereo_valid = np.asarray(obs["stereo_valid"], bool)
    left_err = np.linalg.norm(uv_left - left_obs, axis=-1)
    right_err = np.linalg.norm(uv_right - right_obs, axis=-1)
    left_err[~(left_valid & good_left)] = np.nan
    right_err[~(right_valid & good_right)] = np.nan
    tips_left = left_valid[:, [4, 8]].all(1)
    tips_right = right_valid[:, [4, 8]].all(1)
    center_left = xyz_left[:, [4, 8]].mean(1)
    center_right = xyz_right[:, [4, 8]].mean(1)
    base_center_left = transform_points(t_left, center_left)
    base_center_right = transform_points(t_right, center_right)
    out_ep.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_ep / "right_gesture_points.npz",
                        frame_index=fit["frame_index"], timestamp_unix_ns=fit["timestamp_unix_ns"],
                        keypoints_right_2d_px=right_obs, keypoints_right_camera_m=xyz_right,
                        keypoints_base_m=base_right, grasp_center_right_camera_m=center_right,
                        grasp_center_base_m=base_center_right, right_keypoint_valid=right_valid,
                        stereo_valid=stereo_valid, camera_matrix=k_right, T_base_zed_right=t_right,
                        stereo_baseline_m=np.asarray(baseline), hand=np.asarray("left"))
    med_l = np.nanmedian(left_err, axis=1); med_r = np.nanmedian(right_err, axis=1)
    rows = []
    for i in range(n):
        rows.append(dict(episode=ep.name, frame=int(i), left_valid_fraction=float(left_valid[i].mean()),
                         right_valid_fraction=float(right_valid[i].mean()), stereo_valid_fraction=float(stereo_valid[i].mean()),
                         left_projection_median_px=float(med_l[i]) if np.isfinite(med_l[i]) else None,
                         right_projection_median_px=float(med_r[i]) if np.isfinite(med_r[i]) else None,
                         left_tip_pair=bool(tips_left[i]), right_tip_pair=bool(tips_right[i])))
    if render:
        size=(640, 360); writer=cv2.VideoWriter(str(out_ep / "left_right_comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1280,360))
        if not writer.isOpened(): raise RuntimeError("failed to open video writer")
        samples = sorted(set([0, max(0,n//2), n-1]))
        contact=[]
        for i, rec in enumerate(records):
            with np.load(ep / rec["file"], allow_pickle=False) as z:
                lr=z["zed_left_rgb"]; rr=z["zed_right_rgb"]
            el=float(med_l[i]) if np.isfinite(med_l[i]) else float('nan'); er=float(med_r[i]) if np.isfinite(med_r[i]) else float('nan')
            a=draw_panel(lr,uv_left[i],left_obs[i],left_valid[i],"LEFT",i,ep.name,el,bool(tips_left[i]),size)
            b=draw_panel(rr,uv_right[i],right_obs[i],right_valid[i],"RIGHT",i,ep.name,er,bool(tips_right[i]),size)
            writer.write(np.concatenate([a,b],1))
            if i in samples: contact.append(np.concatenate([a,b],1))
        writer.release()
        cv2.imwrite(str(out_ep / "contact_sheet.jpg"), np.concatenate(contact,0))
    return dict(episode=ep.name, frames=n, left_keypoint_valid=float(left_valid.mean()), right_keypoint_valid=float(right_valid.mean()),
                stereo_valid=float(stereo_valid.mean()), left_tip_pair=float(tips_left.mean()), right_tip_pair=float(tips_right.mean()),
                left_projection_error_px=summarize(left_err), right_projection_error_px=summarize(right_err),
                left_base_center_median_speed_m_s=summarize(np.linalg.norm(np.diff(base_center_left,axis=0),axis=1)),
                right_base_center_median_speed_m_s=summarize(np.linalg.norm(np.diff(base_center_right,axis=0),axis=1)), rows=rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",type=Path,default=DEFAULT_DATA); p.add_argument("--nn-root",type=Path,default=DEFAULT_NN)
    p.add_argument("--left-calibration",type=Path,default=DEFAULT_LEFT_CALIB); p.add_argument("--right-calibration",type=Path,default=DEFAULT_RIGHT_CALIB)
    p.add_argument("--output",type=Path,default=ROOT/"our_data/policy_data/right_camera_comparison_20261028")
    p.add_argument("--no-video",action="store_true"); p.add_argument("--episode",action="append")
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    tl,kl=load_calibration(a.left_calibration,"T_base_zed"); tr,kr=load_calibration(a.right_calibration,"T_base_zed_right")
    eps=sorted(x for x in a.data_root.iterdir() if x.is_dir() and (x/"metadata.json").exists() and (not a.episode or x.name in a.episode))
    summaries=[]; all_rows=[]
    for ep in eps:
        nn=a.nn_root/"episodes"/ep.name
        s=process_episode(ep,nn,a.output/"episodes"/ep.name,tl,kl,tr,kr,not a.no_video); all_rows.extend(s.pop("rows")); summaries.append(s)
        print(ep.name, s["left_projection_error_px"], s["right_projection_error_px"], flush=True)
    def aggregate(key):
        return float(np.mean([x[key] for x in summaries])) if summaries else None
    report=dict(version="right_camera_comparison_20261028_v1", data_root=str(a.data_root), nn_root=str(a.nn_root),
                episodes=len(summaries), frames=int(sum(x["frames"] for x in summaries)),
                left_calibration=str(a.left_calibration), right_calibration=str(a.right_calibration),
                left_T_base_zed=tl.tolist(), right_T_base_zed=tr.tolist(), left_K=kl.tolist(), right_K=kr.tolist(),
                summary=summaries, aggregate={k:aggregate(k) for k in ["left_keypoint_valid","right_keypoint_valid","stereo_valid","left_tip_pair","right_tip_pair"]},
                interpretation="Projection error measures consistency of the fitted 3-D skeleton with each independently inferred 2-D view; it is not ground-truth accuracy. Right 3-D points use stereo triangulation and the new right extrinsic.")
    (a.output/"report.json").write_text(json.dumps(json_clean(report),indent=2,ensure_ascii=False)+"\n")
    with (a.output/"frame_metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
    links=''.join(f'<li><a href="episodes/{s["episode"]}/left_right_comparison.mp4">{s["episode"]} video</a> · <a href="episodes/{s["episode"]}/contact_sheet.jpg">contact sheet</a></li>' for s in summaries)
    html=f'''<!doctype html><meta charset="utf-8"><title>Left/right gesture comparison</title><style>body{{font-family:sans-serif;max-width:1100px;margin:2em auto}}img{{max-width:100%}}li{{margin:.5em 0}}pre{{white-space:pre-wrap}}</style><h1>ZED 左右目手势对比</h1><p>绿色线：同一套拟合 3D 骨架投影；黄色点：该目独立 Sapiens2 2D 点；红圈：两指尖中点。误差是投影一致性，不是真值精度。</p><ul>{links}</ul><p><a href="report.json">report.json</a> · <a href="frame_metrics.csv">逐帧指标</a></p>'''
    (a.output/"index.html").write_text(html)
    print(json.dumps({"output":str(a.output),"episodes":len(summaries),"frames":int(sum(x["frames"] for x in summaries)),"aggregate":report["aggregate"]},ensure_ascii=False))


if __name__ == "__main__": main()
