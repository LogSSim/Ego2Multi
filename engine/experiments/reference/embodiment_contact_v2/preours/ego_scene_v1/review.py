"""Check dynamics and native camera alignment; render the 1112 scene preview."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import mujoco
import numpy as np

from model import quat
from reconstruct import BASELINE, DEFAULT_CAPTURE, largest_component, save_json, semantic_masks
from render import Scene


def contacts(model, data):
    return {tuple(sorted([model.geom(c.geom1).name, model.geom(c.geom2).name])) for c in data.contact}


def encode_video(output, width, height, fps):
    return subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{width}x{height}","-r",str(fps),"-i","-","-an","-c:v","libx264","-preset","fast",
        "-crf","18","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",str(output)], stdin=subprocess.PIPE)


def physics(folder, film=False):
    model = mujoco.MjModel.from_xml_path(str(folder/"scene.xml"))
    meta = json.loads((folder/"reconstruction.json").read_text())
    ref = np.load(folder/"trajectory.npz")
    d = mujoco.MjData(model)
    dt = model.opt.timestep
    free = d.joint("lemon_free").qpos
    support_pair = ("fruit", "support")
    result = {}
    for where, xy in [("start", ref["lemon_xyz"][0, :2]), ("inside_ring", meta["ring"]["center_marker_xy_m"])]:
        mujoco.mj_resetData(model, d)
        free[:2] = xy
        free[2] += .06
        initial = float(free[2])
        for _ in range(round(1./dt)):
            mujoco.mj_step(model, d)
        touch = contacts(model, d)
        speed = np.linalg.norm(d.joint("lemon_free").qvel[:3])
        result[where] = dict(drop_m=initial-free[2], final_center_z_m=free[2], speed_m_s=speed,
                             supported=support_pair in touch, rim_contact=any("rim_" in str(p) for p in touch))
        if not (support_pair in touch and .04 < initial-free[2] < .08 and speed < .005):
            raise ValueError(f"Drop failed at {where}: {result[where]}")
    # This separate scripted check actuates the jaws and lifts the mocap
    # palm. The fruit is advanced solely by the contact solver.
    mujoco.mj_resetData(model, d)
    center = ref["lemon_xyz"][0]
    yaw = ref["lemon_yaw"][0]
    closing = np.array([np.cos(yaw), np.sin(yaw), 0.])
    if meta["lemon"]["radii_m"][0] >= meta["lemon"]["radii_m"][1]:
        closing = np.array([-np.sin(yaw), np.cos(yaw), 0.])
    forward = np.array([0., 0., -1.])
    d.mocap_quat[0] = quat(np.column_stack([closing, forward, np.cross(closing, forward)]))
    z_low = max(.009, center[2]-.008)
    d.mocap_pos[0] = [*center[:2], z_low+.10]
    d.joint("gripper_free").qpos[:] = np.r_[d.mocap_pos[0], d.mocap_quat[0]]
    mujoco.mj_forward(model, d)
    finger_contact = 0
    ring_xy = np.asarray(meta["ring"]["center_marker_xy_m"])
    lift = 0.
    renderer = mujoco.Renderer(model, height=288, width=512) if film else None
    proc = encode_video(folder/"physics_check.mp4", 1024, 320, 25) if film else None
    try:
        for step in range(round(3.90/dt)):
            t = step*dt
            progress = lambda start, duration: np.clip((t-start)/duration, 0., 1.)
            z = z_low + .10*(1-progress(0.,.38)) + .085*(progress(.75,.45)-progress(2.28,.40)+progress(3.02,.40))
            xy = center[:2] + (ring_xy-center[:2])*progress(1.45,.76)
            d.mocap_pos[0] = [*xy, z]
            d.ctrl[:] = -.04*(progress(.40,.20)-progress(2.72,.22))
            mujoco.mj_step(model, d)
            if 1.20 <= t < 1.45:
                contact = contacts(model, d)
                finger_contact += int(("fruit","left_finger") in contact and ("fruit","right_finger") in contact)
                lift = max(lift, float(free[2]-center[2]))
            if film and step % round(1/(25*dt)) == 0:
                panels = []
                for cam in ["head", "side"]:
                    renderer.update_scene(d, camera=cam)
                    panels.append(caption(renderer.render(), f"Physics  /  {cam.upper()}  /  {t:.2f} s"))
                proc.stdin.write(np.hstack(panels).tobytes())
    finally:
        if film:
            proc.stdin.close()
            code = proc.wait()
            renderer.close()
            if code:
                raise RuntimeError(f"Physics preview encoder exited {code}")
    result["scripted_pinch"] = dict(lift_m=lift, sustained_two_finger_contact_s=finger_contact*dt,
        passed=bool(lift>.055 and finger_contact*dt>.15))
    clearance = (np.linalg.norm(np.array(meta["ring"]["centerline_m"])[:,:2]-ring_xy, axis=1).min() -
                 meta["ring"]["tube_radius_m"] - max(meta["lemon"]["radii_m"]) - np.linalg.norm(free[:2]-ring_xy))
    touch = contacts(model,d)
    released = not any("fruit" in pair and any("finger" in name for name in pair) for pair in touch)
    speed = np.linalg.norm(d.joint("lemon_free").qvel[:3])
    result["scripted_place"] = dict(center_to_target_m=np.linalg.norm(free[:2]-ring_xy),
        conservative_rim_clearance_m=clearance, supported=support_pair in touch, released=released,
        final_speed_m_s=speed, passed=bool(clearance>0 and released and support_pair in touch and speed<.01))
    if not (result["scripted_pinch"]["passed"] and result["scripted_place"]["passed"]):
        raise ValueError(f"Contact demonstration failed: {result}")
    ref.close()
    return result


def iou(a, b):
    return np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1)


def metric_pair(rgb, depth, sim, geo, role, frame, detector):
    sim_rgb, sim_depth, labels = sim
    masks = [largest_component(m) != 0 for m in semantic_masks(rgb)]
    out = dict(frame=frame)
    for offset, name in enumerate(("lemon","ring")):
        mask = masks[offset]
        rendered = labels == offset+2
        actual_center = np.array(np.where(mask)).mean(axis=1)
        sim_center = np.array(np.where(rendered)).mean(axis=1)
        out[name+"_iou"] = iou(mask, rendered)
        out[name+"_centroid_error_px"] = np.linalg.norm(actual_center-sim_center)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2GRAY))
    errors = []
    for detected, tag in zip(corners, [] if ids is None else ids.ravel()):
        if tag in (0,1):
            reference = geo[f"native_{role}_tag{tag}_corners_px"][frame,0]
            if np.isfinite(reference).all():
                errors.extend(np.linalg.norm(reference-detected.reshape(4,2), axis=1))
    out["tag_corner_errors_px"] = errors
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    valid = np.isfinite(depth) & (depth>.1) & (depth<1.8) & np.isfinite(sim_depth)
    table = valid & (labels == 1) & (hsv[:,:,1] < 40) & (hsv[:,:,2] > 65)
    lemon = valid & masks[0] & (labels == 2)
    for name, region in [("table", table), ("lemon", lemon)]:
        out[name+"_depth_median_abs_mm"] = 1000*np.median(abs(depth[region]-sim_depth[region]))
        out[name+"_depth_pixels"] = np.count_nonzero(region)
    return out


def caption(rgb, title, width=512):
    h = round(rgb.shape[0]*width/rgb.shape[1])
    view = cv2.resize(rgb, (width,h), interpolation=cv2.INTER_AREA)
    panel = np.zeros((h+32,width,3), np.uint8)
    panel[:32] = [30,37,42]
    panel[32:] = view
    cv2.putText(panel, title, (12,22), cv2.FONT_HERSHEY_SIMPLEX, .52, (238,243,245), 1, cv2.LINE_AA)
    return panel


def jpeg(path, rgb):
    if not cv2.imwrite(str(path), rgb[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(path)


def evaluate(folder, capture, g):
    scene = Scene(folder, 1280)
    try:
        fix = json.loads(capture.attrs["metadata_json"])["cameras"]["fix"]
        k_fix = np.array(fix["left"]["K"])
        t_marker_fix = np.linalg.inv(g["T_fix_marker"])
        # Reuse the second render slot only during validation. The exported
        # side camera, fitted scene, transforms and textures are untouched.
        scene.camera("side", t_marker_fix, k_fix)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), params)
        results, pictures = {}, []
        frames = [0, 12, 24, 36, 132, 142, 152]
        for role, name in [("head","head"), ("fix","side")]:
            measures = []
            for i in frames:
                scene.frame(i, gripper=False)
                sim = scene.observation(name)
                actual = capture[f"data/{role}_left_rgb"][i]
                measures.append(metric_pair(actual, capture[f"data/{role}_depth_m"][i], sim, g, role, i, detector))
                if role == "fix" and i in [0,152]:
                    pictures.append(np.hstack([caption(actual, f"Recorded FIX  /  frame {i}", 640),
                        caption(sim[0], "MuJoCo at held-out FIX pose", 640)]))
            errors = np.concatenate([m["tag_corner_errors_px"] for m in measures])
            if len(errors) == 0:
                raise ValueError(f"No rendered tag matched a native {role} tag")
            summary = {key: float(np.median([m[key] for m in measures])) for key in (
                "lemon_iou", "ring_iou", "lemon_centroid_error_px", "ring_centroid_error_px",
                "table_depth_median_abs_mm", "lemon_depth_median_abs_mm")}
            summary.update(tag_corner_median_px=np.median(errors), tag_corner_p95_px=np.percentile(errors,95),
                           matched_tag_corners=len(errors))
            results[role] = dict(median_over_frames=summary, per_frame=measures)
        jpeg(folder/"heldout_fix.jpg", np.vstack(pictures))
        results["protocol"] = dict(frames=frames, size=[1280,720], gripper_proxy_in_validation=False,
            silhouette_reference="largest bright yellow / blue component in unmodified native RGB",
            depth_reference="native aligned optical-Z from ZED, not metrology",
            fixed_camera="existing independent FIX calibration supplied for scoring only",
            median_abs_camera_skew_ms=np.median(np.abs(g["head_image_timestamp_ns"][frames]-g["fix_image_timestamp_ns"][frames]))/1e6)
        return results
    finally:
        scene.close()


def preview(folder, capture):
    scene = Scene(folder, 512)
    fps = json.loads(capture.attrs["metadata_json"])["cameras"]["head"]["fps"]
    output = folder/"preview.mp4"
    proc = encode_video(output, 1536, 320, fps)
    stills = []
    try:
        for i in range(len(scene.path["frame_index"])):
            scene.frame(i)
            row = np.hstack([caption(capture["data/head_left_rgb"][i], f"Recorded HEAD  /  frame {i:03}"),
                             caption(scene.rgb("head"), "MuJoCo  /  recorded HEAD pose"),
                             caption(scene.rgb("side"), "MuJoCo  /  virtual side view")])
            proc.stdin.write(row.tobytes())
            if i in [0,93]:
                stills.append(row)
    finally:
        proc.stdin.close()
        status = proc.wait()
        scene.close()
    if status:
        raise RuntimeError(f"ffmpeg exited {status}")
    jpeg(folder/"comparison.jpg", np.vstack(stills))
    stream = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=codec_name,width,height,nb_read_frames,avg_frame_rate","-of","json",str(output)]))["streams"][0]
    if int(stream["nb_read_frames"]) != len(capture["frames"]):
        raise ValueError(f"Preview incomplete: {stream}")
    return stream


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    p.add_argument("--geometry", type=Path, default=BASELINE/"geometry.npz")
    args = p.parse_args()
    cv2.setNumThreads(1)
    checks = physics(args.scene, film=True)
    print("Physics", checks, flush=True)
    with h5py.File(args.capture, "r") as f, np.load(args.geometry) as g:
        report = evaluate(args.scene, f, g)
        for name in ["head","fix"]:
            print(name, report[name]["median_over_frames"], flush=True)
        video = preview(args.scene, f)
    save_json(args.scene/"validation.json", dict(mujoco_version=mujoco.__version__, physics=checks,
        camera_validation=report, preview=video))
    print("Verified preview:", video, flush=True)


if __name__ == "__main__":
    main()
