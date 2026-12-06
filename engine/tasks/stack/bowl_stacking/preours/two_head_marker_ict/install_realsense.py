"""Install the measured fixed right RealSense RGB camera into the physical replay scene."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ego_scene_v1"))
from model import camera_xml


def install(source, calibration, destination):
    extrinsic=calibration/"extrinsics_realsense.yaml"
    intrinsic=calibration/"intrinsics_realsense.yaml"
    handeye=yaml.safe_load(extrinsic.read_text())
    rgb=yaml.safe_load(intrinsic.read_text())
    fix=json.loads((calibration/"fix_marker_base.json").read_text())
    if handeye["camera"]!=rgb or handeye["units"]!="meters" or handeye["cammount_link"]!="link_base":
        raise ValueError("Inconsistent camera profile or transform convention")
    if rgb["stream"]!="color_optical" or rgb["image_size"]!=[640,480] or np.any(rgb["dist"]):
        raise ValueError("Expected rectified native 640x480 color")
    base_cam=np.asarray(handeye["T_base_realsense"])
    world_base=np.asarray(fix["T_marker_base"])
    world_cam=world_base @ base_cam
    np.testing.assert_allclose(np.linalg.inv(world_base)@world_cam,base_cam,atol=2e-12)
    np.testing.assert_allclose(world_cam[:3,:3].T @ world_cam[:3,:3],np.eye(3),atol=1e-6)
    with np.load(calibration/"observations.npz") as z:
        left=z["realsense_base_tcp"] @ handeye["T_tcp_tag"]
        right=base_cam @ z["realsense_camera_tag"]
        err=np.linalg.inv(left) @ right
        t=1000*np.linalg.norm(err[:,:3,3],axis=1)
        rot=np.rad2deg(Rotation.from_matrix(err[:,:3,:3]).magnitude())
        np.testing.assert_allclose([t.mean(),rot.mean()],
            [handeye["fit_error"]["translation_mean_mm"],handeye["fit_error"]["rotation_mean_deg"]],atol=1e-5)
    destination.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source/"assets",destination/"assets",dirs_exist_ok=True)
    shutil.copy2(source/"trajectory.npz",destination/"trajectory.npz")
    tree=ET.parse(source/"scene.xml")
    world=tree.find("./worldbody")
    old=world.find("camera[@name='side']")
    old.set("name","wrist_cam")
    camera_xml(world,"side",world_cam,np.array(rgb["K"]),rgb["image_size"])
    tree.write(destination/"scene.xml",encoding="utf-8",xml_declaration=True)
    meta=json.loads((source/"reconstruction.json").read_text())
    measured=dict(serial=rgb["serial"],stream=rgb["stream"],fps=rgb["fps"],native_size=rgb["image_size"],
        native_K=rgb["K"],rectified_dist=rgb["dist"],T_base_camera=base_cam.tolist(),
        T_marker_base=world_base.tolist(),T_marker_camera=world_cam.tolist(),source_session=handeye["metadata"]["created_utc"],
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (extrinsic,intrinsic,calibration/"observations.npz",calibration/"fix_marker_base.json")},
        independent_validation=handeye["validation_status"],fit=handeye["fit_error"],
        policy_image="rectified 640x480 resized to 240x180 and horizontally padded by 40 pixels per side")
    meta["right_realsense"]=measured
    meta["side"]=dict(T_marker_camera=world_cam.tolist(),eye=world_cam[:3,3].tolist(),camera="side",
        look_at=(world_cam[:3,3]+world_cam[:3,2]).tolist(),serial=rgb["serial"],image_size=rgb["image_size"],K=rgb["K"])
    (destination/"reconstruction.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(dict(serial=rgb["serial"],xyz_marker=world_cam[:3,3].tolist(),fit_samples=len(t),fit_mm=t.mean(),fit_deg=rot.mean())))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","calibration","destination"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    install(a.source,a.calibration,a.destination)
