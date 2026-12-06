"""CPU geometry shared by simulated and live RGB observations."""
import cv2
import numpy as np

from utils.utils_math import normalize_o6d, normalize_pos

SIZE = (320, 180)
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def resize_k(k):
    k = np.asarray(k, np.float64).copy()
    k[:2] *= .25
    k[:2,2] -= .375
    return k


def build_ict(hand, grasp, poses, valid, cameras, k, mean, std):
    """Single-hand marker ICT in the same order as the training loader."""
    def encode(t):
        return np.r_[normalize_pos(t[:3,3],mean,std),normalize_o6d(t[:3,:2].ravel())]
    tokens = [np.r_[1.,encode(hand),encode(np.eye(4)),grasp]]
    for i, kind in enumerate((3.,4.)):
        if valid[i]:
            tokens.append(np.r_[kind,encode(poses[i]),encode(np.linalg.solve(poses[i],hand)),-1.])
    mask = np.arange(8) < len(tokens)
    ict = np.zeros((8,20),np.float32)
    ict[mask] = tokens
    uv = np.full((len(cameras),2),np.nan,np.float32)
    if valid[0]:
        p = poses[0,:3,3]
        for i, (cam,intrinsic) in enumerate(zip(cameras,k)):
            q = cam[:3,:3].T@(p-cam[:3,3])
            if q[2]>.05:
                xy = ((intrinsic@q)[:2]/q[2]+.5)/SIZE
                if np.all((xy>=0)&(xy<=1)):
                    uv[i] = xy
    return ict,mask,uv


def calibrate_board(rgb, camera, intrinsic, table):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, params).detectMarkers(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    local, world, seen = [], [], []
    for tag, pixels in zip([] if ids is None else ids.ravel(), corners):
        if tag not in table.ids:
            continue
        ray = np.column_stack([pixels.reshape(4, 2), np.ones(4)]) @ np.linalg.inv(intrinsic).T @ camera[:3,:3].T
        estimated = camera[:3,3] - ray * (camera[2,3] / ray[:,2,None])
        local.extend(table.corners[table.ids.index(tag), :, :2])
        world.extend(estimated[:,:2])
        seen.append(int(tag))
    if not seen:
        return None, []
    local, world = np.array(local), np.array(world)
    u, _, vt = np.linalg.svd((local-local.mean(0)).T @ (world-world.mean(0)))
    rot = vt.T @ np.diag([1., np.linalg.det(vt.T @ u.T)]) @ u.T
    out = np.eye(4)
    out[:2,:2] = rot
    out[:2,3] = world.mean(0) - rot @ local.mean(0)
    return out, seen


def camera_frame_inputs(rgb, world_camera, K, hand, grasp, objects, valid, mean, std):
    camera_world = np.linalg.inv(world_camera)
    camera_objects = camera_world @ objects
    ict, mask, _ = build_ict(camera_world @ hand, grasp, camera_objects, valid,
                             np.eye(4)[None], K[None], mean, std)
    # The camera-frame checkpoint used pixel-center UV divided by the true W,H.
    uv = np.full((1, 2), np.nan, np.float32)
    p = camera_objects[0, :3, 3]
    if valid[0] and p[2] > .05:
        xy = (K @ p)[:2] / p[2] / rgb.shape[1::-1]
        if ((xy >= 0) & (xy <= 1)).all():
            uv[0] = xy
    return cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_LINEAR)[None], ict, mask, uv
