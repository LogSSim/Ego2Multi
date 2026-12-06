"""Paired Drawer camera, board and cabinet conditions in simulator world coordinates."""
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from measure import load_json, project, rays


STANDARD = ("fixed", "moved", "fixed_screen", "fixed_black")
REAR = ("ego_oblique", "ego_rear", "drawer_reversed")
CONDITIONS = STANDARD + REAR
SCREEN_PATCHES = {"fixed_screen": ((34, 24), (71, 73, 75)), "fixed_black": ((68, 48), (0, 0, 0))}


def layout(row, scene, condition):
    cabinet = np.array(row["cabinet"])
    board = np.eye(4)
    if condition == "moved":
        rng = np.random.default_rng([5261126, int(row["name"].rsplit("_", 1)[1])])
        board[:2, 3] = rng.uniform(-.04, .04, 2)
        board[:3, :3] = Rotation.from_euler("z", rng.uniform(-12, 12), degrees=True).as_matrix()
    if condition == "drawer_reversed":
        cabinet[:3, :3] = Rotation.from_euler("z", 180, degrees=True).as_matrix() @ cabinet[:3, :3]
    if condition in ("ego_oblique", "ego_rear"):
        yaw = 120 if condition == "ego_oblique" else 180
        turn = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        camera = np.array(scene["T_marker_fix"])
        center = np.r_[np.asarray(scene["T_primary_backup"])[:2, 3] / 2, 0.]
        camera[:3, 3] = center + turn @ (camera[:3, 3] - center)
        # Aim at one fixed workspace point for every placement. Orbiting the
        # original off-axis gaze can move the handle outside the image.
        target = center + [0.,0.,.10]
        forward = target-camera[:3,3]
        forward /= np.linalg.norm(forward)
        right = np.cross(forward,[0.,0.,1.])
        right /= np.linalg.norm(right)
        camera[:3,:3] = np.column_stack((right,np.cross(forward,right),forward))
        scene = dict(scene, T_marker_fix=camera.tolist())
    return scene, cabinet, board


def training_knob_center(bank, measurements):
    scenes = {name:load_json(measurements/(name+".json")) for name in bank["sources"]["train"]}
    centers = []
    for row in bank["train_and_val"]:
        if row["partition"] == "train":
            scene = scenes[row["source"]]
            cabinet = np.asarray(row["cabinet"])
            point = [-scene["cabinet_depth_m"]/2-scene["handle_standoff_m"]-row["opening_m"],
                     scene["handle_offset_y_m"],scene["handle_height_m"],1.]
            centers.append((cabinet @ point)[:3])
    return np.median(centers,axis=0)


def obstruction(sensors, condition, center):
    if condition not in SCREEN_PATCHES:
        return None, (0, 0, 0)
    (w, h), color = SCREEN_PATCHES[condition]
    x, y = np.rint(project(center, sensors.k[0], sensors.cameras[0])).astype(int)
    box = (max(0, x-w//2), max(0, y-h//2), min(320, x+w//2), min(180, y+h//2))
    return tuple(map(int, box)), color


def detected_corners(model, data, scene):
    camera = np.asarray(scene["T_marker_fix"])
    intrinsic = np.asarray(scene["fix_intrinsic"])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    # Calibrate the repositioned tabletop at reset, before placing the drawer
    # and props, using the same optical reference for every policy.
    original = model.geom_group.copy()
    options = mujoco.MjvOption()
    options.geomgroup[4] = 0
    try:
        model.geom_group[:] = 4
        for name in ("tag_0", "tag_1", "support", "backdrop"):
            model.geom_group[model.geom(name).id] = 0
        with mujoco.Renderer(model, height=720, width=1280) as renderer:
            renderer.update_scene(data, camera="fix", scene_option=options)
            gray = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY)
    finally:
        model.geom_group[:] = original
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    positions = {}
    if ids is not None:
        for key, pixels in zip(ids.ravel(), corners, strict=True):
            if key in (0, 1):
                direction = rays(pixels.reshape(-1, 2), intrinsic, camera)
                xyz = camera[:3, 3] + direction * ((.0006-camera[2, 3])/direction[:, 2, None])
                positions[int(key)] = xyz[:, :2]
    # Fronto-parallel rectification uses the calibrated tabletop plane. This
    # improves decoding of obliquely viewed tags without using their reset pose.
    bounds = np.array([[-.25,.67],[.25,.67],[.25,-.16],[-.25,-.16]],np.float32)
    dst = np.array([[0,0],[750,0],[750,1245],[0,1245]],np.float32)
    src = project(np.c_[bounds,np.full(4,.0006)],intrinsic,camera).astype(np.float32)
    h = cv2.getPerspectiveTransform(src,dst)
    flat = cv2.warpPerspective(gray,h,(751,1246))
    corners, ids, _ = detector.detectMarkers(flat)
    if ids is not None:
        to_xy = cv2.getPerspectiveTransform(dst,bounds)
        for key, pixels in zip(ids.ravel(),corners,strict=True):
            if key in (0,1):
                positions[int(key)] = cv2.perspectiveTransform(pixels,to_xy).reshape(4,2)
    return positions


def estimate_board(measured, state):
    corners = .05 * np.array([[-1,1],[1,1],[1,-1],[-1,-1]])
    second = np.array(measured["T_primary_backup"])
    yaw = np.arctan2(second[1,0],second[0,0])
    r = Rotation.from_euler("z",yaw).as_matrix()[:2,:2]
    reference = {0:corners, 1:corners @ r.T + second[:2,3]}
    current = detected_corners(state.trial.model, state.trial.data, measured)
    seen = sorted(current.keys() & reference.keys())
    if not seen:
        return None, seen
    a = np.concatenate([reference[k] for k in seen])
    b = np.concatenate([current[k] for k in seen])
    u, _, vt = np.linalg.svd((a-a.mean(0)).T @ (b-b.mean(0)))
    r = vt.T @ np.diag([1., np.linalg.det(vt.T @ u.T)]) @ u.T
    transform = np.eye(4)
    transform[:2, :2], transform[:2, 3] = r, b.mean(0)-r @ a.mean(0)
    return transform, seen


def visible_knob_pixels(state):
    sensors, data = state.sensors, state.trial.data
    knob = state.trial.model.geom("drawer_knob").id
    counts = []
    renderer = sensors.renderer
    renderer.enable_segmentation_rendering()
    try:
        for view, camera in enumerate(sensors.camera_names):
            renderer.update_scene(data, camera=camera, scene_option=sensors.options)
            seg = renderer.render()
            visible = (seg[..., 0] == knob) & (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
            if view == 0 and state.patch is not None:
                x0, y0, x1, y1 = state.patch
                visible[y0:y1, x0:x1] = False
            counts.append(int(visible.sum()))
    finally:
        renderer.disable_segmentation_rendering()
    return counts


def knob_sightlines(state):
    """Independent ground-truth diagnostics, never included in policy observations."""
    trial, sensors = state.trial, state.sensors
    point = trial.data.geom("drawer_knob").xpos
    result = []
    groups = np.ones(6,np.uint8)
    groups[5] = 0
    for camera,k in zip(sensors.cameras,sensors.k,strict=True):
        uv = project(point,k,camera)
        ray = point-camera[:3,3]
        object_id = np.array([-1],np.int32)
        mujoco.mj_ray(trial.model,trial.data,camera[:3,3].copy(),ray/np.linalg.norm(ray),
                      groups,1,-1,object_id)
        geom = trial.model.geom(int(object_id[0])).name if object_id[0]>=0 else None
        in_front = (camera[:3,:3].T @ ray)[2]>0
        in_frame = bool(in_front and 0<=uv[0]<320 and 0<=uv[1]<180)
        result.append(dict(uv=uv.tolist(),in_frame=in_frame,first_surface=geom))
    return result
