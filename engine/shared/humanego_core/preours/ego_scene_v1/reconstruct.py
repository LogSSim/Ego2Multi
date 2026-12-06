"""Reconstruct the first 1112_50 tabletop episode from the HEAD rig."""
import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from model import create_scene, lemon_vertices, look_at
from rgb_masks import largest_component, semantic_masks


EPISODE = "episode_20261112_162117_904061_f61752"
H20 = Path("/opt/ego2multi/workspace/others/humanego")
DEFAULT_CAPTURE = Path("/opt/ego2multi/workspace/data/humanego/1112_50") / EPISODE / "episode.hdf5"
BASELINE = H20 / "new_skill_1118/baseline_cache/episodes" / EPISODE / "head"
DEFAULT_ACTIONS = H20 / "1112_50_new_skill_1118_20261119/data/head/ours" / EPISODE / "actions_marker_ours.npz"
REST_INITIAL = list(range(0, 37, 6))
REST_FINAL = list(range(130, 153, 5))


def save_json(path, obj):
    def native(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value))
    path.write_text(json.dumps(obj, default=native, indent=2, allow_nan=False) + "\n")


def project(points, t_cam_world, k):
    cam = points @ t_cam_world[:3, :3].T + t_cam_world[:3, 3]
    pix = cam @ k.T
    return pix[..., :2] / pix[..., 2, None]


def intersect_plane(uv, k, t_cam_world, z):
    t_world_cam = np.linalg.inv(t_cam_world)
    origin = t_world_cam[:3, 3]
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(k).T @ t_world_cam[:3, :3].T
    return origin + rays * ((z - origin[2]) / rays[:, 2, None])


def tag_corners(size):
    return np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * size/2


def calibrate_rig(g, left, right, baseline):
    # The initial transforms for this recording all come from the primary HEAD
    # marker. The saved FIX-derived fallback/tag relation is never used.
    if not np.all(g["head_pose_source"] == 1):
        raise ValueError("This scene recipe expects direct primary marker observations")
    init = g["T_head_marker"]
    size = float(g["marker_size_m"])
    canonical = tag_corners(size)
    observed = np.stack([g["native_head_tag0_corners_px"], g["native_head_tag1_corners_px"]], axis=1)
    rows, tags, eyes = np.where(np.isfinite(observed).all(axis=(-1, -2)))
    pixels = observed[rows, tags, eyes]
    pairs = np.flatnonzero(np.isfinite(observed[:, 1, 0]).all(axis=(1, 2)))
    second = np.median([intersect_plane(observed[i, 1, 0], left, init[i], 0) for i in pairs], axis=0)
    direction = second[1] - second[0]
    initial_board = [*second[:, :2].mean(axis=0), np.arctan2(direction[1], direction[0])]
    rv = Rotation.from_matrix(init[:, :3, :3]).as_rotvec()
    initial = np.r_[initial_board, np.column_stack((rv, init[:, :3, 3])).ravel()]
    def decode(params):
        xy, yaw = params[:2], params[2]
        tag1 = canonical @ Rotation.from_euler("z", yaw).as_matrix().T + [*xy, 0]
        cams = params[3:].reshape(-1, 6)
        return np.stack([canonical, tag1]), Rotation.from_rotvec(cams[:, :3]).as_matrix(), cams[:, 3:]
    def residual(params):
        board, rot, trans = decode(params)
        cam = np.einsum("nij,nkj->nki", rot[rows], board[tags]) + trans[rows, None, :]
        cam[:, :, 0] -= eyes[:, None] * baseline
        xy = cam[:, :, :2] / cam[:, :, 2, None]
        intr = np.stack([left, right])[eyes]
        uv = xy * intr[:, None, [0, 1], [0, 1]] + intr[:, None, :2, 2]
        return (uv - pixels).ravel()
    jac = lil_matrix((pixels.size, len(initial)), dtype=bool)
    for j, i in enumerate(rows):
        block = slice(8*j, 8*j+8)
        if tags[j] == 1:
            jac[block, :3] = True
        jac[block, 3+6*i:9+6*i] = True
    fit = least_squares(residual, initial, jac_sparsity=jac.tocsr(), loss="soft_l1",
                        f_scale=1., x_scale="jac", max_nfev=30)
    board, rot, trans = decode(fit.x)
    cams = np.tile(np.eye(4), (len(init), 1, 1))
    cams[:, :3, :3], cams[:, :3, 3] = rot, trans
    err = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
    return cams, board, dict(dictionary="DICT_APRILTAG_36h11", ids=[0, 1], square_size_m=size,
            corners_marker_m=board, observed_stereo_corners=len(err),
            reprojection_median_px=np.median(err), reprojection_p95_px=np.percentile(err, 95))


def observations(capture, cams, k):
    obs = []
    for i, t in enumerate(cams):
        rgb = capture["data/head_left_rgb"][i]
        depth = capture["data/head_depth_m"][i]
        fruit, blue = semantic_masks(rgb)
        fruit = largest_component(fruit)
        contours, _ = cv2.findContours(fruit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours or cv2.contourArea(contours[0]) < 200:
            raise ValueError(f"Insufficient visible lemon at frame {i}")
        contour = contours[0].reshape(-1, 2).astype(float)
        interior = cv2.erode(fruit, np.ones((7, 7), np.uint8)) > 0
        v, u = np.where(interior & np.isfinite(depth) & (depth > .1) & (depth < 1.6))
        if len(u) < 30:
            raise ValueError(f"Insufficient visible lemon depth at frame {i}")
        z = depth[v, u]
        keep = np.abs(z - np.median(z)) < .045
        u, v, z = u[keep], v[keep], z[keep]
        samples = np.linspace(0, len(u)-1, min(len(u), 96), dtype=int)
        xyz = np.column_stack((u[samples], v[samples], np.ones(len(samples)))) @ np.linalg.inv(k).T
        xyz *= z[samples, None]
        world = (xyz - t[:3, 3]) @ t[:3, :3]
        obs.append(dict(contour=contour, points=world, color=np.median(rgb[v, u], axis=0),
                        visible_px=cv2.countNonZero(fruit)))
        if i in REST_INITIAL + REST_FINAL:
            v, u = np.where(largest_component(blue))
            obs[-1].update(ring_uv=np.column_stack((u[::4], v[::4])), ring_color=np.median(rgb[v,u], axis=0))
    return obs


def fit_ring(obs, cams, k):
    ids = REST_INITIAL + REST_FINAL
    radius = .003
    angles = np.arange(96)*2*np.pi/96
    basis = np.column_stack([np.ones(len(angles))] +
        [f(order*angles) for order in range(1, 7) for f in (np.sin, np.cos)])
    for _ in range(2):
        xy = np.concatenate([intersect_plane(obs[i]["ring_uv"], k, cams[i], radius)[:, :2] for i in ids])
        # Uniform angular bins avoid overweighting a near arc in the image.
        center = (np.percentile(xy, 1, axis=0) + np.percentile(xy, 99, axis=0)) / 2
        d = xy - center
        bins = np.round(np.arctan2(d[:, 1], d[:, 0]) * 96/(2*np.pi)).astype(int) % 96
        distance = np.linalg.norm(d, axis=1)
        inner, outer = np.array([np.percentile(distance[bins == b], [10, 90]) for b in range(96)]).T
        radius = float(np.median(outer-inner)/1.6)
    profile = basis @ np.linalg.lstsq(basis, (inner+outer)/2, rcond=None)[0]
    path = np.column_stack([center + profile[:, None] * np.column_stack([np.cos(angles), np.sin(angles)]),
                            np.full(len(angles), radius)])
    return dict(center_marker_xy_m=center, centerline_m=path, tube_radius_m=radius,
                outer_span_xy_m=np.ptp(path[:, :2], axis=0)+2*radius,
                rgb=np.median([obs[i]["ring_color"] for i in ids], axis=0)/255)


def fit_fruit(obs, cams, k):
    # Fit the visible outline and measured surface simultaneously. Rest frames
    # constrain the bottom to the measured marker plane, breaking depth/size ambiguity.
    angles = np.arange(28)*2*np.pi/28
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    for o in obs:
        o["support"] = (o["contour"] @ directions.T).max(axis=0)
    def initial_xy_yaw(i, z):
        footprint = intersect_plane(obs[i]["contour"], k, cams[i], z)[:, :2]
        axis = np.linalg.eigh(np.cov(footprint.T))[1][:, -1]
        return np.r_[footprint.mean(0), np.arctan2(axis[1], axis[0])]
    def errors(xyz, yaw, radii, power, template, i):
        rot = Rotation.from_euler("z", yaw).as_matrix()
        silhouette = project(template @ rot.T + xyz, cams[i], k)
        support = (silhouette @ directions.T).max(axis=0) - obs[i]["support"]
        local = (obs[i]["points"][::4] - xyz) @ rot / radii
        radial = np.hypot(local[:, 1], local[:, 2])
        surface = (local[:, 0]**2 + radial**(1/power) - 1) * min(radii)/2
        return support, surface
    seed = initial_xy_yaw(0, .022)
    final_seed = initial_xy_yaw(REST_FINAL[0], .022)
    def shape_errors(params):
        a, b, c, power = params[-4:]
        radii = np.array([a, b, c])
        template = lemon_vertices(16, 28, power)*radii
        parts = []
        for indices, (x, y, yaw) in [(REST_INITIAL, params[:3]), (REST_FINAL, params[3:6])]:
            for i in indices:
                outline, surface = errors([x, y, c], yaw, radii, power, template, i)
                parts.extend([outline/1.7, surface/.006])
        return np.concatenate(parts)
    fits = []
    for shift_initial in (0., np.pi/2):
        for shift_final in (0., np.pi/2):
            start = np.r_[seed + [0, 0, shift_initial], final_seed + [0, 0, shift_final],
                          .041, .028, .024, .5]
            fits.append(least_squares(shape_errors, start,
                bounds=([-.7,-.3,-8]*2 + [.018,.012,.011,.22],
                        [.15,.75,8]*2 + [.08,.060,.05,.83]), loss="soft_l1", x_scale="jac"))
    fit = min(fits, key=lambda result: result.cost)
    x, y, angle, end_x, end_y, end_yaw, a, b, c, power = fit.x
    radii = np.array([a, b, c])
    template = lemon_vertices(16, 28, power)*radii
    states = []
    last = np.array([x, y, c, angle])
    for i in range(len(obs)):
        if i <= REST_INITIAL[-1]:
            states.append(last.copy())
            continue
        def track_errors(state):
            outline, surface = errors(state[:3], state[3], radii, power, template, i)
            # An occluding hand can remove part of the apparent outline. Allow
            # some overhang of the model on these frames, while enforcing depth.
            if 48 <= i <= 115:
                outline = np.minimum(outline, 0.) + .48*np.maximum(outline, 0.)
            return np.r_[outline/2.2, surface/.0055, (state[:3]-last[:3])/.023,
                         (state[3]-last[3])/.32]
        if i >= REST_FINAL[0]:
            # The rotation about Z is observable only modulo pi for this mesh.
            final_yaw = end_yaw + round((last[3]-end_yaw)/np.pi)*np.pi
            states.append(np.array([end_x, end_y, c, final_yaw]))
            continue
        lower_z, upper_z = c-.0002, .25
        guess = last.copy()
        guess[2] = np.clip(guess[2], lower_z, upper_z)
        last = least_squares(track_errors, guess, bounds=([-.75,-.4,lower_z,-16],
            [.25,.9,upper_z,16]), loss="soft_l1", x_scale="jac", max_nfev=30).x
        states.append(last.copy())
    states = np.array(states)
    return (dict(radii_m=radii, profile_power=power, full_size_m=2*radii,
                 rgb=np.median([obs[i]["color"] for i in REST_INITIAL], axis=0)/255),
            states[:, :3], states[:, 3])


def fruit_texture(capture, cams, k, fruit, poses, yaw, out):
    """Sample only camera-facing, segmented surface texels. Unknowns use median colour."""
    h, w = 192, 384
    vv, uu = np.indices((h,w))
    # PNG top is +X pole. Longitude is around the object's local X axis.
    lat = np.pi*(.5-(vv+.5)/h)
    lon = (uu+.5)*2*np.pi/w
    power = fruit["profile_power"]
    radius = np.cos(lat)**(2*power)
    unit = np.stack([np.sin(lat), radius*np.cos(lon), radius*np.sin(lon)], axis=-1)
    radii = np.asarray(fruit["radii_m"])
    surface = unit*radii
    normals = unit.copy()
    normals[:, :, 0] *= 2
    normals[:, :, 1:] *= radius[:, :, None]**(1/power-2)/power
    normals /= radii
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    base = fruit["rgb"]*255
    weight = np.zeros((h,w), float)
    colors = np.zeros((h,w,3), float)
    for i in REST_INITIAL:
        rot = Rotation.from_euler("z", yaw[i]).as_matrix()
        points = surface @ rot.T + poses[i]
        toward = np.linalg.inv(cams[i])[:3,3] - points
        toward /= np.linalg.norm(toward, axis=-1, keepdims=True)
        incidence = np.sum((normals @ rot.T)*toward, axis=-1)
        rgb = capture["data/head_left_rgb"][i]
        valid = cv2.erode(semantic_masks(rgb)[0], np.ones((7,7),np.uint8))
        uv = project(points, cams[i], k).astype("f4")
        color = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
        seen = cv2.remap(valid, uv, None, cv2.INTER_NEAREST) > 0
        wgt = np.maximum(incidence-.17, 0)**2 * seen
        colors += wgt[:, :, None]*color
        weight += wgt
    texture = (colors + .12*base)/(weight[:, :, None]+.12)
    cv2.imwrite(str(out/"assets/lemon.png"), np.rint(texture).astype("uint8")[:,:,::-1])
    fruit["texture_supported_texel_fraction"] = float(np.mean(weight>.08))


def tabletop(capture, cams, k, arms, board, fruit_xyz, out):
    # Two manually traced boundary samples per visible edge in HEAD frame 0,
    # stored in the 960x540 reference image. The near edge leaves the head FOV.
    back = [[617, 4], [847, 13]]
    left = [[142, 5], [78, 102]]
    right = [[884, 35], [926, 120]]
    def edge(pixels, dim):
        return np.mean(intersect_plane(np.array(pixels)/.75, k, cams[0], 0)[:, dim])
    nearest = min(intersect_plane([[640, 719]], k, cam, 0)[0, 0] for cam in cams)
    bounds = [nearest-.12, edge(back, 0), edge(right, 1), edge(left, 1)]
    xmin, xmax, ymin, ymax = bounds
    nx, ny = int(np.ceil((xmax-xmin)/.001)), int(np.ceil((ymax-ymin)/.001))
    xs = xmax - (np.arange(nx)+.5) * (xmax-xmin)/nx
    ys = ymax - (np.arange(ny)+.5) * (ymax-ymin)/ny
    x, y = np.meshgrid(xs, ys, indexing="ij")
    xyz = np.stack((x, y, np.zeros_like(x)), axis=-1)
    tiles = []
    for i in range(0, len(cams), 5):
        rgb = capture["data/head_left_rgb"][i]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        arm = cv2.resize(arms[i,0].astype(np.uint8), (1280,720), interpolation=cv2.INTER_NEAREST)
        masked = cv2.dilate((arm.astype(bool) | (hsv[:, :, 1] > 48)).astype(np.uint8),
                            np.ones((13, 13), np.uint8))
        # Photometric fusion is restricted to the calibrated tabletop. Measured
        # depth also rejects foreground objects left by a noisy arm mask.
        d = capture["data/head_depth_m"][i]
        uv = project(xyz, cams[i], k).astype("f4")
        sample = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
        dz = cv2.remap(d, uv, None, cv2.INTER_NEAREST)
        optical_z = xyz @ cams[i, 2, :3] + cams[i, 2, 3]
        inside = (uv[:,:,0] >= 2) & (uv[:,:,0] < rgb.shape[1]-2) & (uv[:,:,1] >= 2) & (uv[:,:,1] < rgb.shape[0]-2)
        invalid = ~inside | (cv2.remap(masked, uv, None, cv2.INTER_NEAREST, borderValue=1) != 0)
        fruit_region = (x-fruit_xyz[i,0])**2 + (y-fruit_xyz[i,1])**2 < .064**2
        sample[invalid | fruit_region | (np.isfinite(dz) & (abs(dz-optical_z) > .045))] = 0
        tiles.append(sample)
    stack = np.stack(tiles)
    count = np.any(stack, axis=-1).sum(axis=0)
    stack.sort(axis=0)
    pick = np.clip(len(tiles)-1 - np.round(.26*np.maximum(count-1, 0)).astype(int), 0, len(tiles)-1)
    atlas = stack[pick, np.arange(nx)[:, None], np.arange(ny)[None, :]].copy()
    supported = count >= 3
    base_color = np.median(atlas[supported], axis=0).astype("uint8")
    # A broad permanently shadowed region is lightened; small surface marks
    # survive. Unseen regions approach the median desk colour without copying
    # long streaks from the boundary of the camera frustum.
    confidence = supported.astype("f4")
    blur = lambda array: cv2.GaussianBlur(array, (0,0), 15)
    support_weight = blur(confidence)[:, :, None]
    low = (blur(atlas.astype("f4") * confidence[:, :, None]) + 0.02*base_color) / (support_weight+.02)
    corrected = atlas.astype("f4") + .65*(base_color.astype("f4")-low)
    fill = .35*low + .65*base_color
    weight = np.minimum(count/12, 1.)[:, :, None] * supported[:, :, None]
    atlas = np.clip(weight*corrected + (1-weight)*fill, 0, 255).astype("uint8")
    # The print patterns are known. Reinsert them at the measured corners so
    # an arm, shadow or rounded interpolated pixel never becomes part of a tag.
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for tag, corners in enumerate(board):
        black = cv2.aruco.generateImageMarker(dictionary, tag, 240)
        print_image = cv2.copyMakeBorder(black, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=244)
        print_image[print_image == 0] = 32
        print_image[print_image == 255] = 220
        px = np.column_stack([(ymax-corners[:, 1])/(ymax-ymin)*ny-.5,
                              (xmax-corners[:, 0])/(xmax-xmin)*nx-.5])
        warp = cv2.getPerspectiveTransform(np.float32([[5.5,5.5],[245.5,5.5],[245.5,245.5],[5.5,245.5]]),
                                           px.astype("f4"))
        patch = cv2.warpPerspective(print_image, warp, (ny,nx))
        area = cv2.warpPerspective(np.full_like(print_image, 255), warp, (ny,nx)) > 127
        atlas[area] = patch[area, None]
    cv2.imwrite(str(out/"assets/desk.png"), atlas[:, :, ::-1])
    cv2.imwrite(str(out/"assets/desk_observations.png"), count.astype("uint8"))
    return dict(bounds_xy_m=bounds, z_m=0., thickness_m=.032, observed_texel_fraction=float(supported.mean()),
                atlas_frames=list(range(0, len(cams), 5)), edge_samples_960x540=dict(back=back,left=left,right=right),
                near_edge_extrapolation_m=.12, resolution_px=[ny,nx])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=DEFAULT_CAPTURE)
    parser.add_argument("--geometry", type=Path, default=BASELINE/"geometry.npz")
    parser.add_argument("--arm-masks", type=Path, default=BASELINE/"masks.npz")
    parser.add_argument("--actions", type=Path, default=DEFAULT_ACTIONS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.capture.parent.name != EPISODE:
        parser.error("The edge observations and rest intervals belong to " + EPISODE)
    out = args.out
    (out/"assets").mkdir(parents=True, exist_ok=True)
    with h5py.File(args.capture, "r") as capture, np.load(args.geometry) as geo, np.load(args.arm_masks) as masks, np.load(args.actions) as actions:
        meta = json.loads(capture.attrs["metadata_json"])
        head = meta["cameras"]["head"]
        k = np.array(head["left"]["K"])
        np.testing.assert_allclose(k, geo["K_head"])
        records = [json.loads(row) for row in capture["frames"]]
        ids = [r["index"] for r in records]
        times = np.array([r["head"]["image_timestamp_ns"] for r in records])
        for source in [geo, masks, actions]:
            np.testing.assert_array_equal(source["head_image_timestamp_ns"], times)
            np.testing.assert_array_equal(source["frame_index"], ids)
        cams, board, tags = calibrate_rig(geo, k, np.array(head["right"]["K"]), head["stereo_baseline_m"])
        print(f"HEAD board fit: median {tags['reprojection_median_px']:.2f} px", flush=True)
        obs = observations(capture, cams, k)
        ring = fit_ring(obs, cams, k)
        fruit, xyz, yaw = fit_fruit(obs, cams, k)
        fruit_texture(capture, cams, k, fruit, xyz, yaw, out)
        print("Lemon dimensions (m):", fruit["full_size_m"], flush=True)
        table = tabletop(capture, cams, k, masks["arm_removal_mask"], board, xyz, out)
        world_cam = np.linalg.inv(cams)
        grasps = world_cam @ geo["T_head_marker"] @ actions["T_marker_grasp"]
        replay = dict(frame_index=ids, head_image_timestamp_ns=times, time_s=(times-times[0])/1e9,
            T_marker_head=world_cam, lemon_xyz=xyz, lemon_yaw=yaw, T_marker_grasp=grasps,
            grasp_valid=actions["action_valid"], grasp_state=actions["grasp_state"],
            visible_lemon_pixels=[o["visible_px"] for o in obs])
        target = np.r_[(xyz[0, :2]+ring["center_marker_xy_m"])/2, .025]
        side = look_at(target + [-.20, -.49, .41], target)
        scene = dict(episode=EPISODE, frames=len(cams), frame="primary marker 0, metres, +Z above desk",
            camera=dict(K=k, size=head["left"]["image_size"], source="rectified HEAD left",
                        head_poses="trajectory.npz:T_marker_head"),
            side=dict(T_marker_camera=side, look_at_marker_m=target, role="unobserved virtual viewpoint"),
            tags=tags, table=table, ring=ring, lemon=fruit,
            physics_assumptions=dict(lemon_mass_kg=.055, lemon_sliding_friction=.8,
                lemon_rolling_friction_m=.0012, desk_sliding_friction=.72,
                gripper="parallel-jaw proxy; marker +X opening, +Y toward tips; 85 mm maximum gap"),
            data_scope=dict(scene_fit="HEAD RGB, native HEAD stereo tag corners and aligned metric depth",
                fix="only in separate validation; no FIX fit, imagery, object labels or appearance",
                static_fill="marker plane supports desk; unknown tabletop texels use extended/median table color; neutral background",
                fruit_model="fitted tapered ellipsoid, inferred underside, horizontal long axis, roll unobservable",
                playback="per-frame outline/depth fit and precomputed HEAD 1118 virtual grasps; kinematic pose replay"),
            source_files={key:str(getattr(args,key)) for key in ["capture","geometry","arm_masks","actions"]})
    save_json(out/"reconstruction.json", scene)
    np.savez_compressed(out/"trajectory.npz", **replay)
    create_scene(out, scene, replay)
    print("Scene:", out/"scene.xml", flush=True)


if __name__ == "__main__":
    main()
