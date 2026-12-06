"""Reuse the lemon gripper controller and camera rig with a two-bowl contact predicate."""
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'two_head_marker_ict'))
from camera_rig import LAYOUTS, SCREEN_PATCHES, Rig
from eval_rollout import FPS, LIFT_HOLD_S, RELEASE_HOLD_S, ContactScene, Trial
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from rgb_geometry import build_ict

from bowls import LOWER, UPPER, WORKSPACE, contours, frame_from_normal
from scene import BowlScene, quat, stack_state


class BowlDynamics(ContactScene):
    def __init__(self, model, meta):
        self.model = model
        self.dt = model.opt.timestep
        self.shapes = meta['bowl_shapes']
        self.support = model.geom('support').id
        self.configure_hand()
        upper_id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'upper_bowl_body')
        self.upper_geoms = set(np.flatnonzero(model.geom_bodyid==upper_id))
        self.lower_xy = model.body('lower_bowl_body').pos[:2].copy()

    def reset_fruit(self, data, xy, initial_pose):
        lower = data.joint('lower_bowl_free')
        lower.qpos[:2] = self.lower_xy
        upper = data.joint('upper_bowl_free')
        upper.qpos[:2] = xy
        if initial_pose is not None:
            upper.qpos[:] = np.r_[initial_pose[:3,3], quat(initial_pose[:3,:3])]
        return upper

    def contact(self, data):
        upper_contacts = set()
        table_hit = False
        for contact in data.contact:
            a,b = int(contact.geom1),int(contact.geom2)
            if a in self.upper_geoms:
                upper_contacts.add(b)
            elif b in self.upper_geoms:
                upper_contacts.add(a)
            table_hit |= ((a == self.support and b in self.hand_geoms)
                          or (b == self.support and a in self.hand_geoms))
        return upper_contacts, table_hit

    def clearance(self, data):
        # Support on another bowl is scored by BowlTrial using the contact pair.
        return -1.

    def stack(self,data,settled=None):
        return stack_state(self.model,data,settled)

    def upper_position(self,data):
        return data.body('upper_bowl_body').xpos


class BowlTrial(Trial):
    def advance(self, env, xyz, rotation, grasp, **kwargs):
        before = self.data.time
        previous_streak, previous_best = self.release_streak, self.release_best
        super().advance(env, xyz, rotation, grasp, **kwargs)
        state = env.stack(self.data)
        self.release_streak = previous_streak+(self.data.time-before) if not self.grasp and state['stable_stack'] else 0.
        self.release_best = max(previous_best,self.release_streak)
        self.success = self.lift_best+1e-8>=LIFT_HOLD_S and self.release_streak+1e-8>=RELEASE_HOLD_S

    def report(self,env):
        final = env.stack(self.data,self.settled[2])
        return dict(trial=self.id, initial_upper_xy_m=self.spawn.tolist(),success=bool(self.success),
            lifted=bool(self.lift_best+1e-8>=LIFT_HOLD_S),two_finger_contact=bool(self.any_two_finger),
            placed_stable=bool(self.release_best+1e-8>=RELEASE_HOLD_S),max_lift_mm=1000*self.max_lift,
            lift_with_two_fingers_s=self.lift_best,stable_release_s=self.release_best,
            gripper_table_contact=bool(self.touched_table),dropped_off_table=bool(self.dropped_off_table),
            closed_at_least_once=self.first_close is not None,final_stack=final,
            max_gripper_tracking_error_mm=1000*self.max_track_error,frames=self.frames,replans=len(self.obs_log))


def screen_box(camera, K, center, condition):
    point = camera[:3,:3].T@(center-camera[:3,3])
    xy = np.rint((K @ point)[:2]/point[2]).astype(int)
    (w,h), color = SCREEN_PATCHES[condition]
    x,y = xy
    return (max(0,x-w//2),max(0,y-h//2),min(320,x+w//2),min(180,y+h//2)), color


def bowl_pixels(rgb, role):
    masks = []
    for shape in contours(rgb,role):
        center, axes, angle = cv2.fitEllipse(shape)
        minor, major = sorted(axes)
        if minor < 4 or major < 9 or major > 139 or minor/major < .18:
            continue
        area = cv2.contourArea(shape)
        ellipse_area = np.pi*minor*major/4
        if not .48 < area/ellipse_area < 1.55:
            continue
        masks.append((np.array(center),major,minor,shape))
    return masks


def estimate_rgb(images, cameras, intrinsic, shapes, previous, grasp, bounds, consensus=False,
                 canonical=True):
    """Known bowl dimensions and current RGB silhouettes. The simulator poses never enter the estimator."""
    valid = np.zeros(2,bool)
    poses = np.broadcast_to(np.eye(4),(2,4,4)).copy()
    state = np.full((2,3),np.nan) if previous is None else previous.copy()
    detected_per_camera = np.zeros((len(images),2),bool)
    for role in (LOWER,UPPER):
        bounds_xy = WORKSPACE[:2].T if role==LOWER else np.stack([bounds[0]-.12,bounds[1]+.12])
        estimates = []
        for view,(rgb,camera,K) in enumerate(zip(images,cameras,intrinsic)):
            h = shapes[role]['height_m']
            r = shapes[role]['radius_m']
            prior = state[role] if np.isfinite(state[role]).all() else None
            choices = []
            K_inv = np.linalg.inv(K)
            for uv,major,minor,_ in bowl_pixels(rgb,role):
                ray = camera[:3,:3] @ (K_inv @ [*uv,1.])
                if role == LOWER or not grasp:
                    if abs(ray[2]) < .06:
                        continue
                    length = (.72*h-camera[2,3])/ray[2]
                    xyz = camera[:3,3]+ray*length
                    if length < .16:
                        continue
                    xyz[2] = h
                    want = 2*K[0,0]*r/length
                    scale_cost = abs(major-want)/max(want,1.)
                    if scale_cost > .59:
                        continue
                else:
                    length = (2*K[0,0]*r)/major
                    xyz = camera[:3,3]+ray*length
                    xyz[2] += .28*h
                    scale_cost = .18
                    if not .022 < xyz[2] < .27:
                        continue
                if not ((xyz[:2] >= bounds_xy[0]) & (xyz[:2] <= bounds_xy[1])).all():
                    continue
                penalty = scale_cost+.10*(1-minor/major)
                if prior is not None:
                    penalty += 3.*np.linalg.norm(xyz-prior)
                choices.append((penalty,xyz))
            if choices:
                cost, xyz = min(choices,key=lambda item:item[0])
                estimates.append((cost,xyz))
                detected_per_camera[view,role] = True
        if not estimates:
            continue
        estimates.sort(key=lambda item:item[0])
        good = [(cost,xyz) for cost,xyz in estimates
                if np.linalg.norm(xyz-estimates[0][1]) < (.025 if consensus and role==LOWER else .050)]
        weight = [1/(.14+cost) for cost,_ in good]
        center = np.average([xyz for _,xyz in good],axis=0,weights=weight)
        pose = frame_from_normal(center,[0.,0.,1.])
        if not canonical and role == UPPER:
            # Keep a deterministic viewing-reference representative of axial SO(2).
            axis = np.asarray(cameras[0])[:2,0].copy()
            axis /= max(np.linalg.norm(axis),1e-9)
            pose[:2,:2] = [[axis[0],-axis[1]],[axis[1],axis[0]]]
        poses[role] = pose
        valid[role] = True
        state[role] = center
    return poses,valid,state,detected_per_camera


class BowlRig(Rig,BowlDynamics):
    def __init__(self, folder, calibration, bounds, scene=None):
        if scene is None:
            scene = BowlScene(folder)
        super().__init__(scene,folder,calibration)
        self.distractor_layout = {}
        self.bounds = np.asarray(bounds,float)
        self.screen_center = np.r_[self.bounds.mean(axis=0), self.shapes[UPPER]['height_m']]
        self.ring_consensus = False
        self.canonical_axis = True
        self.camera_pose_tokens = False
        self.pose_layout = None
        self.screen = False
        self.pose_screen = 'match'
        self.image_screen = True


    def reset_fruit(self, data, xy, initial_pose):
        self.scene.set_distractors(self.distractor_layout,data=data)
        return super().reset_fruit(data,xy,initial_pose)

    def detect(self, raw, layout, cameras, prior, grasp):
        views = list(LAYOUTS[layout])
        poses,valid,current,detected = estimate_rgb(raw,cameras[views],self.all_k[views],self.shapes,
             prior,grasp,self.bounds,self.ring_consensus,self.canonical_axis)
        return poses,valid,current

    def capture(self, hand, grasp, requested, texture, screen=False, *, pose_screen='match', depth=False):
        self.table.display(texture)
        transforms = self.camera_poses(hand)
        state = np.r_[hand[:3,3],hand[:3,:2].ravel(),grasp]
        raw, clean, depths = [],[],[]
        for view in requested:
            if view==1 and self.measured_right:
                rgb, classes = self.right_rgb(texture)
                if depth:
                    self.right_renderer.enable_depth_rendering()
                    native = self.right_renderer.render()
                    self.right_renderer.disable_depth_rendering()
                    z = cv2.copyMakeBorder(cv2.resize(native,(240,180),interpolation=cv2.INTER_NEAREST),
                                           0,0,40,40,cv2.BORDER_CONSTANT)
            else:
                name = 'head' if view==0 else 'wrist_cam'
                if view!=0:
                    self.scene.camera(name,transforms[view])
                if depth:
                    rgb,z,classes = self.scene.observation(name)
                else:
                    rgb = self.scene.rgb(name)
                    classes,_ = self.scene.class_mask()
            pose_rgb = rgb.copy()
            box = None
            if view == 0 and screen:
                box,color=screen_box(transforms[0],self.all_k[0],self.screen_center,screen)
                x0,y0,x1,y1=box
                if pose_screen != 'clear':
                    pose_rgb[y0:y1,x0:x1] = color
                if self.image_screen:
                    rgb = rgb.copy()
                    rgb[y0:y1,x0:x1] = color
            mask = cv2.dilate(np.uint8(classes==4),np.ones((3,3),np.uint8))
            mask[(classes==2)|(classes==3)] = 0
            erased = cv2.inpaint(rgb,mask,3,cv2.INPAINT_TELEA)
            rendered,_=render_virtual_gripper(erased,state,self.all_k[view],transforms[view],np.eye(4))
            if box and screen=='fixed_black' and self.image_screen:
                rendered[y0:y1,x0:x1]=color
            if depth:
                valid_z = np.isfinite(z)&(z>.05)&(z<2.5)&(mask==0)
                if box and self.image_screen:
                    valid_z[y0:y1,x0:x1] = False
                depths.append(np.round(np.where(valid_z,z,0)*1000).astype('u2'))
            raw.append(pose_rgb)
            clean.append(rendered)
        return (raw,np.stack(clean),np.stack(depths)) if depth else (raw,np.stack(clean))

    def state(self, trial, depth=False):
        self.scene.data = trial.data
        hand = self.hand_pose(trial.data)
        cameras = self.camera_poses(hand)
        visual=LAYOUTS[self.layout]
        pose_layout=self.pose_layout or self.layout
        geometry=LAYOUTS[pose_layout]
        requested=tuple(dict.fromkeys(visual+geometry))
        slots={view:index for index,view in enumerate(requested)}
        raw, clean, *depths = self.capture(hand,trial.grasp,requested,trial.texture,self.screen,
            depth=depth,pose_screen=self.pose_screen)
        objects, valid, trial.yaw = self.detect([raw[slots[v]] for v in geometry],pose_layout,
                                                cameras,trial.yaw,trial.grasp)
        gt = self.upper_position(trial.data)
        error = 1000*np.linalg.norm(objects[UPPER,:3,3]-gt) if valid[UPPER] else None
        trial.obs_log.append(dict(frame=trial.frames,object_valid=valid.tolist(),upper_position_error_mm=error))
        trial.latest_objects,trial.latest_object_valid = objects,valid
        selected=[slots[v] for v in visual]
        return clean[selected], depths[0][selected] if depths else None, hand, cameras, objects, valid
