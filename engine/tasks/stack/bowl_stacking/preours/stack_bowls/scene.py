"""Generate two hollow rigid bowls in the calibrated lemon tabletop fixture."""
from pathlib import Path
import json
import shutil
import sys
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ego_scene_v1'))
from model import camera_xml, element, quat, save_obj
from render import Scene

from bowls import NAMES, UPPER
from distractors import ASSET_ROOT, KINDS, install

FRICTION = (.8, .007, .0012)
WALL_M = .0030
BASE_M = .010
CONTACT_SOLREF = ".008 1"
SECTORS = 20
PROFILE = ((.49, -1.), (.58, -.84), (.76, -.57), (.92, -.25), (1., 0.))


def vertices(radius, z, angles):
    return np.column_stack((radius * np.cos(angles), radius * np.sin(angles), np.full(len(angles), z)))


def bowl_geom(asset, body, name, shape, folder, wall_m=WALL_M):
    radius, height = shape['radius_m'], shape['height_m']
    profile = [(radius * r, height * z) for r, z in PROFILE]
    if not 0 < wall_m < profile[0][0]:
        raise ValueError('Bowl wall thickness must be positive and thinner than the bowl base radius')
    phi = np.arange(64) * (2 * np.pi / 64)
    rings = profile + [(r-wall_m, max(z, BASE_M-height)) for r,z in reversed(profile)]
    shell = np.concatenate([vertices(r, z, phi) for r, z in rings])
    bottom_outer, bottom_inner = len(shell), len(shell) + 1
    shell = np.vstack((shell, [0, 0, -height], [0, 0, -height+BASE_M]))
    faces = []
    for j in range(len(rings)-1):
        a = np.arange(64) + 64*j
        b = (np.arange(64)+1) % 64 + 64*j
        faces.extend(zip(a,b,b+64))
        faces.extend(zip(a,b+64,a+64))
    for j in range(64):
        faces.append((bottom_outer,(j+1)%64,j))
        faces.append((bottom_inner,(len(rings)-1)*64+j,(len(rings)-1)*64+(j+1)%64))
    mesh_name = name+'_visual'
    save_obj(folder/(mesh_name+'.obj'), shell, faces)
    element(asset, 'mesh', name=mesh_name, file=mesh_name+'.obj')
    element(body, 'geom', name=mesh_name, type='mesh', mesh=mesh_name,
            rgba=[*shape['rgb'],1], contype='0', conaffinity='0', mass='0')
    element(body, 'geom', name=name+'_bottom', type='cylinder',
            pos=[0,0,-height+BASE_M/2], size=[profile[0][0],BASE_M/2],
            mass='0.043', rgba='0 0 0 0', friction=FRICTION, condim='6', group='3', solref=CONTACT_SOLREF)
    cuts = 2 * np.pi * np.arange(SECTORS+1) / SECTORS
    faces = [(0,1,2), (0,2,3), (4,6,5), (4,7,6), (0,4,5), (0,5,1),
             (1,5,6), (1,6,2), (2,6,7), (2,7,3), (3,7,4), (3,4,0)]
    for band, ((lo,zlo),(hi,zhi)) in enumerate(zip(profile, profile[1:])):
        for i, angle in enumerate(cuts[:-1]):
            angles = np.array([angle, cuts[i+1]])
            def section(radius, z):
                return np.vstack((vertices(radius, z, angles),
                                  vertices(radius-wall_m, z, angles[::-1])))
            pts = np.vstack((section(lo,zlo),section(hi,zhi)))
            key = f'{name}_wall_{band}_{i}'
            save_obj(folder/(key+'.obj'), pts, faces)
            element(asset, 'mesh', name=key, file=key+'.obj')
            element(body, 'geom', name=key, type='mesh', mesh=key, mass=.087/(4*SECTORS),
                    rgba='0 0 0 0', condim='6', friction=FRICTION, group='3', solref=CONTACT_SOLREF)


def build(fixture, output, camera, camera_intrinsic, relation, objects, shapes, distractor_layout=None,
          size_record=None, *, wall_m=WALL_M):
    output.mkdir(parents=True, exist_ok=False)
    assets = output/'assets'
    assets.mkdir()
    for filename in ('desk.obj','desk.png'):
        shutil.copyfile(fixture/'assets'/filename, assets/filename)
    source = ET.parse(fixture/'scene.xml').getroot()
    source.set('model','HumanEgo stack bowls')
    asset, world = source.find('asset'), source.find('worldbody')
    thicknesses={shape['name']:shape.get('wall_m',wall_m) for shape in shapes}
    if any(thickness!=WALL_M for thickness in thicknesses.values()):
        custom = source.find('custom')
        if custom is None:
            custom = ET.SubElement(source,'custom')
        if len(set(thicknesses.values()))==1:
            element(custom,'numeric',name='bowl_wall_thickness_m',data=f'{next(iter(thicknesses.values())):.12g}')
        else:
            for name,thickness in thicknesses.items():
                element(custom,'numeric',name=f'{name}_wall_thickness_m',data=f'{thickness:.12g}')
    for item in list(asset):
        if item.get('name') in ('observed_lemon','fruit_surface','lemon','ring'):
            asset.remove(item)
    for item in list(world):
        name = item.get('name','')
        if name in ('lemon_body','blue_ring','head') or name.startswith('rim_'):
            world.remove(item)
    camera_xml(world, 'head', camera, camera_intrinsic, (1280,720))
    for index, name in enumerate(NAMES):
        initial = np.r_[objects[index,:2,3], shapes[index]['height_m']+.001]
        body = element(world, 'body', name=name+'_body', pos=initial)
        element(body, 'freejoint', name=name+'_free')
        bowl_geom(asset, body, name, shapes[index], assets, thicknesses[name])
    props=[]
    if distractor_layout is not None:
        choices={'grapes':'grapes_0','teapot':'teapot_0'}
        for name in KINDS:
            item=distractor_layout[name]
            size=item['visible_xy_span_m']
            props.append(install(asset,world,ASSET_ROOT/name/choices[name],name,item['xy_m'],
                                 item['yaw_rad'],size[0],item['height_p95_m'],assets,width=size[1]))
    ET.indent(source)
    ET.ElementTree(source).write(output/'scene.xml', encoding='utf-8', xml_declaration=True)
    old = json.loads((fixture/'reconstruction.json').read_text())
    keep = ('side','table','tags','right_realsense','gripper_profile')
    meta = {name:old[name] for name in keep if name in old}
    meta['camera'] = dict(size=[1280,720], K=camera_intrinsic.tolist())
    meta['bowl_shapes'] = shapes
    meta['tabletop_accepted_tag_edge_m'] = old['tags']['square_size_m']
    meta['bowl_size_reference'] = size_record
    meta['distractors'] = props
    meta['T_marker0_marker1_from_head'] = relation.tolist()
    meta['source_fixture'] = str(fixture)
    meta['pose_convention'] = 'Bowl origin at the center of the circular rim, +Z out of the bowl'
    meta['collision_geometry'] = 'Compound convex wall sectors and solid bottom, hollow interior'
    meta['bowl_collision_parameters'] = dict(wall_m=wall_m, base_m=BASE_M, contacts_solref=CONTACT_SOLREF)
    if any(thickness!=wall_m for thickness in thicknesses.values()):
        meta['bowl_collision_parameters']['wall_m_by_bowl']=thicknesses
    meta['scope'] = ('Lemon tabletop and gripper. Bowl diameter uses the selected calibration reference tag edge. '
                     'Bowl height is half the diameter. Pose tracks and distractor scale use HEAD stereo RGB-D.')
    (output/'reconstruction.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


class BowlScene(Scene):
    def __init__(self, folder, width=320, model=None):
        self.meta = json.loads((folder/'reconstruction.json').read_text())
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(folder/'scene.xml'))
        self.data = mujoco.MjData(self.model)
        self.width, self.height = width, round(9 * width / 16)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self.intrinsic = np.array(self.meta['camera']['K'])
        self.side_pose = np.array(self.meta['side']['T_marker_camera'])
        self.class_by_geom = np.zeros(self.model.ngeom, 'u1')
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            if name in ('support','desk_color'):
                self.class_by_geom[i] = 1
            elif name.startswith('upper_bowl_'):
                self.class_by_geom[i] = 2
            elif name.startswith('lower_bowl_'):
                self.class_by_geom[i] = 3
            elif name in ('palm','wrist','left_finger','right_finger'):
                self.class_by_geom[i] = 4
        mujoco.mj_forward(self.model, self.data)

    def objects(self, transforms, valid):
        for key, pose, visible in zip(NAMES,transforms,valid):
            target = self.data.joint(key+'_free')
            if visible:
                target.qpos[:] = np.r_[pose[:3,3], quat(pose[:3,:3])]
            else:
                target.qpos[:] = [0.,0.,-3.,1.,0.,0.,0.]
        mujoco.mj_forward(self.model, self.data)

    def set_distractors(self, poses=None, data=None):
        data = self.data if data is None else data
        poses = {} if poses is None else poses
        for item in self.meta.get('distractors',[]):
            name=item['name']
            slot=self.model.body(f'prop_{name}').mocapid[0]
            if name not in poses:
                data.mocap_pos[slot]=item['initial_xyz_m']
                data.mocap_quat[slot]=item['initial_quat']
                continue
            yaw=poses[name]['yaw_rad']+item['yaw_offset_rad']
            rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
            data.mocap_pos[slot,:2]=np.asarray(poses[name]['xy_m'])-rot@item['local_xyz_center_m'][:2]
            data.mocap_pos[slot,2]=item['initial_xyz_m'][2]
            data.mocap_quat[slot]=[np.cos(yaw/2),0.,0.,np.sin(yaw/2)]
        mujoco.mj_forward(self.model,data)

    def gripper(self, hand, closed, width=.085):
        if hand is None:
            self.data.mocap_pos[0] = [0.,0.,1.6]
            self.data.mocap_quat[0] = [1.,0.,0.,0.]
        else:
            self.data.mocap_pos[0] = hand[:3,3]
            self.data.mocap_quat[0] = quat(hand[:3,:3])
        self.data.joint('gripper_free').qpos[:] = np.r_[self.data.mocap_pos[0],self.data.mocap_quat[0]]
        slide = np.clip((width-.085)/2, -.04, 0.) if closed else 0.
        for side in ('left','right'):
            self.data.joint(side+'_slide').qpos[0] = slide
            self.data.actuator(side+'_drive').ctrl[0] = slide
        mujoco.mj_forward(self.model, self.data)


def stack_state(model, data, settled=None, *, hand_geoms=None, jaw_groups=None, flex=None):
    lower = data.body('lower_bowl_body')
    lower_id = model.body('lower_bowl_body').id
    if flex is None:
        upper = data.body('upper_bowl_body')
        upper_id = model.body('upper_bowl_body').id
        upper_pos, upper_axis = upper.xpos, upper.xmat.reshape(3,3)[:,2]
        upper_velocity = data.joint('upper_bowl_free').qvel
    else:
        upper_pos, upper_axis, upper_velocity = flex.qpos, flex.normal, flex.qvel
        upper_id = -1
    offsets = upper_pos-lower.xpos
    tilt = float(upper_axis@lower.xmat.reshape(3,3)[:,2])
    support = model.geom('support').id
    if hand_geoms is None:
        hand_geoms = {model.geom(name).id for name in ('left_finger','right_finger','palm','wrist')}
    if jaw_groups is None:
        jaw_groups = [{model.geom(name).id} for name in ('left_finger','right_finger')]
    upper_contacts, lower_contacts = set(), set()
    for contact in data.contact:
        g1,g2 = int(contact.geom1),int(contact.geom2)
        b1 = int(model.geom_bodyid[g1]) if g1>=0 else -1
        b2 = int(model.geom_bodyid[g2]) if g2>=0 else -1
        upper_first = b1==upper_id if flex is None else contact.flex[0]==flex.flex_id
        upper_second = b2==upper_id if flex is None else contact.flex[1]==flex.flex_id
        if upper_first and g2>=0:
            upper_contacts.add(g2)
        if upper_second and g1>=0:
            upper_contacts.add(g1)
        if b1 == lower_id:
            lower_contacts.add(g2)
        if b2 == lower_id:
            lower_contacts.add(g1)
    nested = lower_id in {model.geom_bodyid[i] for i in upper_contacts}
    both_fingers = all(side & upper_contacts for side in jaw_groups)
    hand_contact = bool(hand_geoms & upper_contacts)
    horizontal = float(np.linalg.norm(offsets[:2]))
    stable = (nested and not hand_contact and support in lower_contacts
              and support not in upper_contacts) and (
        .006 <= offsets[2] <= .050 and horizontal <= .018 and tilt >= np.cos(np.deg2rad(15))
        and np.linalg.norm(upper_velocity[:3]) < .04
        and np.linalg.norm(upper_velocity[3:]) < .5)
    return dict(nested_contact=bool(nested), stable_stack=bool(stable), either_gripper_contact=bool(hand_contact),
                both_fingers=bool(both_fingers), horizontal_offset_m=horizontal, rim_height_difference_m=float(offsets[2]),
                relative_tilt_deg=float(np.rad2deg(np.arccos(np.clip(tilt,-1,1)))),
                lift_m=None if settled is None else float(upper_pos[2]-settled))


def drop_control(scene):
    """Verify that the calibrated type of nested state can be supported by contact."""
    model, data = scene.model, scene.data
    mujoco.mj_resetData(model,data)
    upper = data.joint('upper_bowl_free')
    lower = data.joint('lower_bowl_free')
    upper.qpos[:2] = lower.qpos[:2]
    upper.qpos[2] = lower.qpos[2] + scene.meta['bowl_shapes'][UPPER]['height_m'] + .03
    duration = streak = 0.
    for _ in range(round(2 / model.opt.timestep)):
        mujoco.mj_step(model,data)
        state = stack_state(model,data)
        streak = streak + model.opt.timestep if state['stable_stack'] else 0.
        duration = max(duration,streak)
    return dict(**state, stable_duration_s=duration, pass_500ms=duration >= .5)
