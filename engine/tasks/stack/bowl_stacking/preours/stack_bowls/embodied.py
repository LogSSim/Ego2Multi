"""Run stack bowls with the native MuJoCo arms used in the lemon comparisons."""

from pathlib import Path
from xml.etree import ElementTree as ET
import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from simulation import BowlRig
from scene import BASE_M, FRICTION, PROFILE, WALL_M, BowlScene, quat, stack_state, vertices
import embodiment_scene as lemon_contact
from eval_embodiment import EmbodiedRig, SoftLemonState
from embodiment_scene import (
    MOUNT_YAW_DEG, PREFIX, ROBOTS, SOFT_CELLS, SOFT_DAMPING_S, SOFT_POISSON,
    SOFT_RADIUS, TABLE_MOUNT, TCP_SITE, calibrate_tcp,
)

MENAGERIE = Path('/opt/ego2multi/workspace/data/humanego/menagerie_79a68d4')
SOFT_BOWL = 'soft_upper_bowl'
UPPER_MASS_KG = .130


def flexible_shell(radius, height, sectors=12, *, wall_m=WALL_M):
    if wall_m<=2*SOFT_RADIUS:
        raise ValueError('Flexible bowl shell needs clearance between the collision skins')
    profile = [(r*radius,z*height) for r,z in PROFILE]
    _, elevations = np.array(profile).T
    elevations = np.unique(np.r_[elevations,-height+BASE_M])
    outer = np.interp(elevations,[z for _,z in profile],[r for r,_ in profile])
    angles = 2*np.pi*np.arange(sectors)/sectors
    points = []
    layers = []
    for z,r in zip(elevations,outer):
        center_z = np.clip(z,-height+SOFT_RADIUS,-SOFT_RADIUS)
        ids = []
        for ring_radius in (r-wall_m+SOFT_RADIUS,r-SOFT_RADIUS):
            ids.append(np.arange(len(points),len(points)+sectors))
            points.extend(vertices(ring_radius,center_z,angles))
        layers.append(ids)
    elements = []

    def add_cell(faces):
        ids = sorted({vertex for face in faces for vertex in face})
        center = len(points)
        points.append(np.mean([points[i] for i in ids],axis=0))
        for face in faces:
            order = face.index(min(face))
            corners = face[order:]+face[:order]
            for j in range(1,len(corners)-1):
                elements.append([center,corners[0],corners[j],corners[j+1]])

    def connect_slices(low,high):
        sides = [[low[k],low[k-1],high[k-1],high[k]] for k in range(len(low))]
        add_cell([low,high,*sides])

    base_end = int(np.argmin(np.abs(elevations-(-height+BASE_M))))
    center_ids = []
    for z in elevations[:base_end+1]:
        center_ids.append(len(points))
        points.append([0,0,max(z,-height+SOFT_RADIUS)])
    for row,(bottom,top) in enumerate(zip(layers,layers[1:])):
        for i in range(sectors):
            j = (i+1)%sectors
            connect_slices([bottom[0][i],bottom[1][i],bottom[1][j],bottom[0][j]],
                           [top[0][i],top[1][i],top[1][j],top[0][j]])
            if row<base_end:
                connect_slices([center_ids[row],bottom[0][i],bottom[0][j]],
                               [center_ids[row+1],top[0][i],top[0][j]])
    points = np.asarray(points,float)
    cells = np.asarray(elements,int)
    volumes = np.linalg.det(points[cells[:,1:]]-points[cells[:,:1]])
    if np.min(np.abs(volumes))<1e-13:
        raise ValueError('Degenerate tetrahedra in the flexible bowl shell')
    negative = volumes<0
    cells[negative,2:] = cells[negative,2:][:,::-1]
    return points,cells,layers[-1][1]


def values(array):
    return ' '.join(map(str,np.asarray(array).ravel()))


def build_model(folder, meta, name, young, menagerie, contact_corrected=False):
    robot = ROBOTS[name]
    thickness=meta['bowl_collision_parameters']
    wall_m=thickness.get('wall_m_by_bowl',{}).get('upper_bowl',thickness['wall_m'])
    root = ET.parse(folder/'scene.xml').getroot()
    options = root.find('option')
    options.set('timestep','.001')
    options.set('integrator','discrete')
    if contact_corrected:
        options.set('impratio',str(robot.impratio))
    root.find('visual/quality').set('offsamples','0')
    compiler = root.find('compiler')
    for attribute in ('meshdir','texturedir'):
        compiler.set(attribute,str((folder/'assets').resolve()))
    world = root.find('worldbody')
    world.remove(world.find("body[@name='gripper']"))
    for tag in ('contact','equality','actuator'):
        root.remove(root.find(tag))
    rim = None
    if young is not None:
        upper = world.find("body[@name='upper_bowl_body']")
        world.remove(upper)
        shape = meta['bowl_shapes'][1]
        points,tetrahedra,rim = flexible_shell(shape['radius_m'],shape['height_m'],wall_m=wall_m)
        flex = ET.SubElement(world,'flexcomp',name=SOFT_BOWL,type='direct',dim='3',
            dof='trilinear',cellcount=values(SOFT_CELLS),point=values(points),element=values(tetrahedra),
            radius=str(SOFT_RADIUS),mass=str(UPPER_MASS_KG),pos=upper.get('pos'),
            rgba=values([*shape['rgb'],1]),group='2')
        contact = ET.SubElement(flex,'contact',condim='6',friction=values(FRICTION),selfcollide='none',solref='.01 1')
        if contact_corrected:
            contact.set('solmix','0')
        ET.SubElement(flex,'elasticity',young=str(young),poisson=str(SOFT_POISSON),damping=str(SOFT_DAMPING_S))
    environment = mujoco.MjSpec.from_string(ET.tostring(root,encoding='unicode'))
    arm = mujoco.MjSpec.from_file(str(menagerie/robot.xml))
    if robot.grip=='grip_fingers_actuator':
        gripper = mujoco.MjSpec.from_file(str(menagerie/'robotiq_2f85/2f85.xml'))
        arm.attach(gripper,prefix='grip_',site=arm.site('attachment_site'))
    if contact_corrected and name=='xarm7':
        for joint in arm.joints:
            if joint.name.startswith(('left_','right_')):
                joint.frictionloss = 0.
    calibration = calibrate_tcp(arm,robot,wall_m)
    position, rotation = calibration[:2]
    if contact_corrected:
        _, _, open_jaws, grip_jaws = calibration
        arm.add_key(name=lemon_contact.OPEN_JAW_KEY,qpos=open_jaws)
        arm.add_key(name=lemon_contact.GRASP_JAW_KEY,qpos=grip_jaws)
        if name=='xarm7':
            limit=lemon_contact.XARM_GRIP_TORQUE_LIMIT_NM
            arm.actuator(robot.grip).forcerange=[-limit,limit]
    base = Rotation.from_euler('z',MOUNT_YAW_DEG,degrees=True)
    mount = TABLE_MOUNT-base.apply(arm.body(robot.base).pos)
    environment.attach(arm,prefix=PREFIX,frame=environment.worldbody.add_frame(pos=mount,quat=quat(base.as_matrix())))
    environment.body(PREFIX+robot.wrist).add_site(
        name=TCP_SITE,pos=position,quat=quat(rotation),size=[.003,.003,.003],group=5,rgba=[0,0,0,0])
    model=environment.compile()
    if contact_corrected:
        surfaces=[model.geom('support').id]
        for side in robot.jaws:
            surfaces.extend(lemon_contact.jaw_geoms(model,model.body(PREFIX+side).id))
        model.geom_solref[surfaces]=lemon_contact.CONTACT_SOLREF
        model.geom_solimp[surfaces]=lemon_contact.CONTACT_SOLIMP
        if young is None:
            upper=model.body('upper_bowl_body').id
            model.geom_solmix[model.geom_bodyid==upper]=0.
    return model,rim


class BowlShell:
    def __init__(self, model, rim):
        self.id = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_FLEX,SOFT_BOWL)
        if self.id<0:
            raise ValueError('Missing flexible bowl mesh')
        start,count = model.flex_vertadr[self.id],model.flex_vertnum[self.id]
        self.vertices = slice(start,start+count)
        self.rim = start+rim
        start,count = model.flex_nodeadr[self.id],model.flex_nodenum[self.id]
        self.bodies = model.flex_nodebodyid[start:start+count]
        if not (model.body_jntnum[self.bodies]==3).all():
            raise ValueError('Expected three translation joints for each flexible bowl node')
        joints = model.body_jntadr[self.bodies,None]+np.arange(3)
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.axes = model.jnt_axis[joints]
        self.spawn_xy = model.body_pos[self.bodies].mean(axis=0)[:2]

    def start(self,data,xy):
        data.qpos[self.qpos] += self.axes@np.r_[xy-self.spawn_xy,0.]
        return BowlShellState(self,data)


class BowlShellState(SoftLemonState):
    @property
    def flex_id(self):
        return self.lemon.id

    @property
    def qpos(self):
        return self.data.flexvert_xpos[self.lemon.rim].mean(axis=0)

    @property
    def normal(self):
        rim = self.data.flexvert_xpos[self.lemon.rim]
        normal = np.cross(rim-np.roll(rim,1,axis=0),np.roll(rim,-1,axis=0)-rim).sum(axis=0)
        return normal/max(np.linalg.norm(normal),1.e-12)


class EmbodiedBowlRig(BowlRig):
    configure_hand = EmbodiedRig.configure_hand
    hand_pose = EmbodiedRig.hand_pose
    reset_hand = EmbodiedRig.reset_hand
    begin_hand_motion = EmbodiedRig.begin_hand_motion

    def __init__(self, folder, calibration, bounds, name, young=None, menagerie=MENAGERIE,
                 *, contact_corrected=False):
        meta = json.loads((folder/'reconstruction.json').read_text())
        model,rim = build_model(folder,meta,name,young,menagerie,contact_corrected)
        self.robot = ROBOTS[name]
        self.soft = BowlShell(model,rim) if rim is not None else None
        self.material = None if self.soft is None else dict(young_pa=young,mass_kg=UPPER_MASS_KG,
            poisson=SOFT_POISSON,damping_s=SOFT_DAMPING_S,vertices=int(model.nflexvert),
            tetrahedra=int(model.nflexelem),nodes=int(model.nflexnode))
        super().__init__(folder,calibration,bounds,scene=BowlScene(folder,model=model))
        self.scene.class_by_geom[list(self.hand_geoms)] = 4
        self.jaw_groups = tuple({geom for geom,side in self.jaw_map.items() if side==finger} for finger in self.jaws)

    def set_hand_target(self,data,position,rotation,fraction,motion):
        super().set_hand_target(data,position,rotation,fraction,motion)
        self.controller.apply(data,fraction,motion)

    def reset_fruit(self,data,xy,initial_pose):
        if self.soft is None:
            return super().reset_fruit(data,xy,initial_pose)
        if initial_pose is not None:
            raise ValueError('A flexible bowl starts upright at the given reset position')
        self.scene.set_distractors(self.distractor_layout,data=data)
        data.joint('lower_bowl_free').qpos[:2] = self.lower_xy
        return self.soft.start(data,xy)

    def contact(self,data):
        if self.soft is None:
            contacts,table_hit = super().contact(data)
        else:
            contacts,table_hit = set(),False
            for contact in data.contact:
                a,b = map(int,contact.geom)
                if contact.flex[0]==self.soft.id and b>=0:
                    contacts.add(b)
                if contact.flex[1]==self.soft.id and a>=0:
                    contacts.add(a)
                table_hit |= (a==self.support and b in self.hand_geoms) or (b==self.support and a in self.hand_geoms)
        return {self.jaw_map.get(geom,geom) for geom in contacts},table_hit

    def stack(self,data,settled=None):
        flex = BowlShellState(self.soft,data) if self.soft is not None else None
        return stack_state(self.model,data,settled,hand_geoms=self.hand_geoms,jaw_groups=self.jaw_groups,flex=flex)

    def upper_position(self,data):
        if self.soft is None:
            return super().upper_position(data)
        return BowlShellState(self.soft,data).qpos
