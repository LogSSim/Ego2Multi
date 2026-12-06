"""Compare pad contact geometry, friction and force on the 240 ms bowl replay."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from audit_stack_bowls_contact_params import DRIVE_NAMES, JAW_NAMES, try_scene
from audit_stack_bowls_slow_close import SlowCloseRig, TRACE_FIELDS
from fixed_lower_replay import DESTINATION
from new_skill_1118_remote_runtime import plain, read, sha, write
from replay import replay_one


OUT = DESTINATION/'gripper_hardware_sweep'
BASELINE = DESTINATION/'slow_close_sweep'/'close_240ms'
ASSETS = Path('/opt/ego2multi/workspace/data/humanego/menagerie_79a68d4')
PROFILES = {
    'baseline': {},
    'pair_095': {'upper_pad_mu': .95},
    'pair_060': {'upper_pad_mu': .60},
    'pair_130': {'upper_pad_mu': 1.30},
    'force_8n': {'actuator_force_limit_n': 8.},
    'force_4n': {'actuator_force_limit_n': 4.},
    'panda_pad': {'pad_shape':'panda'},
    'robotiq_pad': {'pad_shape':'robotiq_2f85'},
}


def xml_vector(values):
    return ' '.join(f'{value:.17g}' for value in values)


def footprint(kind):
    if kind == 'panda':
        source = ASSETS/'franka_emika_panda'/'panda.xml'
        mjcf = ET.parse(source)
        pad = mjcf.find(".//default[@class='fingertip_pad_collision_1']/geom")
        size = np.fromstring(pad.attrib['size'], sep=' ')
        width, length = 2*size[0], 2*size[2]
    else:
        source = ASSETS/'robotiq_2f85'/'2f85.xml'
        mjcf = ET.parse(source)
        pads = [mjcf.find(f".//default[@class='pad_box{i}']/geom") for i in (1,2)]
        sizes = np.stack([np.fromstring(node.attrib['size'], sep=' ') for node in pads])
        positions = np.stack([np.fromstring(node.attrib['pos'], sep=' ') for node in pads])
        np.testing.assert_allclose(positions[:, :2], np.repeat(positions[:1, :2],2,axis=0))
        np.testing.assert_allclose(sizes[0], sizes[1])
        np.testing.assert_allclose(abs(positions[0,2]-positions[1,2]), sizes[:,2].sum())
        width, length = 2*sizes[0,0], float(max(positions[:,2]+sizes[:,2])-min(positions[:,2]-sizes[:,2]))
    return dict(model=kind, source_xml=str(source), source_sha256=sha(source),
                face_width_mm=1000*width, face_length_mm=1000*length)


def build_scene(output, settings):
    folder = try_scene(output,{})
    file = folder/'scene.xml'
    if not settings:
        return folder, None
    stock = mujoco.MjModel.from_xml_path(str(file))
    tree = ET.parse(file)
    root = tree.getroot()
    pad_desc = None
    if 'upper_pad_mu' in settings:
        pads = [stock.geom(name).id for name in JAW_NAMES]
        upper = root.find("worldbody/body[@name='upper_bowl_body']")
        contact = root.find('contact')
        mu = settings['upper_pad_mu']
        for geom in upper.findall('geom'):
            if geom.get('contype') == '0':
                continue
            body_surface = stock.geom(geom.attrib['name']).id
            for pad, name in zip(pads, JAW_NAMES):
                assert stock.geom_priority[pad] == stock.geom_priority[body_surface]
                assert stock.geom_solmix[pad] == stock.geom_solmix[body_surface]
                slide,torsion,roll = np.maximum(stock.geom_friction[pad],stock.geom_friction[body_surface])
                np.testing.assert_allclose(slide, .95)
                normal_ref = (stock.geom_solref[pad]+stock.geom_solref[body_surface])/2
                normal_imp = (stock.geom_solimp[pad]+stock.geom_solimp[body_surface])/2
                dimension = max(int(stock.geom_condim[pad]),int(stock.geom_condim[body_surface]))
                ET.SubElement(contact,'pair',geom1=name,geom2=geom.attrib['name'],condim=str(dimension),
                    friction=xml_vector((mu,mu,torsion,roll,roll)),solref=xml_vector(normal_ref),
                    solimp=xml_vector(normal_imp),margin='0',gap='0')
    if 'actuator_force_limit_n' in settings:
        limit = settings['actuator_force_limit_n']
        for name in DRIVE_NAMES:
            root.find(f"actuator/position[@name='{name}']").set('forcerange',xml_vector((-limit,limit)))
    if 'pad_shape' in settings:
        pad_desc = footprint(settings['pad_shape'])
        gripper = root.find("worldbody/body[@name='gripper']")
        for side in ('left','right'):
            jaw = gripper.find(f"body[@name='{side}_jaw']")
            body = stock.body(jaw.attrib['name'])
            ET.SubElement(jaw,'inertial',mass=xml_vector(np.atleast_1d(body.mass)),pos=xml_vector(body.ipos),
                          quat=xml_vector(body.iquat),diaginertia=xml_vector(body.inertia))
            finger = jaw.find(f"geom[@name='{side}_finger']")
            size = np.fromstring(finger.attrib['size'],sep=' ')
            position = np.fromstring(finger.attrib['pos'],sep=' ')
            size[1:] = np.array([pad_desc['face_length_mm'],pad_desc['face_width_mm']])*.0005
            position[1] = 0.
            finger.set('size',xml_vector(size))
            finger.set('pos',xml_vector(position))
            finger.attrib.pop('mass',None)
    tree.write(file,encoding='utf-8',xml_declaration=True)
    # Robot inertia, actuation transmission, camera and bowl assets are the
    # same physical objects in this contact experiment.
    alternative = mujoco.MjModel.from_xml_path(str(file))
    for field in ('body_mass','body_inertia','body_ipos','body_iquat','cam_pos','cam_quat','cam_intrinsic',
                  'qpos0','actuator_gainprm','actuator_biasprm','jnt_axis','jnt_range'):
        np.testing.assert_allclose(getattr(alternative,field),getattr(stock,field),rtol=0.,atol=1e-10,err_msg=field)
    return folder, pad_desc


def first_sustained(mask, steps):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return next((int(a) for a,b in zip(edges[::2],edges[1::2]) if b-a>=steps),None)


class ForceAuditRig(SlowCloseRig):
    def __init__(self, scene, settings):
        super().__init__(scene, settings)
        self.pad_index = {int(geom):i for i,geom in enumerate(self.pad_ids)}
        self.actuators = [self.model.actuator(name).id for name in DRIVE_NAMES]
        self.wrench = np.zeros(6)

    def reset_fruit(self, data, xy, initial_pose):
        self.active_close = False
        self.settled_z = None
        self.before_open = None
        self.force_samples = []
        return super().reset_fruit(data, xy, initial_pose)

    def begin_hand_motion(self, data, goal, quaternion, closed):
        if self.active_close and not closed:
            self.before_open = self.stack(data,self.settled_z)
        self.active_close = bool(closed)
        return super().begin_hand_motion(data, goal, quaternion, closed)

    def contact(self, data):
        upper, table = super().contact(data)
        if self.settled_z is None:
            self.settled_z = float(data.qpos[self.upper_adr+2])
        if not self.active_close:
            return upper,table
        elapsed = data.time-self.close_time
        if self.force_samples and elapsed<=self.force_samples[-1][0]:
            return upper,table
        normal = [0.,0.]
        if self.jaws & upper:
            for index,point in enumerate(data.contact):
                if point.efc_address < 0:
                    continue
                a,b = int(point.geom1),int(point.geom2)
                pad = a if a in self.pad_index and b in self.upper_geoms else b if b in self.pad_index and a in self.upper_geoms else None
                if pad is not None:
                    mujoco.mj_contactForce(self.model,data,index,self.wrench)
                    normal[self.pad_index[pad]] += float(max(0.,self.wrench[0]))
        self.force_samples.append((elapsed, *(pad in upper for pad in self.pad_ids), *normal,
                                   *abs(data.actuator_force[self.actuators]),
                                   float(data.qpos[self.upper_adr+2])-self.settled_z))
        return upper,table

    def force_metrics(self):
        t,l,r,nl,nr,al,ar,up = np.asarray(self.force_samples).T
        early = t<=.4+1e-8
        one_pad = np.logical_xor(l,r) & early
        normal_max = np.maximum(nl,nr)
        motor_max = np.maximum(al,ar)
        bilateral = (l>0)&(r>0)
        pad_any = (l>0)|(r>0)
        sustained = first_sustained(bilateral&(up>=.030),round(.10/self.dt))
        dropped = False
        if sustained is not None:
            returned = (~pad_any & (up<.008))[sustained+round(.10/self.dt):]
            dropped = first_sustained(returned,round(.08/self.dt)) is not None
        return dict(measured_pad_normal_peak_400ms_n=float(normal_max[early].max(initial=0.)),
            measured_pad_normal_peak_one_pad_400ms_n=float(normal_max[one_pad].max(initial=0.)),
            pad_normal_impulse_first_400ms_ns=float((nl[early]+nr[early]).sum()*self.dt),
            peak_actuator_output_first_400ms_n=float(motor_max[early].max(initial=0.)),
            peak_actuator_output_during_close_n=float(motor_max.max(initial=0.)),
            actuator_peak_when_pads_touch_first_400ms_n=float(motor_max[early & pad_any].max(initial=0.)),
            sustained_lift_at_physics_step_ms=None if sustained is None else float(t[sustained]*1000),
            dropped_to_table_before_open=bool(dropped), pre_open=self.before_open)


def checked_run(profile):
    baseline_path = BASELINE/'summary.json'
    stock_summary = json.loads(baseline_path.read_text())
    assert stock_summary['episodes']==50 and stock_summary['close_ramp_ms']==240
    assert stock_summary['scene_sha256']==sha(DESTINATION/'scene'/'scene.xml')
    output = OUT/profile
    assert output.resolve()==output
    output.mkdir(parents=True,exist_ok=False)
    for name in ('actions','object_tracks'):
        target = (DESTINATION/name).resolve(strict=True)
        assert target.is_relative_to(Path('/opt/ego2multi/workspace/others/humanego'))
        (output/name).symlink_to(target,target_is_directory=True)
    parameters = PROFILES[profile]
    scene,pad = build_scene(output,parameters)
    scene_sha = sha(scene/'scene.xml')
    rig = ForceAuditRig(scene,{'close_ramp_s':.240})
    rows = []
    try:
        for row in stock_summary['rows']:
            name,reference = row['episode'],row['result']
            result,_ = replay_one(rig,output,name,reference['trial'],scene_sha)
            path = Path('physical_replay')/f'{name}.npz'
            x,y = read(output/path),read(BASELINE/path)
            for field in TRACE_FIELDS:
                np.testing.assert_array_equal(x[field],y[field])
            for field in ('trial','source_actions_sha256','object_track_sha256','distractors','included_frame_count'):
                assert plain(result[field])==reference[field],(name,field)
            if profile=='baseline':
                np.testing.assert_array_equal(x['executed_qpos'],y['executed_qpos'])
                assert plain(result)==reference, name
            closure,forces = rig.extended_metrics(),rig.force_metrics()
            rows.append(dict(episode=name,result=result,closure=closure,forces=forces))
            print(json.dumps(dict(id=name.split('_')[2],lifted=result['lifted'],success=result['success'],
                                  pad=round(forces['measured_pad_normal_peak_400ms_n'],2),
                                  motor=round(forces['peak_actuator_output_first_400ms_n'],2))),flush=True)
    finally:
        rig.close()
    assert len(rows)==50
    report = dict(profile=profile,parameters=parameters,pad_source=pad,episodes=len(rows),close_ramp_ms=240,
                  scene_sha256=scene_sha,baseline_sha256=sha(baseline_path),source_actions_and_timestamps_match=True,
                  replay_baseline_reproduced=profile=='baseline', lifted=sum(x['result']['lifted'] for x in rows),
                  success=sum(x['result']['success'] for x in rows),rows=rows)
    write(output/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',choices=tuple(PROFILES))
    checked_run(parser.parse_args().profile)
