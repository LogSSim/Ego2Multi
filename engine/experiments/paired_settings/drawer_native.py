"""Native MuJoCo joints and calibrated fingertip contacts for the recorded drawer fixture."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from xml.etree import ElementTree as ET
import os,sys,fcntl
import cv2,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from settings import *
from setting49 import MENAGERIE
from embodiment_scene import ROBOTS,PREFIX,TCP_SITE,LEMON_OFFSET_TCP_M,TABLE_MOUNT,MOUNT_YAW_DEG,OPEN_JAW_KEY,GRASP_JAW_KEY,XARM_GRIP_TORQUE_LIMIT_NM,calibrate_tcp,jaw_geoms
from eval_embodiment import ArmController
from drawer_sim import Drawer,FPS,build_model,frame_from_measurement,local_path,recorded_phase,transform,KNOB_RADIUS
from model import quat,camera_gl
from conditions import layout

DSET=Path('/opt/ego2multi/workspace/data/humanego/stack_drawer_new_demos_20261202/front_priority_conditions/drawer')
DRAWER=PRIOR/'drawer/run'
def build_base(scene,episode,robot,mount_delta,mount_y=0.,tool_roll=0.):
    root=DATA/'drawer/models'/robot/(episode+'_'+str(int(mount_delta*1000))+('_y%d_r%d'%(round(mount_y*1000),tool_roll) if mount_y or tool_roll else ''))
    root.mkdir(parents=True,exist_ok=True)
    file=root/'native.mjb'
    with (root/'model.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if file.exists():
            try:return mujoco.MjModel.from_binary_path(str(file))
            except ValueError:
                file.rename(file.with_name('invalid.'+str(os.getpid())+'.mjb'))
        return _compile_base(root,file,scene,robot,mount_delta,mount_y,tool_roll)
def _compile_base(root,file,scene,robot,mount_delta,mount_y,tool_roll):
    if not file.is_file():
        _,xml=build_model(scene,root)
        x=ET.fromstring(xml);world=x.find('worldbody');world.remove(world.find("body[@name='gripper']"))
        for tag in ('equality','actuator','contact'):x.remove(x.find(tag))
        spec=ROBOTS[robot]
        x.find('option').set('integrator','discrete');x.find('option').set('impratio',str(spec.impratio))
        environment=mujoco.MjSpec.from_string(ET.tostring(x,encoding='unicode'))
        arm=mujoco.MjSpec.from_file(str(MENAGERIE/spec.xml))
        if spec.grip=='grip_fingers_actuator':
            arm.attach(mujoco.MjSpec.from_file(str(MENAGERIE/'robotiq_2f85/2f85.xml')),prefix='grip_',site=arm.site('attachment_site'))
        if robot=='xarm7':
            for joint in arm.joints:
                if joint.name.startswith(('left_','right_')):joint.frictionloss=0
            arm.actuator(spec.grip).forcerange=[-XARM_GRIP_TORQUE_LIMIT_NM,XARM_GRIP_TORQUE_LIMIT_NM]
        pos,rot,open_q,close_q=calibrate_tcp(arm,spec,2*KNOB_RADIUS)
        # Drawer targets are the center of the pads at knob width.
        pos+=rot@LEMON_OFFSET_TCP_M
        arm.add_key(name=OPEN_JAW_KEY,qpos=open_q);arm.add_key(name=GRASP_JAW_KEY,qpos=close_q)
        yaw=Rotation.from_euler('z',MOUNT_YAW_DEG,degrees=True)
        mount=np.array(TABLE_MOUNT)+[mount_delta,mount_y,0]
        environment.attach(arm,prefix=PREFIX,frame=environment.worldbody.add_frame(pos=mount-yaw.apply(arm.body(spec.base).pos),quat=quat(yaw.as_matrix())))
        environment.body(PREFIX+spec.wrist).add_site(name=TCP_SITE,pos=pos,quat=quat(rot@Rotation.from_euler('y',tool_roll,degrees=True).as_matrix()),size=[.003]*3,group=5,rgba=[0]*4)
        model=environment.compile();tmp=file.with_name('native.'+str(os.getpid())+'.mjb');mujoco.mj_saveModel(model,str(tmp),None);tmp.replace(file)
    return mujoco.MjModel.from_binary_path(str(file))

def model_for(scene,episode,robot,cabinet,board,mount_delta=0.,mount_y=0.,tool_roll=0.):
    model=build_base(scene,episode,robot,mount_delta,mount_y,tool_roll)
    model.body('cabinet').pos[:]=cabinet[:3,3]
    model.body('cabinet').quat[:]=quat(cabinet[:3,:3])
    for index,offset in enumerate((np.eye(4),np.asarray(scene['T_primary_backup']))):
        mark=board@offset;geom=model.geom('tag_'+str(index))
        geom.pos[:]=[*mark[:2,3],.0006]
        geom.quat[:]=quat(Rotation.from_euler('z',np.arctan2(mark[1,0],mark[0,0])).as_matrix())
    for name in ('fix','head'):
        pos,q=camera_gl(np.array(scene['T_marker_'+name]));camera=model.camera(name);camera.pos[:]=pos;camera.quat[:]=q
    mujoco.mj_setConst(model,mujoco.MjData(model))
    return model

def controller(model,robot,first):
    spec=ROBOTS[robot];c=ArmController(model,spec)
    c.fingers=set().union(*(jaw_geoms(model,model.body(PREFIX+j).id) for j in spec.jaws))
    def under(node,parent):
        while node>0:
            if node==parent:return True
            node=model.body_parentid[node]
        return False
    wrist=model.body(PREFIX+spec.wrist).id
    c.hand_geoms={i for i,b in enumerate(model.geom_bodyid) if under(b,wrist)}
    # Choose the initial branch solely from the shared start and table clearance.
    c.reference=[first];return c

def replay_one(job):
    robot,row,params,destination=job
    dest=Path(destination)/robot/(row['name']+'.json')
    if dest.is_file():return read(dest)
    measured=read(DRAWER/'measurements'/(row['source']+'.json'))
    scene,cabinet,board=layout(row,measured,'fixed')
    mount,depth_shift,roll,side_shift=params[:4]
    grip_mode=params[4] if len(params)>4 else 0
    model=model_for(scene,row['source'],robot,cabinet,board,mount,*params[5:7])
    first=np.asarray(row['initial_tcp'])
    try:
        tr=Drawer(model,row['opening_m'],first,arm=controller(model,robot,first))
    except ValueError as exc:
        if 'Could not reach a collision-free initial pose' not in str(exc):raise
        result=dict(id=row['name'],source_episode=row['source'],robot=robot,params=params,success=False,reason=str(exc))
        write(dest,result);return result
    _,phase,*_=recorded_phase(scene,DRAWER/'actions'/row['source']/'actions_marker_ours.npz')
    path,grasps=local_path(scene,row['opening_m'],phase,initial=transform(np.linalg.inv(cabinet),first[:3,3]))
    # Correct only fingertip placement relative to the rounded knob, preserving the measured push phase.
    bias=np.r_[depth_shift,side_shift,0.]
    path[:, :3,3]+=bias
    path[:, :3,:3]=path[:, :3,:3]@Rotation.from_euler('y',roll,degrees=True).as_matrix()
    path=cabinet@path;path[0]=first
    if grip_mode==1:grasps[:]=0
    if grip_mode==2:grasps[15:]=1
    score=tr.run(path,grasps);warnings=int(tr.data.warning.number.sum())
    dest.parent.mkdir(parents=True,exist_ok=True);trace=dest.with_suffix('.npz');tr.trace(trace)
    result=dict(id=row['name'],source_episode=row['source'],robot=robot,params=params,**score,numerical_warnings=warnings,trace_sha256=sha(trace),
                reset_q=tr.arm.reset_q.tolist(),ik_misses=tr.arm.ik_misses,ik_calls=tr.arm.ik_calls)
    if warnings:result['success']=False
    write(dest,result);return result

def run(stage):
    bank=read(DSET/'placements.json'); root=OUT/'replay/drawer';train=[r for r in bank['train_and_val'] if r['partition']=='train']
    if not train:raise ValueError('No original drawer training placements')
    if stage=='pilot':
        selected=[train[k] for k in np.linspace(0,len(train)-1,4).astype(int)]
        candidates=[(0.,0.,0.,0.),(0.,.015,0.,0.),(-.06,.015,0.,0.),(.05,.015,0.,0.),(0.,.026,0.,0.),(0.,.015,25.,0.),(0.,.015,-25.,0.),(0.,.009,0.,.012)]
        candidates.extend([(0.,.030,0.,0.,1),(0.,.040,0.,0.,1),(0.,.028,0.,.025,1),(0.,.028,0.,-.025,1),(.06,.028,0.,0.,1),(0.,.036,0.,0.,2),(0.,.030,0.,0.,0),(-.06,.030,0.,0.,1)])
        jobs=[(arm,r,param,root/'pilot'/str(i)) for arm in ARMS for i,param in enumerate(candidates) for r in selected]
    else:
        sel=read(root/'calibration.json');rows=bank['test'] if stage=='test' else bank['train_and_val']
        jobs=[(arm,r,sel[arm],root/stage) for arm in ARMS for r in rows]
    records=[]
    with ProcessPoolExecutor(18) as pool:
        for f in as_completed([pool.submit(replay_one,j) for j in jobs]):
            records.append(f.result())
            if len(records)%30==0:print(stage,len(records),flush=True)
    if stage=='pilot':
        cal={}
        for arm in ARMS:
            scores=[sum(r['success'] for r in records if r['robot']==arm and tuple(r['params'])==par) for par in candidates]
            cal[arm]=candidates[int(np.argmax(scores))];print(arm,scores,cal[arm],flush=True)
        write(root/'pilot_results.json',records);write(root/'calibration.json',cal)
    else:
        sums={a:sum(r['success'] for r in records if r['robot']==a) for a in ARMS}
        write(root/(stage+'.json'),dict(successes=sums,trials_per_robot=len(rows),passed=min(sums.values())>=.85*len(rows),records=records,placements_sha256=sha(DSET/'placements.json')))
        print(sums)
if __name__=='__main__':run(sys.argv[1])
