"""Train and evaluate the drawer policies against the same native resets and physical endpoint."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
from pathlib import Path
import sys
import cv2,h5py,mujoco,numpy as np
from scipy.optimize import linear_sum_assignment
from settings import *
from drawer_native import DSET,DRAWER,model_for
from observations import Sensors,front_patch,paint,grip_pose,FRONT_FIRST_RGBD
from pose_source import front_first,SOURCE_IDS
from prepare_embodiment_camera import target_windows
from prepare_training import CONFIG_SEED,object_local_points

DATASET=base('drawer','four')
def model_for_row(row,robot):
    scene=read(DRAWER/'measurements'/(row['source']+'.json'))
    params=read(OUT/'replay/drawer/calibration.json')[robot]
    model=model_for(scene,row['source'],robot,np.asarray(row['cabinet']),np.eye(4),params[0],*params[5:7])
    return model,scene
def sample(job):
    row,robot,dim=job
    name=row['name'];dest=DATASET/'marker'/(name+'.h5')
    if dest.exists():
        with h5py.File(dest) as f:return name,len(f['frames'])
    cv2.setNumThreads(1)
    proof=OUT/'replay/drawer/train'/robot/(name+'.json');tr=proof.with_suffix('.npz')
    rec=read(proof);assert rec['success'] and sha(tr)==rec['trace_sha256']
    model,scene=model_for_row(row,robot)
    data=mujoco.MjData(model);sensor=Sensors(scene,model,dim)
    stats=tuple(np.asarray(read(META)['dataset_stats']['pos'][k],'f4') for k in ('mean','std'))
    with np.load(tr) as npz:states=npz['qpos'];cmd=npz['commands']
    frames=np.arange(0,len(cmd),3);act,done=target_windows(cmd,frames,np.eye(4),stats,50)
    patch=front_patch(sensor,np.random.default_rng([CONFIG_SEED,sum(map(ord,name))]))
    arr={k:[] for k in ('rgb','ict','mask','uv','visibility','object_valid','pose_source','view_valid')}
    try:
        for i in frames:
            data.qpos[:]=states[i];mujoco.mj_forward(model,data)
            hand=grip_pose(data);g=int(cmd[i-1,-1]) if i else 0
            front,z0=sensor.capture(data,0,True);side,z1=sensor.capture(data,1,True)
            first=sensor.visible_rgbd(front,z0,0);second=sensor.visible_rgbd(side,z1,1)
            obscured=sensor.visible_rgbd(paint(front,patch),paint(z0,patch),0)
            single=sensor.objects(front,None,0)
            arr['rgb'].append((sensor.clean(front,0,hand,g),sensor.clean(side,1,hand,g)))
            block=[[] for _ in range(7)]
            for mode,(v0,v1) in enumerate(((single,(None,None)),(first,second),(obscured,second),((None,None),second))):
                objects,src=front_first(v0,v1)
                st,mask,u,valid=sensor.tokens(hand,g,objects,stats,(0,1) if mode else (0,))
                arm_token(st,mask,robot)
                uv=np.full((2,2),np.nan,'f4');uv[:len(u)]=u
                if mode==3:uv[0]=np.nan
                seen=np.array([[obj is not None for obj in v] for v in (v0,v1)])
                for a,v in zip(block,(st,mask,uv,seen[:,1],valid,[SOURCE_IDS[k] for k in src],seen)):a.append(v)
            for key,val in zip(list(arr)[1:],block):arr[key].append(val)
        with h5py.File(dest.with_suffix('.partial'),'w') as f:
            f.attrs.update(episode=name,source_episode=row['source'],robot=robot,trace_sha256=rec['trace_sha256'],pose_source_rule=FRONT_FIRST_RGBD)
            for k,v in dict(**arr,qpos=states,commands=cmd,frames=frames,front_patch=np.tile(np.asarray(patch,'i4'),(len(frames),1)),
                            board_true=np.eye(4),board_est=np.eye(4),front_camera=sensor.cameras[0],y_action=act,y_done=done).items():
                f.create_dataset(k,data=np.asarray(v),compression='lzf' if k=='rgb' else None)
        dest.with_suffix('.partial').replace(dest)
    finally:sensor.close()
    return name,len(frames)
def prepare():
    verify=read(OUT/'replay/drawer/train.json');assert verify['passed']
    by={(r['id'],r['robot']):r for r in verify['records']}
    bank=read(DSET/'placements.json'); jobs=[];splits={}
    for role in ('train','validation'):
        rows=[r for r in bank['train_and_val'] if r['partition']==role]
        assert len(rows)%4==0 and len(rows)>0
        arms=ARMS*(len(rows)//4)
        costs=np.array([[int(not by[r['name'],a]['success'])*1000+((i-j)%len(rows)) for j,a in enumerate(arms)] for i,r in enumerate(rows)])
        indices,slots=linear_sum_assignment(costs)
        assert np.all(costs[indices,slots]<1000),'Missing balanced native replay for a training layout'
        jobs.extend((rows[i],arms[j],bank['dimensions']) for i,j in zip(indices,slots,strict=True))
        splits[role]=[r['name'] for r in rows]
    (DATASET/'marker').mkdir(parents=True,exist_ok=True)
    counts={}
    with ProcessPoolExecutor(8) as pool:
        for f in as_completed([pool.submit(sample,j) for j in jobs]):
            name,n=f.result();counts[name]=n
    manifest=read(DSET/'marker/manifest.json')
    manifest.update(counts=counts,splits=splits,robots=list(ARMS),arm_conditioning='native_arm_one_hot_v1',
                    dual_rgbd_pose=FRONT_FIRST_RGBD,placements_sha256=sha(DSET/'placements.json'),
                    assigned_robots={r['name']:a for r,a,_ in jobs},physical_replays_sha256=sha(OUT/'replay/drawer/train.json'))
    write(DATASET/'marker/manifest.json',manifest)

def human_camera(config,name,source):
    from prepare_paired_humanego import DrawerCamera
    from preprocess.VisualKpts import VisualKptsEngine
    bank=read(DSET/'placements.json');row=next(r for r in bank['train_and_val'] if r['name']==name)
    c=object.__new__(DrawerCamera);c.model,scene=model_for_row(row,source.attrs['robot']);c.data=mujoco.MjData(c.model)
    c.cabinet=np.asarray(row['cabinet']);c.sensor=Sensors(scene,c.model,bank['dimensions'])
    c.visual=VisualKptsEngine(str(Path(config['upstream'])/'cfg/preprocess/base/VisualKpts.yaml'))
    c.local=object_local_points(bank['dimensions']);c.front=c.sensor.cameras[0];c.camera=np.linalg.inv(c.front)
    c.intrinsic=c.sensor.k[0];c.near=.16
    return c

def evaluate_cell(a):
    import evaluate as ev
    from conditions import training_knob_center
    bank=read(DSET/'placements.json');a.dims=np.array(bank['dimensions']);a.native_arm=a.robot;a.native_training=a.setting=='four'
    a.native_parameters=read(OUT/'replay/drawer/calibration.json')[a.robot]
    a.data=DSET if a.setting=='free' else DATASET;a.run=DRAWER;a.upstream=CODE.parent/'humanego_paper_repro_20261130/upstream'
    a.method={'marker_single':'single','ours':'dual','humanego':'humanego'}[a.method]
    if a.method=='humanego':a.humanego_init_frames=10
    if a.condition in ('fixed_screen','fixed_black'):a.occluder_center=training_knob_center(bank,DRAWER/'measurements')
    if a.method=='humanego':policy,hz,period=ev.HumanPolicy(a),ev.PAPER_HZ,1
    else:policy,hz,period=ev.MarkerPolicy(a),ev.FPS,ev.REPLAN
    from eval_graph import attach
    attach(policy.policy.model if a.method=='humanego' else policy.model)
    cases=bank['test'][a.first:a.stop];results=[]
    for start in range(0,len(cases),8):
        active=[];record={}
        try:
            for row in cases[start:start+8]:
                measured=read(DRAWER/'measurements'/(row['source']+'.json'))
                try:s=ev.Reset(row,measured,a)
                except ValueError as exc:
                    if 'Could not reach a collision-free initial pose' not in str(exc):raise
                    record[row['name']]=dict(**row,success=False,reset_failure=str(exc));continue
                active.append(s)
                if a.method=='humanego':policy.initialize(s)
            for frame in range(0,ev.LIMIT_S*hz,period):
                todo=[x for x in active if not x.complete()]
                if todo:policy.step(todo,min(period,ev.LIMIT_S*hz-frame))
            for state in active:record[state.name]=state.record()
        finally:
            for s in active:s.sensors.close()
        for row in cases[start:start+8]:results.append(record[row['name']])
        write(a.out/'progress.json',dict(completed=len(results),successes=sum(r['success'] for r in results)))
    write(a.out/'trials.json',results)
    write(a.out/'summary.json',dict(trials=len(results),successes=sum(r['success'] for r in results),placements_sha256=sha(DSET/'placements.json'),
                                    humanego_init_frames=getattr(a,'humanego_init_frames',None),
                                    checkpoint_sha256=sha(a.checkpoint),robot=a.robot,setting=a.setting))
if __name__=='__main__':prepare()
