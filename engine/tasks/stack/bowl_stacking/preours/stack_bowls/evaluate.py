"""Paired MuJoCo closed-loop stack success under the lemon experiment conditions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from geometry import ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'preprocess')]
from new_skill_1118_remote_runtime import read,sha,write
from ict_6d_policy import make_policy
from utils.utils_math import rot6d_to_R_batch

from bowls import UPPER
from simulation import BowlRig,BowlTrial,screen_box
from camera_rig import LAYOUTS,REPLAN,SCREEN_PATCHES,MARKER_XY_M,MARKER_YAW_DEG,moved_board
from rgb_geometry import camera_frame_inputs
from camera_pose_tokens import add_camera_tokens
from eval_rollout import FPS,write_preview
from eval_camera_mix import FixedBatchVelocity
from hybrid_model import HybridMarkerICT
from hybrid_views import model_images

SPAWN_SEED=251125
BOARD_SEED=5261126
TRIAL_SECONDS=14
SOLVER_BATCH=8
EMBODIMENTS=('xarm7','aloha2','panda','ur5e')
LEMON_CONTACT_CODE=Path('/opt/ego2multi/workspace/code/HumanEgo/embodiment_contact_v2_20261130/preours/two_head_marker_ict')


def load_policy(path, profile):
    saved=torch.load(path,map_location='cpu',weights_only=False)
    cfg=SimpleNamespace(**saved['cfg'])
    cfg.device='cuda'
    if profile in ('head_marker','head_obj'):
        model=make_policy(dict(horizon=cfg.pred_horizon,max_ict=cfg.max_ict,image_size=cfg.image_size))
    elif profile in ('ours_rgb','ours_rgbd'):
        model=HybridMarkerICT(cfg)
    else:
        from two_view_policy import TwoHeadMarkerICT
        model=TwoHeadMarkerICT(cfg)
    model.load_state_dict(saved['model'],strict=True)
    return FixedBatchVelocity(model.cuda().eval()).eval(),cfg,saved['stats']


@torch.inference_mode()
def predict(model,cfg,stats,env,trials,profile,pose_tokens,screen):
    depth=profile=='ours_rgbd'
    single=profile in ('head_marker','head_obj')
    camera_action=profile=='head_obj'
    mean,std=(np.asarray(stats['pos'][key],'f4') for key in ('mean','std'))
    images,z,ict,mask,uv,action_world=[],[],[],[],[],[]
    for trial in trials:
        rgb,depths,hand,cams,objects,valid=env.state(trial,depth=depth)
        if camera_action:
            rgb,tokens,present,anchors=camera_frame_inputs(rgb[0],cams[0],env.all_k[0],hand,trial.grasp,objects,valid,mean,std)
            transform=cams[0]
        else:
            transform=trial.world_from_board
            tokens,present,anchors=env.tokens(trial.board_from_world,hand,trial.grasp,objects,valid,cams,
                                              env.layout,mean,std)
            if pose_tokens:
                selected=cams[list(LAYOUTS[env.layout])]
                tokens,present=add_camera_tokens(tokens,present,trial.board_from_world@selected)
        ict.append(tokens)
        mask.append(present)
        uv.append(anchors)
        images.append(rgb)
        if depth:
            z.append(depths)
        action_world.append(transform)
    rgb=torch.from_numpy(np.stack(images)).cuda()
    depths=torch.from_numpy(np.stack(z).view('i2')).cuda() if depth else None
    pixels=model_images(rgb,depths,cfg.image_size)
    if screen=='fixed_black' and env.image_screen and 0 in LAYOUTS[env.layout]:
        x0,y0,x1,y1=screen_box(env.cameras[0],env.all_k[0],env.screen_center,screen)[0]
        ih,iw=cfg.image_size
        x0,x1=(x0*iw+319)//320,(x1*iw+319)//320
        y0,y1=(y0*ih+179)//180,(y1*ih+179)//180
        pixels[:,0,:,y0:y1,x0:x1].zero_()
    ict=torch.from_numpy(np.stack(ict)).cuda()
    mask=torch.from_numpy(np.stack(mask)).cuda()
    uv=torch.from_numpy(np.stack(uv)).cuda()
    data=dict(x_rgb=pixels[:,0] if single else pixels,x_ict=ict,ict_mask=mask,
              anchor_uv=uv[:,0] if single else uv)
    x=torch.from_numpy(np.stack([t.rng.standard_normal((cfg.pred_horizon,10),dtype='f4') for t in trials])).cuda()
    for step in range(cfg.num_inference_steps):
        t=torch.full((len(x),1),step/cfg.num_inference_steps,device='cuda')
        x += model(x_t=x,t=t,**data)['v_pred'].float()/cfg.num_inference_steps
    if not x.isfinite().all():
        raise RuntimeError('Non-finite policy actions in bowl rollout')
    axis=rot6d_to_R_batch(x[...,3:9].reshape(-1,6)).reshape(len(x),cfg.pred_horizon,3,3).cpu().numpy()
    output=x.cpu().numpy()
    xyz=output[...,:3]*(std+1e-8)+mean
    transforms=np.asarray(action_world)
    xyz=np.einsum('bij,btj->bti',transforms[:,:3,:3],xyz)+transforms[:,None,:3,3]
    axis=transforms[:,None,:3,:3]@axis
    return xyz,axis,output[...,9]>=.5


def shift_preclose(xyz,rotation,grasp,trial,offset):
    if trial.first_close is not None or not trial.latest_object_valid[UPPER]:
        return
    close=np.flatnonzero(grasp)
    anchor=close[0] if len(close) else np.argmin(xyz[:,2])
    target=trial.latest_objects[UPPER,:3,3]-rotation[anchor]@offset
    delta=target[:2]-xyz[anchor,:2]
    distance=max(1e-10,np.linalg.norm(delta))
    for row in range(min(REPLAN,len(xyz))):
        factor=min(1.,min(.008*(row+1),.05)/distance)
        xyz[row,:2]+=factor*delta


def evaluate(environment, checkpoint, output, reset, args, offset):
    if (output/'summary.json').is_file():
        return json.loads((output/'summary.json').read_text())
    output.mkdir(parents=True,exist_ok=True)
    model,cfg,stats=load_policy(checkpoint,args.profile)
    env=environment
    env.layout=args.layout
    env.pose_layout=args.pose_layout
    env.ring_consensus=(args.pose_layout or args.layout)=='fix_right'
    env.screen=args.condition if args.condition in SCREEN_PATCHES else False
    env.canonical_axis=not args.raw_axis
    env.pose_screen=args.pose_screen
    env.image_screen=not args.clear_encoder
    env.lower_xy=np.asarray(reset['lower_xy'])
    board_cells={}
    trials=[]
    failures=[]
    fixed=env.table.texture_for(np.eye(4))
    random=np.random.default_rng(SPAWN_SEED)
    placements=random.uniform(*env.bounds,size=(args.trials,2))
    for index,xy in enumerate(placements[args.first_trial:],start=args.first_trial):
        real_board=moved_board(BOARD_SEED,index) if args.condition=='moved' else np.eye(4)
        board_cells[index]=dict(upper_xy=xy,lower_xy=env.lower_xy,marker_true=real_board,marker_est=None,reset_tags=[])
        try:
            trial=BowlTrial(env,index,xy,np.asarray(reset['initial_grasp']),SPAWN_SEED)
        except ValueError as error:
            failures.append(dict(trial=index,error=str(error),success=False,lifted=False,placed_stable=False))
            continue
        trial.texture=env.table.texture_for(real_board) if args.condition=='moved' else fixed
        env.scene.data=trial.data
        trial.world_from_board,tags=env.calibrate(trial.texture)
        trial.board_from_world=None if trial.world_from_board is None else np.linalg.inv(trial.world_from_board)
        board_cells[index].update(marker_est=trial.world_from_board,reset_tags=tags)
        trials.append(trial)
    for step in range(0,TRIAL_SECONDS*FPS,REPLAN):
        live=[t for t in trials if t.board_from_world is not None and not(t.success or t.dropped_off_table)]
        if not live:
            break
        for start in range(0,len(live),SOLVER_BATCH):
            group=live[start:start+SOLVER_BATCH]
            xyz,pose,grasp=predict(model,cfg,stats,env,group,args.profile,args.pose_tokens,env.screen)
            for i,trial in enumerate(group):
                if offset is not None:
                    shift_preclose(xyz[i],pose[i],grasp[i],trial,offset)
                for j in range(min(REPLAN,TRIAL_SECONDS*FPS-step)):
                    trial.advance(env,xyz[i,j],pose[i,j],grasp[i,j])
                    if trial.success or trial.dropped_off_table:
                        break
    rows=[]
    for trial in trials:
        rows.append(dict(trial.report(env),calibrated=trial.board_from_world is not None,observations=trial.obs_log))
        np.savez_compressed(output/f'trace_{trial.id:03}.npz',qpos=trial.pose_trace,commands=trial.actions,fps=FPS)
    rows.extend(failures)
    rows.sort(key=lambda item:item['trial'])
    if trials and args.video:
        write_preview(env,trials,output/'rollouts.mp4')
    write(output/'trials.json',rows)
    write(output/'resets.json',board_cells)
    summary=dict(status='complete',profile=args.profile,layout=args.layout,pose_layout=args.pose_layout or args.layout,
                 condition=args.condition,
                 trials=len(rows),successes=sum(r['success'] for r in rows),lifted=sum(r['lifted'] for r in rows),
                 stable_placements=sum(r['placed_stable'] for r in rows),calibrated=sum(r.get('calibrated',False) for r in rows),
                 checkpoint_sha256=sha(checkpoint),spawn_seed=SPAWN_SEED,marker_seed=BOARD_SEED,
                 marker_translation_per_axis_m=MARKER_XY_M,marker_yaw_deg=MARKER_YAW_DEG,
                 first_trial=args.first_trial,stop_trial=args.trials,fps=FPS,replan=REPLAN,max_seconds=TRIAL_SECONDS,
                 pose_tokens=args.pose_tokens,simulated_test_cameras=True,
                 placement='top bowl supported by bottom bowl for 0.5 s after release',
                 lift='both fingers contacting and height increase >=30 mm for 0.1 s',
                 pose_screen=args.pose_screen,clear_encoder=args.clear_encoder,axis_gauge=env.canonical_axis,
                 grasp_offset_tcp_m=None if offset is None else offset.tolist())
    if args.robot:
        controller=env.controller
        summary.update(embodiment=args.robot,flexible_upper_bowl=env.material,
                       contact_profile=args.contact_profile,impratio=env.model.opt.impratio,
                       gripper_force_range=env.model.actuator_forcerange[controller.gripper].tolist(),
                       simulation_timestep_s=env.dt,ik_calls=controller.ik_calls,
                       ik_misses=controller.ik_misses,joint_rate_limits=controller.rate_limited,
                       reference_ik_misses=controller.reference_ik_score[0] if controller.reset_q is not None else None)
        if args.contact_profile=='lemon_contact_v2':
            summary.update(table_lifts=controller.table_lifts,table_shortened=controller.table_shortened,
                           native_contact_source=str(LEMON_CONTACT_CODE))
    write(output/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for path in ('scene','calibration','checkpoint','reset','out'):
        p.add_argument('--'+path,type=Path,required=True)
    p.add_argument('--profile',choices=('head_marker','head_obj','marker','ours_rgb','ours_rgbd'),required=True)
    p.add_argument('--layout',choices=tuple(LAYOUTS),required=True)
    p.add_argument('--pose-layout',choices=tuple(LAYOUTS))
    p.add_argument('--condition',choices=('fixed','moved',*SCREEN_PATCHES),required=True)
    p.add_argument('--pose-tokens',action='store_true')
    p.add_argument('--raw-axis',action='store_true')
    p.add_argument('--clear-encoder',action='store_true')
    p.add_argument('--pose-screen',choices=('match','clear'),default='match')
    p.add_argument('--xy',type=Path,help='Training-only median bowl-center offset in the gripper frame')
    p.add_argument('--trials',type=int,default=50)
    p.add_argument('--first-trial',type=int,default=0)
    p.add_argument('--video',action='store_true')
    p.add_argument('--robot',choices=EMBODIMENTS)
    p.add_argument('--young-pa',type=float,help='Enable the flexible upper bowl')
    p.add_argument('--contact-profile',choices=('lemon_native','lemon_contact_v2'),default='lemon_native')
    p.add_argument('--reference',type=Path,help='A training-only action trajectory for robot reset IK')
    a=p.parse_args()
    if not 0 <= a.first_trial < a.trials:
        p.error('Invalid paired reset range')
    if a.profile in ('head_marker','head_obj') and a.layout!='fix':
        p.error('Single-camera baseline uses the simulated fixed sensor')
    if a.young_pa is not None and (not a.robot or a.young_pa<=0):
        p.error('Flexible bowls require a native robot and a positive Young modulus')
    if a.contact_profile=='lemon_contact_v2' and not a.robot:
        p.error('The contact-corrected profile requires a native robot')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    reset=json.loads(a.reset.read_text())
    offset=np.array(json.loads(a.xy.read_text())['offset_tcp_m']) if a.xy else None
    if offset is not None and (offset.shape!=(3,) or not np.isfinite(offset).all()):
        p.error('Expected a finite gripper-frame XYZ offset')
    if a.robot:
        corrected=a.contact_profile=='lemon_contact_v2'
        if corrected:
            if not (LEMON_CONTACT_CODE/'embodiment_scene.py').is_file():
                raise FileNotFoundError(LEMON_CONTACT_CODE/'embodiment_scene.py')
            sys.path.insert(0,str(LEMON_CONTACT_CODE))
        from embodied import EmbodiedBowlRig
        env=EmbodiedBowlRig(a.scene,a.calibration,reset['upper_xy_bounds'],a.robot,a.young_pa,
                           contact_corrected=corrected)
        if a.reference:
            reference=read(a.reference)
            valid=reference['T_marker_grasp'][reference['action_valid']]
            env.controller.reference=valid[::REPLAN]
    else:
        env=BowlRig(a.scene,a.calibration,reset['upper_xy_bounds'])
    try:
        print(json.dumps(evaluate(env,a.checkpoint,a.out,reset,a,offset)),flush=True)
    finally:
        env.close()


if __name__=='__main__':
    main()
