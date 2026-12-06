"""One reproducible native evaluation cell from the matched checkpoint and frozen bank."""
import argparse,os,sys
from pathlib import Path
from types import SimpleNamespace,MethodType
import cv2,numpy as np,torch
from settings import *
from eval_graph import attach

def weight(task,setting,method):
    src=OUT/task/setting
    if task=='drawer' and setting=='free':
        src=PRIOR/'drawer/run'
        return src/('training_humanego/latest.pt' if method=='humanego' else 'training_marker/policy.pt')
    return src/('paper/latest.pt' if method=='humanego' else 'marker/policy.pt')

def red(a):
    from setting49 import RED_BANK,RED_NEW,RED_OLD,RED_DATA,RED_OUT,MENAGERIE
    # Preload the official native geometry before loading the paper's Python namespace.
    import embodiment_scene
    import native_red
    from paired_red_engine import run
    a.placements=RED_BANK;a.old=RED_OLD;a.new=RED_NEW
    a.geometry=RED_OUT/'native_four_20261201/control/geometry.json';a.models=RED_DATA/'native_four_20261201/models'
    a.native_manifest=base('red',a.setting)/'marker/manifest.json'
    a.manifest=RED_DATA/'replays_scale_matched/manifest.json'
    a.menagerie=MENAGERIE;a.calibration=CAL;a.reference_scene=SCENE/'reconstruction.json'
    a.layout='fix_right' if a.method=='ours' else 'fix';a.disable_right_depth=False;a.preflight=False
    a.trial_start=a.first;a.trial_stop=a.stop
    run(a)

def lemon_observe(self,trial,mean,std):
    from eval_fixed_dual import continuous_axis
    from priority_sensors import depth_image
    from lemon_data import lemon_measure
    from camera_rig import screen_patch
    from replay_dataset import SIZE
    self.scene.data=trial.data
    hand=self.hand_pose(trial.data);cameras=self.camera_poses(hand)
    (front,_),images=self.capture(hand,trial.grasp,(0,1),trial.texture,screen=self.screen)
    self.scene.renderer.update_scene(trial.data,camera='head');z0=depth_image(self.scene.renderer)
    if self.screen:
        (x0,y0,x1,y1),_=screen_patch(self.screen,cameras[0],self.all_k[0],SIZE[::-1])
        z0[y0:y1,x0:x1]=np.nan
    right=self.right_rgb(trial.texture,native=True);z1=depth_image(self.right_renderer)
    chosen,valid,src,seen=lemon_measure(self,front,right,z0,z1)
    objects=np.repeat(np.eye(4)[None],2,axis=0)
    for i,obj in enumerate(chosen):
        if obj is not None:objects[i]=obj
    if valid[1]:
        selected=continuous_axis(objects[1,:3,:3],getattr(trial,'lemon_axis',trial.world_from_board[:3,1]))
        objects[1,:3,:3]=selected;trial.lemon_axis=selected[:,0].copy()
    ict,mask,uv=self.tokens(trial.board_from_world,hand,trial.grasp,objects,valid,cameras,'fix_right',mean,std)
    error=float(1000*np.linalg.norm(objects[1,:3,3]-trial.fruit.qpos[:3])) if valid[1] else None
    trial.obs_log.append(dict(frame=trial.frames,ring_valid=bool(valid[0]),lemon_valid=bool(valid[1]),
                              right_depth_valid=bool(seen[1,1]),lemon_error_mm=error,source_ids=src.tolist(),view_valid=seen.tolist()))
    return images,ict,mask,uv

def lemon(a):
    from setting49 import MENAGERIE
    from native_lemon49 import apply_native_grip
    from eval_embodiment import make_env
    from eval_camera_mix import SOLVER_BATCH,FixedBatchVelocity,evaluate_cell
    from two_view_policy import TwoHeadMarkerICT
    positions=np.asarray(read(BANK_LEMON)['positions_m'])
    reset_file=DATA/'lemon/frozen_resets'/(a.robot+'.json')
    reset=read(reset_file)
    assert reset['placements_sha256']==sha(BANK_LEMON)
    reference=np.asarray([reset['initial_tcp']])
    mode='humanego' if a.method=='humanego' else 'dual_axis' if a.method=='ours' else 'single_axis'
    env=make_env(SCENE,CAL,MENAGERIE,a.robot,None,mode)
    try:
        env.controller.reference=();env.controller.reset_q=np.asarray(reset['arm_joints']);apply_native_grip(env,a.robot)
        if a.method=='humanego':
            import preprocess
            preprocess.__path__.append(str(CODE.parent/'repo/preprocess'))
            import eval_humanego_paper as paper
            a.first_trial=a.first;a.trials=a.stop;a.young_pa=None
            policy=paper.ICTPolicy({'ckpt':str(a.checkpoint),'num_inference_steps':20},device='cuda')
            attach(policy.model);paper.evaluate(a,policy,env,reference)
        else:
            saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
            manifest=base('lemon',a.setting)/'marker/manifest.json'
            assert saved['epoch']==48 and saved['experiment']['data_manifest_sha256']==sha(manifest)
            cfg=SimpleNamespace(**saved['cfg']);network=TwoHeadMarkerICT(cfg).to(cfg.device).eval();network.load_state_dict(saved['model'])
            env.arm_conditioning=a.setting=='four'
            original=env.tokens
            def tokens(*values):
                st,m,u=original(*values);arm_token(st,m,a.robot if env.arm_conditioning else 'free_gripper');return st,m,u
            env.tokens=tokens
            if a.method=='ours':env.observe=MethodType(lemon_observe,env)
            wrapper=FixedBatchVelocity(network).eval();attach(wrapper)
            result=evaluate_cell(env,wrapper,cfg,saved['stats'],reference[0],positions[a.first:a.stop],
                                 'fix_right' if a.method=='ours' else 'fix',a.condition,a.out,SOLVER_BATCH,first_trial=a.first)
        rows=read(a.out/'trials.json')
        for idx,r in enumerate(rows,a.first):np.testing.assert_array_equal(r['initial_xy_m'],positions[idx])
        result=read(a.out/'summary.json');result.update(placements_sha256=sha(BANK_LEMON),checkpoint_sha256=sha(a.checkpoint),
                                                      initial_configuration_sha256=sha(reset_file))
        if 'successes' not in result:result['successes']=sum(r['success'] for r in rows)
        write(a.out/'summary.json',result)
    finally:env.close()

def stack(a):
    import evaluate_native_stack as ev
    from stack_data import BANK,RUN
    a.method='single_fix' if a.method=='marker_single' else a.method
    a.bank=BANK;a.calibration=CAL;a.reference_scene=SCENE/'reconstruction.json';a.native_training=True
    # A method-specific adapter keeps the original native evaluator's path conventions.
    root=OUT/'stack/four/adapters'/a.method
    root.mkdir(parents=True,exist_ok=True)
    for name,target in [('replay',RUN/'replay'),('ours_input',base('stack','four')/'marker'),('ours_training',OUT/'stack/four/marker'),('humanego_training',OUT/'stack/four/paper')]:
        try:(root/name).symlink_to(target,target_is_directory=True)
        except FileExistsError:assert (root/name).resolve()==target.resolve()
    write(root/'evaluation/comparison.json',dict(weights_sha256={a.method:sha(a.checkpoint)},epochs={'humanego':48}))
    a.source=root
    bank=read(BANK);model=ev.policy_for(a);attach(model.policy.model if a.method=='humanego' else model.policy)
    ev.evaluate(a,bank,bank['placements'][a.first:a.stop],model)

def main():
    p=argparse.ArgumentParser()
    for key in ('task','setting','robot','method','condition'):p.add_argument(key)
    p.add_argument('--first',type=int,default=0);p.add_argument('--stop',type=int,default=100);p.add_argument('--pilot',action='store_true')
    p.add_argument('--repeat-drawer-init',action='store_true')
    a=p.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_float32_matmul_precision('highest' if a.method=='humanego' else 'high')
    torch.manual_seed(0)
    if a.method=='humanego':
        import preprocess
        preprocess.__path__.append(str(CODE.parent/'repo/preprocess'))
    task,setting,method=a.task,a.setting,a.method
    a.checkpoint=weight(task,setting,method)
    a.out=OUT/('graph_eager_check' if a.pilot and os.getenv('HUMANEGO_GRAPH_CONTROL')=='1' else ('pilots' if a.pilot else 'evaluation'))/task/setting/a.robot/method/a.condition/f'{a.first:03}-{a.stop:03}'
    if a.repeat_drawer_init:
        assert task=='drawer' and method=='humanego' and not a.pilot
        a.out=OUT/'drawer_reset10'/task/setting/a.robot/method/a.condition/f'{a.first:03}-{a.stop:03}'
    a.out.mkdir(parents=True,exist_ok=True)
    if task=='drawer':
        from native_drawer_data import evaluate_cell
        evaluate_cell(a)
    else:
        {'red':red,'lemon':lemon,'stack':stack}[task](a)
    summary=read(a.out/'summary.json')
    assert summary['trials']==a.stop-a.first
    write(a.out/'receipt.json',dict(task=task,setting=setting,method=method,robot=a.robot,condition=a.condition,first=a.first,stop=a.stop,
                                    trials=summary['trials'],successes=summary['successes'],checkpoint_sha256=sha(a.checkpoint),
                                    summary_sha256=sha(a.out/'summary.json'),source_sha256=sha(Path(__file__))))
if __name__=='__main__':main()
