"""Matched diagnostic rollouts for the rigid-lemon transfer and the two Stack Blocks input factors."""
import argparse
from functools import partial
from types import MethodType, SimpleNamespace

import cv2
import numpy as np
import torch

from settings import ARMS, BANK_LEMON, CAL, CONDITIONS, DATA, OUT, SCENE, arm_token, base, read, sha, write
from eval_graph import attach


DIAG = OUT / 'lemon_stack_diagnosis_20261203'


def run_free_lemon(condition, method):
    from eval_camera_mix import FixedBatchVelocity, SOLVER_BATCH, evaluate_cell
    from eval_pair import lemon_observe, weight
    from lemon_data import rig_for
    from two_view_policy import TwoHeadMarkerICT

    out = DIAG/'lemon_free_execution'/method/condition
    checkpoint = weight('lemon','free',method)
    network_data = torch.load(checkpoint,map_location='cpu',weights_only=True)
    assert network_data['epoch']==48 and network_data['experiment']['data_manifest_sha256']==sha(base('lemon','free')/'marker/manifest.json')
    cfg=SimpleNamespace(**network_data['cfg'])
    model=TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    model.load_state_dict(network_data['model'])
    wrapped=FixedBatchVelocity(model).eval()
    attach(wrapped)
    poses=np.array(read(BANK_LEMON)['positions_m'])
    homes=[read(DATA/'lemon/frozen_resets'/(a+'.json'))['initial_tcp'] for a in ARMS]
    for home in homes[1:]:np.testing.assert_array_equal(homes[0],home)
    env=rig_for('free_gripper')
    try:
        layout='fix_right' if method=='ours' else 'fix'
        env.options=SimpleNamespace(rgb_views=layout,pose_views=layout,pose_screen='match',align_axis=True)
        env.pick_offset=None
        make_tokens=env.tokens
        def tokens(*args):
            state,mask,uv=make_tokens(*args)
            arm_token(state,mask,'free_gripper')
            return state,mask,uv
        env.tokens=tokens
        if method=='ours':env.observe=MethodType(lemon_observe,env)
        r=evaluate_cell(env,wrapped,cfg,network_data['stats'],np.asarray(homes[0]),poses,layout,condition,out,SOLVER_BATCH)
    finally:env.close()
    assert r['trials']==100
    rows=read(out/'trials.json')
    np.testing.assert_array_equal([x['initial_xy_m'] for x in rows],poses)
    write(out/'diagnostic.json',dict(task='lemon',variant=method,execution='free_gripper',condition=condition,trials=100,
          successes=r['successes'],placements_sha256=sha(BANK_LEMON),checkpoint_sha256=sha(checkpoint)))


def mixed_stack_observe(single_observe,dual_observe,dual_images,env,trial,stats,dual,depth):
    from red_observations import hand_state
    assert dual==dual_images
    views=(0,1) if dual_images else (0,)
    previous=env.tokens
    def choose_layout(hand,grasp,poses,valid,world_to_board,stats,original_views):
        return previous(hand,grasp,poses,valid,world_to_board,stats,views)
    env.tokens=choose_layout
    try:
        if dual_images:
            front,st,mask,uv=single_observe(env,trial,stats,False,False)
            side,_,hand_mask=env.view(env.right,'side',True)
            state=hand_state(env.hand_pose(trial.data),trial.grasp)
            images=np.stack((front[0],env.clean(side,hand_mask,1,state)))
        else:
            images,st,mask,uv=dual_observe(env,trial,stats,True,True)
            images=images[:1]
    finally:
        env.tokens=previous
    return images,st,mask,uv


def run_stack(robot,condition,variant,limit):
    import evaluate_stack_flow as flow
    import evaluate_native_stack as ev
    from dual_rgbd import observe,PROTOCOL
    from stack_data import BANK
    from eval_pair import weight

    original_single=flow.observe
    dual_images=variant in ('two_rgb_pose','official_dual')
    m='ours' if dual_images else 'single_fix'
    root=OUT/'stack/four/adapters'/m
    out=DIAG/'stack_inputs'/variant/robot/condition
    args=SimpleNamespace(robot=robot,method=m,condition=condition,source=root,bank=BANK,calibration=CAL,
                         reference_scene=SCENE/'reconstruction.json',native_training=True,out=out)
    model=ev.policy_for(args)
    if variant in ('two_rgb_pose','one_rgbd_pose'):
        model.module.observe=partial(mixed_stack_observe,original_single,partial(observe,protocol=PROTOCOL),dual_images)
    attach(model.policy)
    bank=read(BANK)
    ev.evaluate(args,bank,bank['placements'][:limit],model)
    rows=read(out/'trials.json')
    assert [r['episode'] for r in rows]==[c['id'] for c in bank['placements'][:limit]]
    if variant.startswith('official_'):
        source=OUT/'evaluation/stack/four'/robot/('ours' if dual_images else 'marker_single')/condition/'000-100'
        prior=read(source/'trials.json')
        for old,new in zip(prior[:limit],rows,strict=True):
            assert (old['success'],old['episode'])==(new['success'],new['episode'])
            trace=new['episode']+'.npz'
            with np.load(out/trace) as a,np.load(source/trace) as b:
                for k in ('commands','qpos'):np.testing.assert_array_equal(a[k],b[k])
    write(out/'diagnostic.json',dict(task='stack',variant=variant,robot=robot,condition=condition,trials=limit,
          successes=sum(x['success'] for x in rows),placements_sha256=sha(BANK),checkpoint_sha256=sha(weight('stack','four','ours'))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('stack','lemon'))
    p.add_argument('variant')
    p.add_argument('condition',choices=CONDITIONS)
    p.add_argument('robot',nargs='?',default='free_gripper')
    p.add_argument('--limit',type=int,default=100)
    a=p.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.manual_seed(0);torch.set_float32_matmul_precision('high')
    if a.task=='lemon':run_free_lemon(a.condition,a.variant)
    else:run_stack(a.robot,a.condition,a.variant,a.limit)

