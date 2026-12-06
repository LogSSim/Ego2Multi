"""Evaluate only the geometrically changed starts, with the original matched policies and noise seeds."""
import argparse
from functools import partial
from types import SimpleNamespace
import cv2
import torch
from settings import ARMS,CAL,CONDITIONS,OUT,PRIOR,SCENE,read,write,sha
from eval_graph import attach
from training_region_stack import BANK,BOX,SOURCE
from diagnose_lemon_stack import mixed_stack_observe

def run(setting,view,robot,condition):
    import evaluate_stack_flow as flow
    import evaluate_native_stack as ev
    from dual_rgbd import observe,PROTOCOL
    original_single=flow.observe
    dual=view in ('ours','two_rgb_pose')
    method='humanego' if view=='humanego' else 'ours' if dual else 'single_fix'
    root=SOURCE if setting=='free' else OUT/'stack/four/adapters'/method
    group=BOX/'replacements'/setting/robot/view/condition
    args=SimpleNamespace(robot=robot,method=method,condition=condition,source=root,bank=BANK,calibration=CAL,
                         reference_scene=SCENE/'reconstruction.json',native_training=setting=='four',out=group)
    cfg=read(BANK);rows=[cfg['placements'][i] for i in cfg['changed_indices']]
    assert read(BOX/'reference.json')['passed'] and len(rows)==33
    model=ev.policy_for(args)
    if view in ('two_rgb_pose','one_rgbd_pose'):
        assert setting=='four'
        model.module.observe=partial(mixed_stack_observe,original_single,partial(observe,protocol=PROTOCOL),dual)
    attach(model.policy.model if method=='humanego' else model.policy)
    ev.evaluate(args,cfg,rows,model)
    result=read(group/'trials.json')
    assert [r['episode'] for r in result]==[r['id'] for r in rows]
    write(group/'diagnostic.json',dict(setting=setting,view=view,robot=robot,condition=condition,count=len(rows),
          successes=sum(r['success'] for r in result),placements_sha256=sha(BANK),checkpoint_sha256=sha(model.checkpoint)))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('setting',choices=['free','four']);parser.add_argument('view')
    parser.add_argument('robot',choices=ARMS);parser.add_argument('condition',choices=CONDITIONS);a=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2);torch.set_float32_matmul_precision('highest' if a.view=='humanego' else 'high');torch.manual_seed(0)
    run(a.setting,a.view,a.robot,a.condition)

