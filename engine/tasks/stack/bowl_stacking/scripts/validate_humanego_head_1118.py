#!/usr/bin/env python3
"""Check real HEAD-left tensors and both coordinate targets against 1118 source arrays."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from humanego_head_1118_data import Head1118Dataset, official, reference_transform
from new_skill_1118_remote_runtime import read, write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args();config=json.loads(args.config.read_text());prepared=Path(config['prepared'])
    names=config['episodes'][:2] if args.pilot else config['episodes']
    reports=[]
    for name in names:
        directory=prepared/'sessions'/name
        receipt=json.loads((directory/'receipt.json').read_text())
        actions=read(Path(config['processed'])/'data/head/ours'/name/'actions_marker_ours.npz')
        source=read(Path(config['processed'])/'data/head/ours'/name/'rgbd.npz')
        checks=0
        for variant in ['head_marker_ICT','head_obj_ICT']:
            dataset=Head1118Dataset(sessions=[official.MPSSessions(str(directory))],image_size=(240,320),
                pred_horizon=50,single_hand=True,single_hand_side='left',enable_augmentation=False,
                frame_mode='anchor_frame' if variant=='head_marker_ICT' else 'camera_frame',
                use_pcd_features=False,use_aux_obj_dynamics=False,use_aux_visual_foresight=False,
                use_aux_temporal_contrastive=False,use_legacy_image_loading=True)
            assert len(dataset)==receipt['complete_50_step_windows'] and len(dataset)>0
            for sample in sorted(set([0,len(dataset)//2,len(dataset)-1])):
                value=dataset[sample];row=int(Path(dataset.samples[sample]).parent.name)
                ref=reference_transform(source['T_marker_camera'][row,0],variant)
                expected=ref@actions['T_marker_grasp'][row+1:row+51]
                np.testing.assert_allclose(value['y_action'][:,:3],expected[:,:3,3],atol=1e-6)
                np.testing.assert_allclose(value['y_action'][:,3:9],expected[:,:3,:2].reshape(50,6),atol=1e-6)
                np.testing.assert_array_equal(value['y_action'][:,9],actions['grasp_state'][row+1:row+51])
                current=ref@actions['T_marker_grasp'][row]
                np.testing.assert_allclose(value['x_ict'][0,1:4],current[:3,3],atol=1e-6)
                np.testing.assert_allclose(value['x_ict'][0,4:10],current[:3,:2].reshape(6),atol=1e-6)
                rgb=cv2.resize(source['rgb'][row,0],(320,240),interpolation=cv2.INTER_LINEAR)
                np.testing.assert_allclose(value['x_rgb'],rgb.transpose(2,0,1).astype('f4')/255.,atol=1e-7)
                assert value['x_rgb'].shape==(3,240,320) and value['x_pcd'].numel()==1
                assert actions['action_valid'][row:row+51].all()
                assert (np.diff(actions['frame_index'][row:row+51])==1).all()
                checks+=1
        reports.append(dict(episode=name,frames=receipt['frames'],valid_windows=receipt['complete_50_step_windows'],
                            checked_source_tensor_samples=checks))
    if not args.pilot:
        split=json.loads((prepared/'split.json').read_text())
        assert len(split['train'])==49 and len(split['validation'])==1
        assert not set(split['train'])&set(split['validation'])
        assert sorted(sum(split.values(),[]))==sorted(names)
    report=dict(status='passed',recordings=len(names),source_tensor_samples=sum(r['checked_source_tensor_samples'] for r in reports),
        input_rgb='HEAD left only',policy_right=False,policy_depth=False,policy_pointcloud=False,
        marker_and_current_camera_full_se3_targets_checked=True,binary_grasp_exact=True,
        no_invalid_future_filling=True,episodes=reports)
    path=Path(config['output'])/('dataset_pilot_validation.json' if args.pilot else 'dataset_validation.json')
    write(path,report);print(json.dumps({k:v for k,v in report.items() if k!='episodes'}),flush=True)


if __name__=='__main__':main()
