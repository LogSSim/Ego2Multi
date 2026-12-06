#!/usr/bin/env python3
"""Audit saved review actions against unchanged normal / pick-only inputs."""
import argparse
import json
from pathlib import Path
import numpy as np

from build_skill_marker_gripper_compare import read, write, sha


def validate(root):
    manifest=json.loads((root/'manifest.json').read_text())
    receipts=[];closure_steps=[]
    for role in ('head','fix'):
        for episode in manifest['episodes']:
            folder=root/'data'/role/episode
            view=json.loads((root/'viewer'/role/episode/'episode.json').read_text())
            for model in ('old','v2','personal'):
                source=(Path(manifest['source'])/'data'/role/'normal'/episode/'actions_marker_smoothed.npz'
                        if model=='old' else Path(manifest[model])/'data'/role/episode/'normal.npz')
                normal=read(source);c=view['reports'][model]['close_row'];n=len(normal['frame_index'])
                candidates={v:read(folder/f'{model}_{v}.npz') for v in ('pick5','pick10','normal_hold','hold')}
                for variant,d in candidates.items():
                    for key in ('frame_index','head_image_timestamp_ns','time_s','grasp_state','grasp_valid'):
                        np.testing.assert_array_equal(d[key],normal[key])
                    np.testing.assert_array_equal(d['action'][:,3:],normal['action'][:,3:])
                    np.testing.assert_array_equal(d['T_marker_grasp'][:,:3,:3],normal['T_marker_grasp'][:,:3,:3])
                    np.testing.assert_array_equal(d['action'][:,:3],d['position_marker_m'])
                    np.testing.assert_array_equal(d['T_marker_grasp'][:,:3,3],d['position_marker_m'])
                    if variant in ('pick5','pick10'):
                        np.testing.assert_array_equal(d['action'][c:],normal['action'][c:])
                        np.testing.assert_array_equal(d['action_valid'][c:],normal['action_valid'][c:])
                        assert not d['action_valid'][d['xyz_unresolved_mask']].any()
                        delta=np.linalg.norm(d['position_marker_m']-normal['position_marker_m'],axis=-1)
                        assert np.nanmax(delta)<=.08+1e-9
                        before=np.arange(n)<c
                        for i in np.flatnonzero(d['xyz_repair_mask']):assert before[i]
                    else:
                        parent=normal if variant=='normal_hold' else candidates['pick5']
                        report=view['reports'][model][variant]
                        np.testing.assert_array_equal(d['action_valid'],parent['action_valid'])
                        if report['status']=='skipped':
                            np.testing.assert_array_equal(d['action'],parent['action'])
                            assert not d['closure_hold_mask'].any()
                        else:
                            end=report['rejoin_row'];anchor=parent['position_marker_m'][c-1]
                            assert parent['action_valid'][c-1:end+1].all()
                            assert (parent['grasp_state'][c:end+1]==1).all()
                            np.testing.assert_array_equal(d['action'][:c],parent['action'][:c])
                            np.testing.assert_array_equal(d['action'][end:],parent['action'][end:])
                            held=d['position_marker_m'][d['closure_hold_mask']]
                            np.testing.assert_allclose(held,np.broadcast_to(anchor,held.shape),atol=1e-12,rtol=0)
                            assert abs(d['time_s'][end]-d['time_s'][c]-.5)<.12
                            assert np.nanmax(np.linalg.norm(d['position_marker_m']-parent['position_marker_m'],axis=-1))<=.05+1e-9
                            assert json.loads(str(d['metadata_json']))['stage']=='brief_close_hold'
                            step=float(np.linalg.norm(d['position_marker_m'][c]-d['position_marker_m'][c-1])*1000)
                            closure_steps.append(dict(role=role,episode=episode,model=model,variant=variant,step_mm=step))
                    for i,f in enumerate(view['frames_data']):
                        v=f['models'][model]['variants'][variant]
                        np.testing.assert_allclose(np.asarray(v['center'],float),d['position_marker_m'][i],atol=0,rtol=0,equal_nan=True)
                        assert v['valid']==bool(d['action_valid'][i] and f['marker_valid'])
                        assert (v['gripper'] is not None)==v['valid']
                        for image in v['images'].values():
                            assert (root/'viewer'/role/episode/image).is_file()
                    receipts.append(dict(role=role,episode=episode,model=model,variant=variant,sha256=sha(folder/f'{model}_{variant}.npz')))
    result=dict(status='passed',saved_candidates=len(receipts),receipts=receipts,
        phase_scope_and_tail_verified=True,grasp_rotation_timestamps_unchanged=True,
        closed_center_step_mm_max=max(x['step_mm'] for x in closure_steps),
        normal_hold_applied_sequences=sum(x['variant']=='normal_hold' for x in closure_steps),
        combined_hold_applied_sequences=sum(x['variant']=='hold' for x in closure_steps))
    write(root/'action_validation.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='receipts'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    validate(p.parse_args().output)
