"""Test first-HEAD-frame placement and small inward rotations on fixed-path bowl replay."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from audit_stack_bowls_slow_close import SlowCloseRig
from fixed_lower_replay import DESTINATION
from new_skill_1118_remote_runtime import plain, read, sha, write
from render_failed_240_pointcloud import BASE, SWEEP
from replay import replay_one


ORIGINAL = SWEEP/BASE
OUT = DESTINATION/'inward_grasp_sweep'
PROFILES = {'head0':('head_first',0), 'rim05':('closing_axis',5), 'rim10':('closing_axis',10),
            'rim15':('closing_axis',15), 'tip10':('forward_axis',10),
            'early_rim05':('closing_axis',5), 'early_rim10':('closing_axis',10),
            'early_rim15':('closing_axis',15), 'early_full05':('closing_axis',5),
            'early_full10':('closing_axis',10), 'early_full15':('closing_axis',15)}


def smooth(value):
    clipped=np.clip(value,0.,1.)
    return clipped**2*(3-2*clipped)


def initial_head(track):
    first=[int(np.flatnonzero(track['object_valid'][:25,k])[0]) for k in (0,1)]
    return np.stack([track['T_marker_object'][i,k,:2,3] for k,i in enumerate(first)]),first


def replace_spawn(track, position):
    result=track.copy()
    result['T_marker_object']=track['T_marker_object'].copy()
    for k in (0,1):
        indices=np.flatnonzero(track['object_valid'][:25,k])[:8]
        result['T_marker_object'][indices,k,:2,3]=position[k]
    return result


def rotation_variant(action, center, mode, limit, *, early):
    source=action['T_marker_grasp']
    phase=action['grasp_state']
    times=action['head_image_timestamp_ns']
    close,=np.flatnonzero((phase[1:]==1)&(phase[:-1]==0))+1
    opened,=np.flatnonzero((phase[1:]==0)&(phase[:-1]==1))+1
    approach_at_close=source[close-1]
    radial=approach_at_close[:2,3]-center
    assert np.linalg.norm(radial)>.020
    azimuth=np.arctan2(radial[1],radial[0])
    if mode=='closing_axis':
        axis=approach_at_close[:2,0]
        assert np.linalg.norm(axis)>.20
        delta=(azimuth-np.arctan2(axis[1],axis[0])+np.pi/2)%np.pi-np.pi/2
    else:
        axis=approach_at_close[:2,1]
        if np.linalg.norm(axis)<.20:
            return action,dict(max_yaw_deg=0.,uncapped_yaw_deg=None,first_modified_frame=len(source),
                               last_modified_frame=None)
        delta=(azimuth-np.arctan2(axis[1],axis[0]))%(2*np.pi)-np.pi
    yaw=np.clip(np.degrees(delta),-limit,limit)
    close_dt=(times-times[close])/1e9
    open_dt=(times-times[opened])/1e9
    start,stop=(3.05,2.40) if early else (1.35,.30)
    weight=smooth((close_dt+start)/(start-stop))*(1-smooth((open_dt-.08)/.50))
    changed=weight>1e-12
    poses=source.copy()
    rotations=Rotation.from_euler('z',yaw*weight[changed],degrees=True).as_matrix()
    poses[changed,:3,:3]=rotations@source[changed,:3,:3]
    result=action.copy()
    result['T_marker_grasp']=poses
    result['rotation_matrix']=poses[:,:3,:3].copy()
    updated=Rotation.from_matrix(poses[changed,:3,:3])
    result['quaternion_xyzw']=action['quaternion_xyzw'].copy()
    result['quaternion_xyzw'][changed]=updated.as_quat()
    result['rpy_xyz_rad']=action['rpy_xyz_rad'].copy()
    result['rpy_xyz_rad'][changed]=updated.as_euler('xyz')
    result['rotation_6d']=action['rotation_6d'].copy()
    result['rotation_6d'][changed]=poses[changed,:3,:2].reshape(-1,6)
    result['action']=action['action'].copy()
    result['action'][changed,3:9]=result['rotation_6d'][changed]
    meta=json.loads(str(action['metadata_json']))
    meta.update(analysis_variant='inward_grasp',axis=mode,yaw_deg=float(yaw),yaw_limit_deg=limit,
                yaw_started_before_close_s=start,yaw_full_before_close_s=stop)
    result['metadata_json']=np.asarray(json.dumps(meta,ensure_ascii=False))
    np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1.,rtol=0.,atol=1e-7)
    np.testing.assert_array_equal(poses[:,:3,3],source[:,:3,3])
    return result,dict(max_yaw_deg=float(yaw),uncapped_yaw_deg=float(np.degrees(delta)),
                       first_modified_frame=int(np.flatnonzero(changed)[0]),
                       last_modified_frame=int(np.flatnonzero(changed)[-1]))


def locations(qpos, source_track, before_close, upper, lower, measured):
    origin=np.stack((qpos[0,lower:lower+2],qpos[0,upper:upper+2]))
    first_gap=np.linalg.norm(origin-measured,axis=1)*1000
    current=qpos[before_close,upper:upper+2]
    observed=source_track['object_valid'][before_close,1]
    actual=source_track['T_marker_object'][before_close,1,:2,3]
    return dict(initial_head_gap_mm=first_gap.tolist(), preclose_upper_sim_shift_mm=float(np.linalg.norm(current-origin[1])*1000),
                preclose_upper_head_shift_mm=float(np.linalg.norm(actual-measured[1])*1000) if observed else None,
                preclose_upper_sim_head_gap_mm=float(np.linalg.norm(current-actual)*1000) if observed else None)


def run(profile):
    baseline_file=ORIGINAL/'summary.json'
    baseline=json.loads(baseline_file.read_text())
    assert baseline['episodes']==50 and baseline['replay_baseline_reproduced']
    assert baseline['success']==27 and baseline['lifted']==45 and baseline['close_ramp_ms']==240
    scene=ORIGINAL/'scene'; scene_sha=sha(scene/'scene.xml')
    assert baseline['scene_sha256']==scene_sha
    mode,cap=PROFILES[profile]
    early=profile.startswith('early_')
    focused=profile.startswith('early_rim')
    out=OUT/profile
    assert out.resolve()==out
    out.mkdir(parents=True,exist_ok=False)
    changed_input='object_tracks' if mode=='head_first' else 'actions'
    for part in ('actions','object_tracks'):
        target=(DESTINATION/part).resolve(strict=True)
        assert target.is_relative_to(Path('/opt/ego2multi/workspace/others/humanego'))
        if part==changed_input:
            (out/part).mkdir()
        else:
            (out/part).symlink_to(target,target_is_directory=True)
    sim=SlowCloseRig(scene,{'close_ramp_s':.24})
    lower=sim.model.joint('lower_bowl_free').qposadr[0]
    upper=sim.upper_adr
    results=[]
    try:
        for row in baseline['rows']:
            name=row['episode']; short=name.split('_')[2]
            if focused and short!='104244':
                continue
            path=Path('physical_replay')/f'{name}.npz'
            baseline_trace=read(ORIGINAL/path)
            action_path=DESTINATION/'actions'/name/'actions_marker_ours.npz'
            track_path=DESTINATION/'object_tracks'/f'{name}.npz'
            ref=row['result']
            assert sha(action_path)==ref['source_actions_sha256'] and sha(track_path)==ref['object_track_sha256']
            a=read(action_path); track=read(track_path)
            measured,first=initial_head(track)
            close=int(np.flatnonzero(a['grasp_state'])[0]); preclose=close-1
            if mode=='head_first':
                np.savez_compressed(out/'object_tracks'/f'{name}.npz',**replace_spawn(track,measured))
                (out/'object_tracks'/f'{name}.json').symlink_to((DESTINATION/'object_tracks'/f'{name}.json').resolve(strict=True))
                setting=dict(first_HEAD_frames=first)
            else:
                target=out/'actions'/name
                target.mkdir()
                initial_center=baseline_trace['initial_objects'][1,:2,3]
                alt,setting=rotation_variant(a,initial_center,mode,cap,early=early)
                np.savez_compressed(target/'actions_marker_ours.npz',**alt)
            replay,_=replay_one(sim,out,name,ref['trial'],scene_sha)
            actual=read(out/path)
            for field in ('source_head_image_timestamp_ns','source_grasp_state','frame_index'):
                np.testing.assert_array_equal(actual[field],baseline_trace[field])
            np.testing.assert_array_equal(actual['source_T_marker_grasp'][:,:3,3],baseline_trace['source_T_marker_grasp'][:,:3,3])
            if mode=='head_first':
                np.testing.assert_array_equal(actual['source_T_marker_grasp'],baseline_trace['source_T_marker_grasp'])
                np.testing.assert_allclose(actual['initial_objects'][:,:2,3],measured,rtol=0.,atol=1e-10)
                assert replay['source_actions_sha256']==ref['source_actions_sha256']
            else:
                np.testing.assert_array_equal(actual['initial_objects'],baseline_trace['initial_objects'])
                prefix=setting['first_modified_frame']
                np.testing.assert_array_equal(actual['executed_qpos'][:prefix],baseline_trace['executed_qpos'][:prefix])
                assert replay['object_track_sha256']==ref['object_track_sha256']
            for field in ('trial','included_frame_count','source_frame_count','complete_grasp_cycle','distractors'):
                assert plain(replay[field])==ref[field],(name,field)
            loc=[locations(x['qpos'],track,preclose,upper,lower,measured) for x in (baseline_trace,actual)]
            results.append(dict(episode=name,result=replay,settings=setting,close_frame=close,
                                baseline_position=loc[0],test_position=loc[1],closure=sim.extended_metrics()))
            print(json.dumps(dict(id=short,lift=replay['lifted'],success=replay['success'],
                                  preclose_shift_mm=[round(r['preclose_upper_sim_shift_mm'],1) for r in loc],**setting)),flush=True)
    finally:
        sim.close()
    assert len(results)==(1 if focused else 50)
    report=dict(profile=profile,method=mode,cap_deg=cap,episodes=len(results),close_ramp_ms=240,
                baseline_sha256=sha(baseline_file),scene_sha256=scene_sha,source_xyz_and_open_close_timing_unchanged=True,
                yaw_started_before_close_s=3.05 if early else 1.35,yaw_full_before_close_s=2.4 if early else .30,
                lifted=sum(r['result']['lifted'] for r in results),success=sum(r['result']['success'] for r in results),rows=results)
    write(out/'summary.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile',choices=tuple(PROFILES))
    run(parser.parse_args().profile)
