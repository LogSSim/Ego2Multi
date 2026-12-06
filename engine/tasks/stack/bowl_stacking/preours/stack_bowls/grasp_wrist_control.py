"""Replay the same fixed-lower actions with a stationary close and limited wrist tilt."""
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from fixed_lower_replay import DESTINATION, FixedLowerRig
from new_skill_1118_remote_runtime import plain, read, sha, write
from replay import replay_one

OUT = DESTINATION / 'grasp_wrist_control'
CLOSE_HOLD_NS = 267_000_000
SWING_LIMIT_RAD = np.deg2rad(8.)
REOPEN_BLEND_FRAMES = 4
EXAMPLES = {'103125', '103348', '103449', '103906', '104338'}


def angle_to_up(rotations):
    return np.rad2deg(np.arccos(np.clip(rotations[:,2,2],-1,1)))


def rotation_matrices(quaternions):
    return Rotation.from_quat(quaternions[:,[1,2,3,0]]).as_matrix()


def transitions(state):
    changed = np.diff(state.astype('i4'))
    close, opened = np.flatnonzero(changed==1)+1, np.flatnonzero(changed==-1)+1
    assert len(close)==len(opened)==1 and close[0]<opened[0]
    return int(close[0]), int(opened[0])


def controlled_rotations(actions, closed, opened):
    original = actions['T_marker_grasp'][:,:3,:3]
    times = actions['head_image_timestamp_ns']
    rotations = original.copy()
    anchor = Rotation.from_matrix(original[closed-1])
    previous_twist = Rotation.identity()
    for frame in range(closed,opened):
        if times[frame]-times[closed] < CLOSE_HOLD_NS:
            rotations[frame] = anchor.as_matrix()
            continue
        desired = Rotation.from_matrix(original[frame])*anchor.inv()
        _,_,z,w = desired.as_quat()
        if np.hypot(z,w)>1e-8:
            previous_twist = Rotation.from_quat([0.,0.,z,w])
        swing = (desired*previous_twist.inv()).as_rotvec()
        swing *= min(1.,SWING_LIMIT_RAD/max(np.linalg.norm(swing),1e-12))
        rotations[frame] = (Rotation.from_rotvec(swing)*previous_twist*anchor).as_matrix()
    previous = Rotation.from_matrix(rotations[opened-1])
    for offset in range(REOPEN_BLEND_FRAMES):
        frame = opened+offset
        if frame >= len(original):
            break
        fraction = (offset+1)/(REOPEN_BLEND_FRAMES+1)
        delta = (previous.inv()*Rotation.from_matrix(original[frame])).as_rotvec()
        rotations[frame] = (previous*Rotation.from_rotvec(fraction*delta)).as_matrix()
    return rotations


def actions_for_trial(name, receipt):
    src = DESTINATION/'actions'/name/'actions_marker_ours.npz'
    expected = receipt['source_actions_sha256']
    assert sha(src)==expected
    location = OUT/'actions'/name
    location.mkdir(parents=True,exist_ok=True)
    dest, provenance = location/'actions_marker_ours.npz', location/'wrist_control.json'
    identity = dict(source_actions_sha256=expected,code_sha256=sha(__file__))
    actions = read(src)
    close, opened = transitions(actions['grasp_state'])
    if dest.is_file() and provenance.is_file():
        previous = json.loads(provenance.read_text())
        if previous['identity']==identity and previous['action_sha256']==sha(dest):
            return close, opened
    rotation = controlled_rotations(actions,close,opened)
    np.testing.assert_allclose(rotation.transpose(0,2,1)@rotation,
                               np.broadcast_to(np.eye(3),rotation.shape),atol=1e-7,rtol=0)
    np.testing.assert_allclose(np.linalg.det(rotation),1.,atol=1e-7,rtol=0)
    source = actions['T_marker_grasp'].copy()
    actions['T_marker_grasp'][:,:3,:3] = rotation
    actions['rotation_matrix'] = rotation
    actions['rotation_6d'] = rotation[:,:,:2].reshape(len(rotation),6)
    actions['action'][:,3:9] = actions['rotation_6d']
    poses = Rotation.from_matrix(rotation)
    actions['quaternion_xyzw'] = poses.as_quat()
    actions['rpy_xyz_rad'] = poses.as_euler('xyz')
    np.testing.assert_array_equal(actions['T_marker_grasp'][:,:3,3],source[:,:3,3])
    meta=json.loads(str(actions['metadata_json']))
    meta.update(stage='grasp_wrist_control_test',orientation_reference='last open frame',
                close_hold_s=CLOSE_HOLD_NS/1e9, closed_swing_cap_deg=np.rad2deg(SWING_LIMIT_RAD),
                open_blend_frames=REOPEN_BLEND_FRAMES, paired_metadata=identity)
    actions['metadata_json']=np.asarray(json.dumps(meta,ensure_ascii=False))
    temporary = dest.with_suffix('.partial.npz')
    np.savez_compressed(temporary,**actions)
    temporary.replace(dest)
    write(provenance,dict(identity=identity, action_sha256=sha(dest)))
    return close, opened


def tilt_metrics(trace, closed, opened, index, source_times):
    b,h = index
    q = trace['qpos']
    orientation = rotation_matrices(q[:,b+3:b+7])
    wrist = rotation_matrices(q[:,h+3:h+7])
    tilt = angle_to_up(orientation)
    time_window = np.flatnonzero((np.arange(len(q))>=closed)&
                                  (source_times-source_times[closed]<=200_000_000))
    first30 = np.flatnonzero((q[:,b+2]-q[0,b+2]>=.030)&
                             (np.arange(len(q))>=closed)&(np.arange(len(q))<opened))
    at_lift = int(first30[0]) if len(first30) else None
    wrist_changes = (Rotation.from_matrix(wrist[closed-1]).inv()*Rotation.from_matrix(wrist[time_window])).magnitude()
    hold = np.einsum('nji,nj->ni',wrist,orientation[:,:,2])
    early_bowl_relative = np.rad2deg(np.arccos(np.clip(hold[time_window]@hold[closed-1],-1,1)))
    return dict(tilt_before_close_deg=float(tilt[closed-1]),
                peak_bowl_tilt_in_first_200ms_deg=float(tilt[time_window].max()),
                peak_actual_wrist_turn_first_200ms_deg=float(np.rad2deg(wrist_changes.max())),
                peak_bowl_turn_relative_to_hand_first_200ms_deg=float(early_bowl_relative.max()),
                bowl_tilt_at_first_30mm_deg=None if at_lift is None else float(tilt[at_lift]),
                bowl_tilt_before_open_deg=float(tilt[opened-1]),
                peak_bowl_tilt_closed_deg=float(tilt[closed:opened].max()))


def run(preview):
    source = DESTINATION/'comparison.json'
    comparison = json.loads(source.read_text())
    scene = DESTINATION/'scene'
    scene_hash = sha(scene/'scene.xml')
    assert comparison['episodes']==50 and comparison['fixed_scene_sha256']==scene_hash
    OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT
    objects = OUT/'object_tracks'
    if not objects.is_symlink():
        objects.symlink_to((DESTINATION/'object_tracks').resolve(),target_is_directory=True)
    assert objects.resolve()==(DESTINATION/'object_tracks').resolve()
    sim = FixedLowerRig(scene)
    index=[int(sim.model.joint(j).qposadr[0]) for j in ('upper_bowl_free','gripper_free')]
    results=[]
    try:
        for item in comparison['rows']:
            name = item['episode']
            if preview and name.split('_')[2] not in EXAMPLES:
                continue
            old=item['fixed']
            close, opened = actions_for_trial(name,old)
            new,_ = replay_one(sim,OUT,name,old['trial'],scene_hash)
            for key in ('trial','object_track_sha256','scene_xml_sha256','first_source_row','exclusive_stop_row',
                        'initial_upper_xy_m','initial_lower_xy_m','distractors'):
                assert old[key]==plain(new[key]),(name,key)
            a,b = [read(folder/'physical_replay'/f'{name}.npz') for folder in (DESTINATION,OUT)]
            for k in ('initial_objects','source_grasp_state','source_head_image_timestamp_ns','frame_index'):
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a['executed_qpos'][:close],b['executed_qpos'][:close])
            np.testing.assert_array_equal(a['source_T_marker_grasp'][:,:3,3],b['source_T_marker_grasp'][:,:3,3])
            metrics=[tilt_metrics(x,close,opened,index,x['source_head_image_timestamp_ns']) for x in (a,b)]
            results.append(dict(episode=name,original=old,wrist_control=new,
                                original_tilt=metrics[0],wrist_control_tilt=metrics[1]))
            print(json.dumps(dict(id=name.split('_')[2],original_lift=old['lifted'],controlled_lift=new['lifted'],
                                  original_stack=old['success'],controlled_stack=new['success'],
                                  early_tilt=[round(x['peak_bowl_tilt_in_first_200ms_deg'],2) for x in metrics])),flush=True)
    finally:
        sim.close()
    summary=dict(episodes=len(results),fixed_comparison_sha256=sha(source),
                 close_hold_s=CLOSE_HOLD_NS/1e9,carry_swing_cap_deg=np.rad2deg(SWING_LIMIT_RAD),
                 reopen_blend_frames=REOPEN_BLEND_FRAMES,rows=results)
    for key in ('original','wrist_control'):
        summary[key]={k:sum(r[key][k] for r in results) for k in ('success','lifted','complete_grasp_cycle')}
        summary[key]['median_early_peak_bowl_tilt_deg']=float(np.median([
            r[f'{key}_tilt']['peak_bowl_tilt_in_first_200ms_deg'] for r in results]))
    write(OUT/('preflight.json' if preview else 'comparison.json'),summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    run(parser.parse_args().preview)
