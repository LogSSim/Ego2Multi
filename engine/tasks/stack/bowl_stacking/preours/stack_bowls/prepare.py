"""Prepare native HEAD training observations and 1118 actions for stack bowls."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import h5py
import numpy as np

from bowls import NAMES, OBJECT_TRACK_VERSION, observe_capture
from distractors import fit_distractors
from geometry import ROOT, BACKUP, PRIMARY, MARKER_SIZE_M, detect, marker_pose

sys.path.insert(0, str(ROOT))
from humanego_head_1118_data import split_episodes, strict_starts
from new_skill_1118_remote_runtime import combine, infer, read, sha, write
from preprocess.EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig, render_virtual_gripper

SIZE = (320, 180)
HORIZON = 50


def stage(source, out):
    receipt = json.loads((source/'head_verified.json').read_text())
    if receipt['status'] != 'verified' or receipt['cameras'] != ['head'] or not receipt['native_arrays_bitwise_equal']:
        raise ValueError(f'Unverified HEAD capture: {source}')
    name = source.name
    batch = out/'nn_v5_stage'/name
    export = batch/'grasp'/name
    baseline = out/'baseline'/'episodes'/name/'head'
    marker_path = baseline/'geometry.npz'
    staged_state = batch/'staging.json'
    raw_alias = batch/'raw/policy_data'/name
    raw_alias.parent.mkdir(parents=True,exist_ok=True)
    if not raw_alias.is_symlink():
        raw_alias.symlink_to(os.path.relpath(export,raw_alias.parent),target_is_directory=True)
    if raw_alias.resolve()!=export:
        raise ValueError(f'Invalid stereo fitter input alias {raw_alias}')
    if staged_state.exists() and marker_path.is_file():
        state = json.loads(staged_state.read_text())
        if state['source_receipt_sha256'] != sha(source/'head_verified.json'):
            raise ValueError('HEAD source receipt changed')
        return batch, export, baseline
    export.mkdir(parents=True, exist_ok=True)
    baseline.mkdir(parents=True,exist_ok=True)
    cache = batch/'work_v6'/'episodes'/name
    cache.mkdir(parents=True,exist_ok=True)
    (export/'frames').mkdir(exist_ok=True)
    with h5py.File(source/'episode.hdf5', 'r') as f:
        metadata = json.loads(f.attrs['metadata_json'])
        camera = metadata['cameras']['head']
        keys = ('head_left_rgb','head_right_rgb','head_depth_m')
        if set(f['data']) != set(keys) or set(metadata['cameras']) != {'head'}:
            raise ValueError('This preprocessing requires HEAD-only restored arrays')
        records = [json.loads(row) for row in f['frames']]
        source_times = np.array([row['head']['image_timestamp_ns'] for row in records],np.int64)
        frame_ids = np.array([row['index'] for row in records],np.int64)
        if not np.array_equal(frame_ids,np.arange(len(records))) or (np.diff(source_times)<=0).any():
            raise ValueError('HEAD capture is missing timing or contiguous source indices')

        def images():
            for index, row in enumerate(records):
                left, right, depth = (f['data'][key][index] for key in keys)
                path = f'frames/{index:06d}.npz'
                temporary = (export/path).with_suffix('.partial.npz')
                np.savez(temporary, zed_left_rgb=left,zed_right_rgb=right,zed_depth_m=depth,
                         zed_image_timestamp_ns=source_times[index])
                temporary.replace(export/path)
                row.update(file=path,zed=row['head'],zed_source_camera='head')
                yield left,right

        transforms, errors = detect(images(), camera)
        pose, lookup, relation, quality = marker_pose(transforms)
        metadata['cameras']['zed'] = camera
        metadata['settings']['camera'] = 'zed'
        metadata['zed_source_camera'] = 'head'
        intrinsic = np.asarray(camera['left']['K'])
    write(export/'metadata.json',metadata)
    (export/'frames.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
    for filename in ('metadata.json','frames.jsonl','frames'):
        path = cache/filename
        if not path.is_symlink():
            path.symlink_to(os.path.relpath(export/filename,cache),target_is_directory=filename=='frames')
        if path.resolve() != (export/filename).resolve():
            raise ValueError(f'Invalid original worker alias {path}')
    marker_source = dict(camera_role_mapping={'head':'head'},marker_size_m=MARKER_SIZE_M,
                         marker_id=PRIMARY,backup_marker_id=BACKUP, relation_fit=quality,
                         on_source_camera='head', source_receipt_sha256=sha(source/'head_verified.json'))
    np.savez_compressed(marker_path,
        frame_index=frame_ids, head_image_timestamp_ns=source_times, T_head_marker=pose,
        T_primary_backup=relation, head_marker_valid=lookup>0, head_pose_source=lookup,
        K_head=intrinsic, reference_marker_id=PRIMARY,backup_marker_id=BACKUP,
        marker_size_m=MARKER_SIZE_M, marker_stereo_rms_px=errors,
        metadata_json=np.array(json.dumps(marker_source)))
    write(batch/'batch_status.json',dict(status='ready',episodes={name:dict(
        episode=name,frames=len(records),stage='ready',processing_state='ready')}))
    write(staged_state,dict(frames=len(records),stereo_visible=int((lookup>0).sum()),
         source_receipt_sha256=sha(source/'head_verified.json'),geometry_sha256=sha(marker_path)))
    return batch, export, baseline


def subprocess_log(out, phase, argv):
    log = out/'logs'/(phase+'.log')
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',buffering=1) as stream:
        print(' '.join(map(str,argv)),file=stream,flush=True)
        result = subprocess.run(list(map(str,argv)),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{phase} exit {result.returncode}. Log {log}')


def hand_components(name, batch, stage_name, calibration, out):
    asset_paths = dict(wilor=batch/'work_v6/episodes'/name/'hand_pose_wilor_official.npz',
                       sapiens=batch/'work_v6/episodes'/name/'sapiens2_depth_fused_actions.npz',
                       fit=batch/'nn_v5/episodes'/name/'grasp_center_camera_nn_v5_raw.npz')
    status_path = batch/'batch_status.json'
    status = json.loads(status_path.read_text())['episodes'][name]
    wanted = dict(wilor='wilor_completed',sapiens='stereo_completed',fit='completed')[stage_name]
    if status['stage']==wanted and asset_paths[stage_name].is_file():
        return
    # The per-recording wrapper invokes the same worker with rendering disabled.
    child = [sys.executable,'-c',
             'import sys; sys.path.insert(0, "scripts"); import process_grasp_nn_v5 as p; '
             'from pathlib import Path; from types import SimpleNamespace; '
             'p.worker(SimpleNamespace(batch=Path(sys.argv[1]),episode=[sys.argv[2]],worker=sys.argv[3],'
             'hand_calibration=None if sys.argv[4]=="-" else Path(sys.argv[4]),skip_visualization=True))',
             batch,name,stage_name,calibration if stage_name=='fit' else '-']
    subprocess_log(out,f'{name}_{stage_name}',child)
    state = json.loads(status_path.read_text())['episodes'][name]
    if state['stage'] != wanted or not asset_paths[stage_name].is_file():
        raise RuntimeError(f'{name}/{stage_name} failed: {state.get("error",state["stage"])}')


def action_labels(raw, out, name, bootstrap):
    from reprocess_lemon_gripper_close085 import threshold_states

    batch, converted, baseline = stage(raw/name,out)
    state = baseline/'normal.npz'
    if state.exists():
        return
    calibration = out/'hand_calibration.json'
    for kind in ('wilor','sapiens'):
        hand_components(name,batch,kind,calibration,out)
    if bootstrap and not calibration.exists():
        subprocess_log(out,f'{name}_hand_scale',[sys.executable,ROOT/'scripts/fit_nn_v5_stereo_kinematics.py',
                        '--data-root',batch,'--cache-root',batch/'work_v6/episodes',
                        '--output-root',batch/'nn_v5','--episode',name,'--steps','1000'])
        shutil.copyfile(batch/'nn_v5/hand_calibration.json',calibration)
        write(out/'hand_calibration_source.json',dict(episode=name,camera='head',
              sha256=sha(calibration),source='operator bootstrap from one training recording'))
    if not calibration.is_file():
        raise ValueError('Initialize the stack bowls operator calibration on a training recording')
    hand_components(name,batch,'fit',calibration,out)
    camera = read(batch/'nn_v5/episodes'/name/'grasp_center_camera_nn_v5_raw.npz')
    fused = read(batch/'work_v6/episodes'/name/'sapiens2_depth_fused_actions.npz')
    np.testing.assert_array_equal(camera['frame_index'],fused['frame_index'])
    label = threshold_states(fused['pinch_ratio'],fused['pinch_distance_m'],
                             fused['palm_length_m'],fused['grasp_valid'],close=.90,reopen=1.)
    camera.update(grasp_state=label['grasp_state'],grasp_valid=label['grasp_valid'])
    metadata = json.loads(str(camera['metadata_json']))
    metadata.update(close_threshold=.9,reopen_threshold=1.)
    camera['metadata_json']=np.asarray(json.dumps(metadata))
    camera_output = baseline/'nn_v5_camera_actions.npz'
    np.savez_compressed(camera_output,**camera)
    normal = baseline/'normal'
    subprocess_log(out,f'{name}_marker_action',[sys.executable,ROOT/'scripts/postprocess_head_marker.py',
                   '--raw-episode',converted,'--camera-trajectory',camera_output,'--geometry',baseline/'geometry.npz',
                   '--output',normal,'--hand-camera-role','head','--object-camera-role','none',
                   '--object-mode','none','--skip-plots'])
    shutil.copyfile(normal/'actions_marker_smoothed.npz',state)


def running_hawor(raw,out,name):
    from run_hawor_fixed_review import load_model
    from ultralytics import YOLO
    import torch

    baseline = out/'baseline'/'episodes'/name/'head'
    destination = out/'actions'/name
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'receipt.json').is_file():
        return
    torch.set_grad_enabled(False)
    model, contract = load_model()
    detector = YOLO(str(ROOT/'benchmarks/HaWoR/weights/external/detector.pt'))
    config = dict(raw=str(raw),baseline=str(out/'baseline'),output=str(out))
    prediction = infer(config,name,'head',model,detector,contract)
    actions, report = combine(read(baseline/'normal.npz'),read(baseline/'geometry.npz'),prediction,'head')
    starts = strict_starts(actions['action_valid'],actions['frame_index'],
                           actions['head_image_timestamp_ns'],HORIZON)
    np.savez_compressed(destination/'actions_marker_ours.npz',**actions)
    report.update(windows=int(starts.sum()),camera='head',
                  actions_sha256=sha(destination/'actions_marker_ours.npz'))
    write(destination/'receipt.json',report)
    print(json.dumps(dict(episode=name,HEAD_frames=report['frames'],
          valid_actions=report['valid_actions'],windows=report['windows'])),flush=True)


def object_track(raw, out, name):
    folder = out/'object_tracks'
    folder.mkdir(exist_ok=True)
    target = folder/f'{name}.npz'
    provenance = folder/f'{name}.json'
    if target.is_file() and provenance.is_file():
        prior = json.loads(provenance.read_text())
        if prior.get('estimator_version')==OBJECT_TRACK_VERSION and prior.get('track_sha256')==sha(target):
            return read(target)
    _, _, base = stage(raw/name,out)
    geometry = read(base/'geometry.npz')
    matrices = np.linalg.inv(geometry['T_head_marker'])
    with h5py.File(raw/name/'episode.hdf5','r') as source:
        rgb,depth=source['data/head_left_rgb'],source['data/head_depth_m']
        props=fit_distractors(zip(rgb[:10],depth[:10]),matrices[:10],geometry['K_head'])
        objects,available,details = observe_capture(zip(rgb,depth),matrices,geometry['K_head'],radii=(.06495,.06324))
    data = dict(T_marker_object=objects,object_valid=available,frame_index=geometry['frame_index'],
                head_image_timestamp_ns=geometry['head_image_timestamp_ns'],T_marker_head=matrices)
    partial = target.with_suffix('.partial.npz')
    np.savez_compressed(partial,**data)
    partial.replace(target)
    write(provenance,dict(camera='head',estimator='visible bowl RGB-D contours, causal association',
                         estimator_version=OBJECT_TRACK_VERSION,track_sha256=sha(target),
                         frames=len(objects),visible=available.sum(axis=0),diagnostics=details,distractors=props))
    return data


def objects_at(poses,valid):
    return {f'obj{k+1}':dict(name=NAMES[k],T_obj_to_world=poses[k]) for k in range(2) if valid[k]}


def refresh_object_labels(path,root,track,actions):
    with h5py.File(path,'r') as old:
        if (not np.array_equal(old['frame_index'][:],track['frame_index'])
                or not np.array_equal(old['T_marker_grasp'][:],actions['T_marker_grasp'],equal_nan=True)
                or not np.array_equal(old['grasp_state'][:],actions['grasp_state'])):
            return False
    temp = path.with_suffix('.partial.h5')
    shutil.copyfile(path,temp)
    poses,valid = track['T_marker_object'],track['object_valid']
    with h5py.File(temp,'r+') as updated:
        updated['object_poses'][:] = poses
        updated['object_valid'][:] = valid
    for i,(pose,available) in enumerate(zip(poses,valid)):
        label = root/'preprocess'/'all_data'/f'{i:05d}'/'training_data.json'
        metadata = json.loads(label.read_text())
        metadata['entities']['objects'] = objects_at(pose,available)
        write(label,metadata)
    temp.replace(path)
    return True


def native_observations(raw,out,name,cache_dir):
    base = out/'baseline'/'episodes'/name/'head'
    root = out/'training_dataset'/'sessions'/name
    target = out/'observations'/f'{name}.h5'
    track = object_track(raw,out,name)
    track_sha = sha(out/'object_tracks'/f'{name}.npz')
    receipt_path = root/'receipt.json'
    actions = read(out/'actions'/name/'actions_marker_ours.npz')
    if target.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text())
        if receipt['sha256']==sha(target):
            if receipt.get('object_track_sha256')==track_sha:
                return
            if refresh_object_labels(target,root,track,actions):
                receipt.update(object_track_sha256=track_sha,sha256=sha(target),
                               visible_objects=track['object_valid'].sum(axis=0))
                write(receipt_path,receipt)
                return
    root.mkdir(parents=True,exist_ok=True)
    target.parent.mkdir(parents=True,exist_ok=True)
    geometry = read(base/'geometry.npz')
    matrices = np.linalg.inv(geometry['T_head_marker'])
    n = len(geometry['frame_index'])
    valid = actions['action_valid']
    starts = strict_starts(valid,actions['frame_index'],actions['head_image_timestamp_ns'],HORIZON)
    cfg = CleanRGBConfig(protected_object_prompt='turquoise bowl . pale bowl . blue mug . grapes . AprilTag .')
    engine = CleanImageEngine.from_default(config=cfg,cache_dir=cache_dir,threads=2)
    K = geometry['K_head'].copy()
    K_small = np.array([[.25,0,-.375],[0,.25,-.375],[0,0,1]]) @ K
    objects,available = track['T_marker_object'],track['object_valid']
    with h5py.File(raw/name/'episode.hdf5','r') as source:
        colors,depths = (source['data'][x] for x in ('head_left_rgb','head_depth_m'))
        partial = target.with_suffix('.partial.h5')
        with h5py.File(partial,'w') as output:
            rgb = output.create_dataset('rgb',(n,SIZE[1],SIZE[0],3),dtype='u1',
                                      compression='lzf',chunks=(1,SIZE[1],SIZE[0],3))
            raw_output = output.create_dataset('rgb_raw',rgb.shape,dtype='u1',compression='lzf',chunks=rgb.chunks)
            depth_output = output.create_dataset('depth_mm',(n,SIZE[1],SIZE[0]),dtype='u2',
                                               compression='lzf',chunks=(1,SIZE[1],SIZE[0]))
            for row in range(n):
                rect = cv2.resize(colors[row],SIZE,interpolation=cv2.INTER_AREA)
                raw_output[row] = rect
                body_mask,_ = engine.segment(rect,'human')
                protected,_ = engine.segment(rect,'human',protect_objects=True,reuse_image_embedding=bool(body_mask.any()))
                clean, mask = engine.inpaint(rect,body_mask,protected)
                action = actions['action'][row] if valid[row] else np.full(10,np.nan)
                if geometry['head_marker_valid'][row]:
                    clean,_=render_virtual_gripper(clean,action,K_small,matrices[row],np.eye(4),cfg)
                rgb[row] = clean
                depth = cv2.resize(depths[row],SIZE,interpolation=cv2.INTER_NEAREST)
                good = np.isfinite(depth)&(depth>.05)&(depth<2.5)&(mask==0)
                depth_output[row] = np.round(np.where(good,depth,0)*1000).astype('u2')
                folder = root/'preprocess'/'all_data'/f'{row:05d}'
                folder.mkdir(parents=True,exist_ok=True)
                image = folder/'rgb_WoArm_WArmObjKpts.png'
                if not cv2.imwrite(str(image),clean[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3]):
                    raise OSError(image)
                hand = dict(left=dict(T_hand_to_world=actions['T_marker_grasp'][row],grasp=int(actions['grasp_state'][row]))) if valid[row] else {}
                object_rows = objects_at(objects[row],available[row])
                camera = matrices[row] if geometry['head_marker_valid'][row] else None
                write(folder/'training_data.json',dict(metadata=dict(idx=row,
                    original_frame_index=int(actions['frame_index'][row]),time_s=actions['time_s'][row],
                    image_timestamp_ns=int(actions['head_image_timestamp_ns'][row]),w=SIZE[0],h=SIZE[1],
                    k=K_small,c2w=camera,world_transforms=dict(cam0=camera,virtual_static_anchor=np.eye(4)),
                    anchor_key='obj1',is_finished=int(row==n-1),complete_valid_future_steps=HORIZON if starts[row] else 0,
                    world_frame='desk_marker',camera_role='head',image_eye='left',recipe_id='ours_hawor_pinch_v1'),
                    entities=dict(hands=hand,objects=object_rows),
                    obs=dict(rgb_path=str(image),rgb_WoArm_WArmObjKpts_path=str(image),objects_kpts={})))
            values=dict(K=K_small,T_marker_head=matrices,T_marker_grasp=actions['T_marker_grasp'],
                        grasp_state=actions['grasp_state'],action_valid=valid,frame_index=actions['frame_index'],
                        head_image_timestamp_ns=actions['head_image_timestamp_ns'],object_poses=objects,
                        object_valid=available,rows=np.flatnonzero(starts))
            for key,value in values.items():
                output.create_dataset(key,data=value)
            output.attrs.update(episode=name,source_camera='head',frame_count=n)
        partial.replace(target)
    write(receipt_path,dict(episode=name,source_camera='head',frames=n,valid_actions=int(valid.sum()),
                                  windows=int(starts.sum()),visible_objects=available.sum(axis=0),sha256=sha(target),
                                  object_track_sha256=track_sha,
                                  metric_depth_from_current_head=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inventory',type=Path,required=True)
    p.add_argument('--phase',choices=('stage','nn_v5','hawor','objects','observations'),required=True)
    p.add_argument('--episode',required=True)
    p.add_argument('--cache',type=Path)
    p.add_argument('--bootstrap-hand-calibration',action='store_true')
    args=p.parse_args()
    if args.raw.resolve()!=args.raw or args.out.resolve()!=args.out:
        p.error('Use canonical workspace paths')
    names=[entry['name'] for entry in json.loads(args.inventory.read_text())['episodes']]
    split=split_episodes(names,sorted(names)[41])
    if args.episode not in names:
        p.error('Unknown recording')
    if args.bootstrap_hand_calibration and (args.phase!='nn_v5' or args.episode not in split['train']):
        p.error('Hand calibration must use nn_v5 on a training recording')
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True,exist_ok=True)
    lock_path=args.out/'locks'/f'{args.episode}.{args.phase}.lock'
    lock_path.parent.mkdir(exist_ok=True)
    split_path=args.out/'training_dataset/split.json'
    with (lock_path.parent/'training_split.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if split_path.is_file():
            if json.loads(split_path.read_text())!=split:
                raise ValueError('Stored HEAD split differs from the frozen inventory')
        else:
            write(split_path,split)
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.phase=='stage':
            stage(args.raw/args.episode,args.out)
        elif args.phase=='nn_v5':
            action_labels(args.raw,args.out,args.episode,bootstrap=args.bootstrap_hand_calibration)
        elif args.phase=='hawor':
            running_hawor(args.raw,args.out,args.episode)
        elif args.phase=='objects':
            track = object_track(args.raw,args.out,args.episode)
            print(json.dumps(dict(episode=args.episode,frames=len(track['frame_index']),visible=track['object_valid'].sum(axis=0).tolist())),flush=True)
        else:
            native_observations(args.raw,args.out,args.episode,args.cache)


if __name__=='__main__':
    main()
