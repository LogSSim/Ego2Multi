#!/usr/bin/env python3
"""Build head RGB-D ACT data with measured marker-camera extrinsics and 0.90 labels."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import shlex
import subprocess
import traceback

import cv2
import numpy as np

import reprocess_lemon_gripper_close085 as h
from export_lemon_validation_bundle import verified_assets
from extract_lemon_head_depth import resize_depth
from train_our_data_act_rgb_standard import make_rgb_split, read_rgb_episode

ROOT = h.ROOT
SOURCE = h.COMBINED / 'gripper_close090'
VIEWER = ROOT / 'visualize/lemon_close090/output'
OUTPUT = h.COMBINED / 'act_rgbd_close090'
VERSION = 'lemon_close090_marker'


def trusted_hash(name):
    if name.startswith('episode_20261109_'):
        rows=h.read(ROOT/'our_data/1109_10_demos_processed/intake/remote_checksums.json')['files']
        return next(row['sha256'] for row in rows if row['path']==name+'/episode.hdf5')
    return h.read(ROOT/'our_data/1110_lemon_processed/intake/ready_manifest.json')['episodes'][name]['sha256']


def encode_camera(t_head_marker):
    """Camera pose in the label's marker frame: inverse(T_head_marker), XYZ + rot6."""
    matrix = np.asarray(t_head_marker, np.float64)
    rotation = matrix[:, :3, :3].transpose(0,2,1)
    translation = -np.einsum('nij,nj->ni',rotation,matrix[:,:3,3])
    inverse = np.broadcast_to(np.eye(4),matrix.shape).copy()
    inverse[:,:3,:3],inverse[:,:3,3] = rotation,translation
    finite=np.isfinite(matrix).all((1,2))
    np.testing.assert_allclose((inverse @ matrix)[finite],np.broadcast_to(np.eye(4),(int(finite.sum()),4,4)),atol=1e-9,rtol=0)
    return np.concatenate([translation,rotation[:,:,:2].reshape(-1,6)],axis=1).astype(np.float32),inverse


def depth_packet(name, base, records, expected_hash, args):
    destination = args.output / 'measured_depth' / (name+'.npz')
    if destination.exists():
        packet = h.load_npz(destination)
        assert json.loads(str(packet['metadata_json']))['source_sha256'] == expected_hash
        return packet, h.sha(destination)
    converted = base / 'converted' / name
    local = all((converted/record['file']).is_file() for record in records)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_suffix('.partial.npz')
    if local:
        depth = np.empty((len(records),180,320),np.float32)
        for index,record in enumerate(records):
            with np.load(converted/record['file'],allow_pickle=False) as frame:
                native = frame['head_depth_m']
                assert native.shape == (720,1280) and native.dtype == np.float32
                depth[index] = resize_depth(native)
        metadata = json.loads((converted/'metadata.json').read_text())
        conversion = metadata.get('hdf5_conversion',{})
        assert conversion.get('source_sha256') == expected_hash, conversion
        np.savez_compressed(temporary,depth=depth,
            frame_index=np.asarray([record['index'] for record in records],np.int64),
            head_image_timestamp_ns=np.asarray([record['head']['image_timestamp_ns'] for record in records],np.int64),
            metadata_json=np.asarray(json.dumps(dict(source=str(converted),source_sha256=expected_hash,
                method='trusted lossless converted capture; nearest resize; invalid=0',units='metres optical Z'))))
    else:
        script = ROOT / 'scripts/extract_lemon_head_depth.py'
        remote_source = '/home/operator/Ego/collect_data/policy_data/1110-lemon/'+name+'/episode.hdf5'
        command = ['ssh','-S',args.control_socket,'-o','BatchMode=yes','-o','ConnectTimeout=12',
                   'operator@example.invalid',shlex.join([
                    '/home/operator/Ego/Process_Ego/1110_lemon/runtime_main.sh','-',
                    '--source',remote_source,'--sha256',expected_hash,'--frames',str(len(records))])]
        for attempt in range(3):
            try:
                with temporary.open('wb') as output:
                    subprocess.run(command,input=script.read_bytes(),stdout=output,stderr=subprocess.PIPE,check=True,timeout=600)
                break
            except subprocess.CalledProcessError as error:
                if attempt == 2:
                    raise RuntimeError(error.stderr.decode(errors='replace')[-3000:]) from error
    packet = h.load_npz(temporary)
    assert packet['depth'].shape == (len(records),180,320)
    assert json.loads(str(packet['metadata_json']))['source_sha256'] == expected_hash
    temporary.replace(destination)
    return packet,h.sha(destination)


def prepare_one(row,args):
    name = row['episode']; output = args.output/'episodes'/(name+'.npz')
    receipt_path = args.output/'diagnostics'/(name+'.json')
    if output.exists():
        receipt=h.read(receipt_path);assert h.sha(output)==receipt['prepared_npz_sha256'];return receipt
    episode = SOURCE/'episodes'/name;receipt=h.read(episode/'completion.json')
    assert receipt['status']=='passed'
    assets=verified_assets(SOURCE,row,receipt)
    metadata=json.loads(assets['baseline/report.json'])['metadata']
    assert metadata['gripper_threshold']['close_ratio']==.90
    base,manifest=h.paths_for(name)
    geometry=h.load_npz(base/'geometry/geometry.npz')
    raw=h.load_npz(episode/'baseline/actions_marker_raw.npz')
    target=h.load_npz(episode/'optimized/actions_marker_optimized.npz')
    signals=h.load_npz(episode/'baseline/gripper_threshold_signals.npz')
    converted=base/'converted'/name
    records=[json.loads(line) for line in (converted/'frames.jsonl').read_text().splitlines() if line.strip()]
    for data in (geometry,target,signals):np.testing.assert_array_equal(data['frame_index'],raw['frame_index'])
    head=h.DEFAULT_OUTPUT/'episodes'/name/'humanego/head'
    if not head.is_dir():head=Path(manifest['humanego_head'])
    head_meta=h.read(head/'metadata.json')
    expected_hash=trusted_hash(name)
    assert h.read(converted/'metadata.json')['hdf5_conversion']['source_sha256']==expected_hash
    packet,depth_hash=depth_packet(name,base,records,expected_hash,args)
    for key in ('frame_index','head_image_timestamp_ns'):np.testing.assert_array_equal(packet[key],raw[key])
    n=len(raw['frame_index']);assert head_meta['frames_processed']==n and n==row['frames']
    depth=packet['depth'].copy();rgb=np.empty((n,180,320,3),np.uint8);masks=np.empty((n,180,320),np.uint8)
    visual_hashes={}
    for index in range(n):
        folder=head/'frames'/f'{index:06d}'
        image_path=folder/'rgb_WoArm.png';mask_path=folder/'mask_arm_dilated.png'
        image=cv2.imread(str(image_path));mask=cv2.imread(str(mask_path),cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:raise ValueError('Missing head image/mask: '+str(folder))
        assert image.shape==(720,1280,3) and mask.shape==(720,1280)
        rgb[index]=cv2.cvtColor(cv2.resize(image,(320,180),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        masks[index]=cv2.resize(mask,(320,180),interpolation=cv2.INTER_NEAREST)>0
        depth[index][masks[index]>0]=0.
        visual_hashes[str(image_path)]=h.sha(image_path);visual_hashes[str(mask_path)]=h.sha(mask_path)
    camera_state,transforms=encode_camera(geometry['T_head_marker'])
    state=np.asarray(raw['action'],np.float32).copy()
    # Observation grasp uses the hysteresis state before the two offline label filters.
    state[:,9]=signals['grasp_state_raw']
    valid=raw['action_valid'] & target['action_valid'] & geometry['head_marker_valid'] & signals['grasp_valid']
    valid &= np.isfinite(state).all(1) & np.isfinite(camera_state).all(1)
    meta=dict(target_version=VERSION,close_threshold=.90,reopen_threshold=1.,
        coordinate_frame='desk_marker',controlled_frame='grasp_center_not_flange',position_units='metres',
        target_variant='validated pickplace optimized; rejected blocks preserve baseline',
        current_state_same_frame=True,current_state_causal=False,state_uses_future_frames=True,
        offline_observation_reason='NN_v5 hand fits and calibrated camera trajectories have offline temporal regularization; these are demonstration-state proxies, not live robot feedback.',
        observation_timing='same_frame',current_grasp='unfiltered causal hysteresis close<0.90,reopen>=1.0; resets on invalid measurement',
        target_uses_offline_future_frames=True,
        camera_state_definition='T_marker_head=inverse(T_head_marker); translation metres then R[:,:2].reshape(6)',
        visual_input='existing same-frame head HumanEgo RGB without synthetic gripper; matched removal mask zeros measured depth',
        depth_input='head left measured optical Z, nearest resize 180x320; 0.05<z<5m else zero; no filled depth',
        source_completion=str(episode/'completion.json'),source_completion_sha256=h.sha(episode/'completion.json'),
        source_capture_sha256=expected_hash,source_depth_packet_sha256=depth_hash,
        source_geometry_sha256=h.sha(base/'geometry/geometry.npz'),
        source_target_sha256=h.sha(episode/'optimized/actions_marker_optimized.npz'))
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.partial.npz')
    np.savez_compressed(temporary,rgb=rgb,depth=depth,state_action10=state,target_action10=target['action'].astype(np.float32),
        camera_state9=camera_state,frame_index=raw['frame_index'],time_s=raw['time_s'],valid=valid,
        head_image_timestamp_ns=raw['head_image_timestamp_ns'],T_marker_head=transforms,arm_removal_mask=masks,
        metadata_json=np.asarray(json.dumps(meta,ensure_ascii=False,allow_nan=False)))
    read_rgb_episode(temporary,[180,320],VERSION,True,allow_offline_observations=True)
    output_receipt=dict(status='passed',episode=name,frames=n,valid_frames=int(valid.sum()),
        invalid_frames=raw['frame_index'][~valid].tolist(),prepared_path=str(output),prepared_npz_sha256=h.sha(temporary),
        source_target_sha256=meta['source_target_sha256'],source_completion_sha256=meta['source_completion_sha256'],
        depth_packet_sha256=depth_hash,source_image_mask_sha256=visual_hashes,
        camera_transform_inverse_verified=True,measured_depth_only=True,depth_mask_matches_rgb=True)
    temporary.replace(output);h.write(receipt_path,output_receipt)
    return output_receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--control-socket',default='/tmp/humanego1110-control.sock')
    args=parser.parse_args();cv2.setNumThreads(1)
    readiness=h.read(VIEWER/'final_readiness.json');assert readiness['status']=='passed' and readiness['ready']==48
    rows=[row for row in h.read(VIEWER/'index.json')['episodes'] if row.get('status')=='complete']
    split=make_rgb_split([row['episode'] for row in rows],7,[38,5,5]);h.write(args.output/'split.json',split)
    report=dict(status='preparing',target_version=VERSION,source=str(SOURCE),close_threshold=.90,
        camera_names=['head_left'],image_size=[180,320],split_counts={k:len(v) for k,v in split.items()},
        episodes=[],failed=[],excluded_episodes=h.read(VIEWER/'review_exclusions.json')['episodes'],
        started_utc=h.now(),code_sha256={str(p):h.sha(p) for p in [Path(__file__),ROOT/'scripts/extract_lemon_head_depth.py']})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(prepare_one,row,args):row['episode'] for row in rows}
        for future in as_completed(futures):
            try:report['episodes'].append(future.result())
            except Exception as error:
                traceback.print_exc();report['failed'].append(dict(episode=futures[future],error=repr(error)))
            h.write(args.output/'preparation_report.json',report)
            print(json.dumps(dict(prepared=len(report['episodes']),failed=len(report['failed']),episode=futures[future])),flush=True)
    assert not report['failed'] and len(report['episodes'])==48,report['failed']
    assert sum(row['frames'] for row in report['episodes'])==7579
    report.update(status='passed',completed_utc=h.now(),total_frames=7579,
                  valid_frames=sum(row['valid_frames'] for row in report['episodes']))
    h.write(args.output/'preparation_report.json',report)


if __name__=='__main__':main()
