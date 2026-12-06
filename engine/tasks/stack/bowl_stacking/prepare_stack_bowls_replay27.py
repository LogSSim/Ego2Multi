"""Build HEAD observations from the 27 successful 240 ms palm-follow replays."""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from humanego_head_1118_data import strict_starts
from new_skill_1118_remote_runtime import read, sha, write
from preprocess.EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig, render_virtual_gripper


SOURCE = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
REPLAY = SOURCE/'calibration120_wall4p5mm/palm_follow_replay/fixed_lower/gripper_hardware_sweep/baseline'
RAW = Path('/opt/ego2multi/workspace/data/humanego/stack_bowls_20261130')
OUTPUT = SOURCE/'replay27_lemon_20261201'
CODE = Path('/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130')
EXPECTED_SHA = 'e189822b76954f470650b628da19d570a73c1bcd29953a2f6a694e98718a27f3'
HORIZON = 50
SEED = 251125
RECIPE = 'stack_bowls_head_palm_follow_v1'
RGB_CONFIG = CleanRGBConfig(protected_object_prompt='turquoise bowl . pale bowl . blue mug . grapes . AprilTag .')


def load(path):
    return json.loads(path.read_text())


def catalog():
    path = REPLAY/'summary.json'
    summary = load(path)
    scene_digest = sha(REPLAY/'scene/scene.xml')
    if (sha(path) != EXPECTED_SHA or summary['episodes'] != 50 or summary['success'] != 27
            or summary['close_ramp_ms'] != 240 or summary['scene_sha256'] != scene_digest):
        raise ValueError('Expected the 27-success HEAD replay with the original pads and 240 ms closure')
    selected = {}
    starts, offsets = [], []
    for row in summary['rows']:
        result = row['result']
        if not result['success']:
            continue
        name = row['episode']
        a, b = result['first_source_row'], result['exclusive_stop_row']
        action_path = REPLAY/'actions'/name/'actions_marker_ours.npz'
        track_path = REPLAY/'object_tracks'/f'{name}.npz'
        action, track = read(action_path), read(track_path)
        trace_path = REPLAY/'physical_replay'/f'{name}.npz'
        trace = read(trace_path)
        assert name not in selected and result['complete_grasp_cycle'] and result['lifted']
        assert result['scene_xml_sha256']==scene_digest
        assert sha(action_path)==result['source_actions_sha256']
        assert sha(track_path)==result['object_track_sha256']
        assert load(RAW/name/'head_verified.json')['cameras']==['head']
        assert json.loads(str(action['metadata_json']))['recipe_id']==RECIPE
        np.testing.assert_array_equal(trace['source_T_marker_grasp'],action['T_marker_grasp'])
        np.testing.assert_array_equal(trace['source_grasp_state'],action['grasp_state'])
        np.testing.assert_array_equal(trace['source_head_image_timestamp_ns'],action['head_image_timestamp_ns'])
        np.testing.assert_array_equal(trace['frame_index'],action['frame_index'])
        np.testing.assert_array_equal(track['head_image_timestamp_ns'],action['head_image_timestamp_ns'])
        valid = np.isfinite(trace['qpos']).all(axis=1)
        np.testing.assert_array_equal(np.flatnonzero(valid),np.arange(a,b))
        assert action['action_valid'][a:b].all() and action['grasp_state'][a]==action['grasp_state'][b-1]==0
        rows = np.flatnonzero(strict_starts(valid,action['frame_index'],action['head_image_timestamp_ns'],HORIZON))
        if not len(rows):
            raise ValueError(f'No supervised action windows in the successful span at {name}')
        close = a + int(np.flatnonzero(action['grasp_state'][a:b])[0])
        seen = np.flatnonzero(track['object_valid'][:close,1])
        if len(seen):
            hand = action['T_marker_grasp'][close]
            upper = track['T_marker_object'][seen[-1],1,:3,3]
            offsets.append(hand[:3,:3].T@(upper-hand[:3,3]))
        starts.append((name,trace['initial_objects'][:,:2,3],action['T_marker_grasp'][a]))
        selected[name] = dict(first=a,stop=b,close=close,windows=len(rows),frames=b-a,
                              action_sha256=result['source_actions_sha256'],
                              track_sha256=result['object_track_sha256'],trace_sha256=sha(trace_path))
    names = sorted(selected)
    assert len(names)==27 and len(offsets)>=10
    geometry = np.stack([initial for _,initial,_ in starts])
    lower = np.median(geometry[:,0],axis=0)
    upper = geometry[:,1]
    bounds = np.quantile(upper,[.05,.95],axis=0)
    assert (np.ptp(bounds,axis=0)>=.012).all()
    hands = np.stack([initial for _,_,initial in starts])
    reference = int(np.argmin(np.linalg.norm(hands[:,:3,3]-np.median(hands[:,:3,3],axis=0),axis=1)))
    random = np.random.default_rng(SEED)
    candidates = random.uniform(*bounds,size=(3000,2))
    gap = np.linalg.norm(candidates[:,None]-upper,axis=-1).min(axis=1)
    keep = (gap>=.004)&(np.linalg.norm(candidates-lower,axis=1)>.128)
    test_xy = candidates[keep][:100]
    assert len(test_xy)==100 and len(np.unique(test_xy,axis=0))==len(test_xy)
    diagnostic = sorted(names,key=lambda n:(selected[n]['windows'],n))[len(names)//2]
    split = dict(train=names,validation=[],diagnostic=[diagnostic])
    receipt = dict(status='verified',cameras=['head'],count=len(names),source_summary=str(path),
                   source_summary_sha256=EXPECTED_SHA,scene_sha256=scene_digest,
                   capture_recipe=RECIPE,close_ramp_ms=240,split=split,captures=selected,
                   windows=sum(selected[n]['windows'] for n in names),frames=sum(selected[n]['frames'] for n in names))
    write(OUTPUT/'selection.json',receipt)
    write(OUTPUT/'training_dataset/split.json',split)
    write(OUTPUT/'reset_geometry.json',dict(upper_xy_bounds=bounds,lower_xy=lower,initial_grasp=hands[reference],
          reference_recording=starts[reference][0],test_placements_xy=test_xy,
          nearest_training_upper_mm=1000*float(gap[keep][:100].min()),reset_seed=SEED,
          inputs='the 27 selected training replays'))
    write(OUTPUT/'closing_offset.json',dict(offset_tcp_m=np.median(offsets,axis=0),samples=len(offsets)))
    for name, target in dict(actions=REPLAY/'actions',object_tracks=REPLAY/'object_tracks',
                             calibration=SOURCE/'calibration.simulation.json').items():
        alias = OUTPUT/name
        if not alias.is_symlink():
            alias.symlink_to(target.resolve(),target_is_directory=target.is_dir())
        assert alias.resolve()==target.resolve()
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('split','captures')}),flush=True)


def state_matches(old,new,row):
    return bool(old['action_valid'][row] and np.array_equal(old['action'][row],new['action'][row]))


def prepare_capture(name,info,engine):
    parent = OUTPUT/'training_dataset/sessions'/name
    path = OUTPUT/'observations'/f'{name}.h5'
    receipt = parent/'receipt.json'
    if receipt.is_file() and path.is_file():
        cached = load(receipt)
        if cached['selection']==info and cached['sha256']==sha(path):
            return Counter(windows=cached['windows'],redrawn=cached['redrawn'])
    source_path = SOURCE/'observations'/f'{name}.h5'
    source_dir = SOURCE/'training_dataset/sessions'/name
    source_receipt = load(source_dir/'receipt.json')
    action_path = REPLAY/'actions'/name/'actions_marker_ours.npz'
    before = read(SOURCE/'actions'/name/'actions_marker_ours.npz')
    action = read(action_path)
    assert sha(action_path)==info['action_sha256']
    assert source_receipt['source_camera']=='head' and source_receipt['sha256']==sha(source_path)
    assert source_receipt['object_track_sha256']==info['track_sha256']
    a,b = info['first'],info['stop']
    frames = len(action['frame_index'])
    valid = np.zeros(frames,bool)
    valid[a:b] = True
    starts = strict_starts(valid,action['frame_index'],action['head_image_timestamp_ns'],HORIZON)
    assert starts.sum()==info['windows']
    target_rgb = path.with_suffix('.partial.h5')
    counts = Counter(windows=int(starts.sum()),redrawn=0)
    with h5py.File(source_path,'r') as source,h5py.File(target_rgb,'w') as dest:
        for name_field,action_field in (('frame_index','frame_index'),('head_image_timestamp_ns','head_image_timestamp_ns'),
                                         ('T_marker_grasp','T_marker_grasp'),('grasp_state','grasp_state')):
            np.testing.assert_array_equal(source[name_field][:],before[action_field])
        for field in ('rgb','rgb_raw','depth_mm','K','T_marker_head','frame_index','head_image_timestamp_ns',
                      'grasp_state','object_poses','object_valid'):
            source.copy(field,dest)
        h = dest['rgb']
        intrinsics = source['K'][:]
        for row in range(a,b):
            folder = Path('preprocess/all_data')/f'{row:05d}'
            old_label = source_dir/folder/'training_data.json'
            label = load(old_label)
            current = parent/folder
            current.mkdir(parents=True,exist_ok=True)
            if state_matches(before,action,row):
                image = Path(label['obs']['rgb_WoArm_WArmObjKpts_path'])
                assert image.is_file() and image.is_relative_to(source_dir)
            else:
                if engine is None:
                    raise ValueError(f'Missing RGB cleaner for changed gripper pose in {name} frame {row}')
                raw = source['rgb_raw'][row]
                if counts['redrawn']==0:
                    print(f'{name} redrawing from source row {row}',flush=True)
                body,_ = engine.segment(raw,'human')
                protection,_ = engine.segment(raw,'human',protect_objects=True,reuse_image_embedding=bool(body.any()))
                clean,_ = engine.inpaint(raw,body,protection)
                clean,_ = render_virtual_gripper(clean,action['action'][row],intrinsics,
                      source['T_marker_head'][row],np.eye(4),RGB_CONFIG)
                h[row] = clean
                image = current/'rgb_WoArm_WArmObjKpts.png'
                if not cv2.imwrite(str(image),clean[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3]):
                    raise OSError(image)
                counts['redrawn'] += 1
            metadata = label['metadata']
            assert metadata['original_frame_index']==int(action['frame_index'][row])
            assert metadata['image_timestamp_ns']==int(action['head_image_timestamp_ns'][row])
            metadata.update(complete_valid_future_steps=HORIZON if starts[row] else 0,
                            recipe_id=RECIPE,is_finished=int(row==b-1))
            label['entities']['hands'] = dict(left=dict(T_hand_to_world=action['T_marker_grasp'][row],
                                                       grasp=int(action['grasp_state'][row])))
            label['obs'].update(rgb_path=str(image),rgb_WoArm_WArmObjKpts_path=str(image))
            write(current/'training_data.json',label)
        for field,value in dict(T_marker_grasp=action['T_marker_grasp'],action_valid=valid,
                                rows=np.flatnonzero(starts)).items():
            dest.create_dataset(field,data=value)
        dest.attrs.update(source.attrs)
        dest.attrs.update(first_source_row=a,finished_source_row=b-1,source_actions_sha256=info['action_sha256'])
    target_rgb.replace(path)
    write(receipt,dict(episode=name,source_camera='head',frames=int(valid.sum()),sha256=sha(path),selection=info,
                       source_rgb_sha256=source_receipt['sha256'],object_track_sha256=info['track_sha256'],
                       inpaint_providers=engine.inpainter.get_providers(),**counts))
    return counts


def assemble():
    selection = load(OUTPUT/'selection.json')
    split = selection['split']
    receipts = {}
    for name in split['train']:
        receipt = load(OUTPUT/'training_dataset/sessions'/name/'receipt.json')
        if (receipt['source_camera']!='head' or receipt['selection']!=selection['captures'][name]
                or receipt['sha256']!=sha(OUTPUT/'observations'/f'{name}.h5')):
            raise ValueError(f'Invalid complete input {name}')
        receipts[name] = receipt
    dataset = OUTPUT/'training_dataset'
    assert set(x.name for x in (dataset/'sessions').iterdir())==set(split['train'])
    assert sum(row['windows'] for row in receipts.values())==selection['windows']
    write(dataset/'dataset.json',dict(status='passed',cameras=['head'],episodes=len(receipts),split=split,
                                     frames=selection['frames'],captures=receipts))
    write(OUTPUT/'validation.json',dict(status='passed',camera_episodes=len(receipts),cameras=['head']))
    write(OUTPUT/'baseline_config.json',dict(output=str(OUTPUT/'baselines'),prepared=str(dataset),processed=str(OUTPUT),
                expected_camera_episodes=len(receipts),horizon=HORIZON,epochs=400,seed=7,
                checkpoint_selection='final_ema',source_recipe=RECIPE,
                episodes=split['train'],selection_sha256=sha(OUTPUT/'selection.json')))
    print(json.dumps(dict(status='prepared',episodes=len(receipts),windows=selection['windows'],
                          redrawn=sum(row['redrawn'] for row in receipts.values()))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('catalog','prepare','assemble'))
    p.add_argument('--worker',type=int,default=0)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--cpu-inpaint',action='store_true')
    p.add_argument('--device',default='cuda',choices=('cuda','cpu'))
    args = p.parse_args()
    cv2.setNumThreads(1)
    assert OUTPUT.resolve()==OUTPUT
    OUTPUT.mkdir(exist_ok=True)
    if args.phase=='catalog':
        (OUTPUT/'training_dataset').mkdir(exist_ok=True)
        (OUTPUT/'observations').mkdir(exist_ok=True)
        catalog()
    elif args.phase=='prepare':
        selection = load(OUTPUT/'selection.json')
        names = selection['split']['train'][args.worker::args.workers]
        if not names:
            raise ValueError('Empty preparation part')
        engine = CleanImageEngine.from_default(device=args.device,config=RGB_CONFIG,cache_dir=SOURCE/'perception/hub',threads=2)
        if args.cpu_inpaint:
            engine.inpainter.set_providers(['CPUExecutionProvider'])
        print(f'LaMa inpainting providers {engine.inpainter.get_providers()}',flush=True)
        for name in names:
            counts = prepare_capture(name,selection['captures'][name],engine)
            print(json.dumps(dict(episode=name,**counts)),flush=True)
    else:
        assemble()


if __name__ == '__main__':
    main()
