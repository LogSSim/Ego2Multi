"""Same-frame metric object inputs, independent of hands, actions and future frames."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np

from lemon_multiview_data import sha, write_json, save_archive
from segment_pickplace_targets import SemanticSegmenter, points_from_mask, ring_interior, plane_center


VERSION = 'same_frame_marker_objects_v1'


def ring_center_on_marker_plane(pixel, K, T_camera_marker):
    """Intersect the measured ring-center ray with the printed marker's table."""
    camera_marker = np.asarray(T_camera_marker, np.float64)
    marker_camera = np.linalg.inv(camera_marker)
    direction = marker_camera[:3,:3] @ np.linalg.solve(K,np.r_[pixel,1.])
    origin = marker_camera[:3,3]
    if abs(direction[2]) < 1e-6:
        raise ValueError('Ring center ray is parallel to the marker tabletop')
    distance = -origin[2] / direction[2]
    if not .15 < distance < 2.5:
        raise ValueError('Ring/tabletop intersection is behind or outside the camera range')
    position_marker = origin + distance * direction
    position_marker[2] = 0.
    return camera_marker[:3,:3] @ position_marker + camera_marker[:3,3]


class ObjectPositionEstimator:
    """Current raw left RGB + optical depth -> lemon/ring XYZ6 and validity2."""
    def __init__(self, device='cuda:0', cache_dir=None):
        self.segmenter = SemanticSegmenter(device, cache_dir=cache_dir)
        snapshot = Path(self.segmenter.provenance['detector_snapshot'])
        self.segmenter.provenance['dino_model_sha256'] = sha(snapshot/'model.safetensors')

    def estimate(self, rgb, depth, K, T_camera_marker):
        positions = np.zeros((2, 3), np.float32)
        flags = np.zeros(2, bool)
        diagnostics, masks = [], []
        if not np.isfinite(T_camera_marker).all():
            return positions.ravel(), flags, [{'error':'marker_pose_invalid'}] * 2, [None, None]
        inverse = np.linalg.inv(T_camera_marker)
        engine = self.segmenter
        autocast = engine.torch.autocast('cuda', dtype=engine.torch.bfloat16) if engine.device.startswith('cuda') else nullcontext()
        with engine.torch.inference_mode(), autocast:
            engine.predictor.set_image(rgb)
        for target, prompt in enumerate(['yellow lemon.', 'blue ring. blue hoop.']):
            mask, information = None, dict(target='lemon' if target == 0 else 'ring', valid=False)
            try:
                mask, evidence = engine.segment(rgb, prompt, reuse_image_embedding=True)
                information['segmentation'] = evidence
                if evidence['detector_confidence'] < (.30 if target == 0 else .25):
                    raise ValueError('Low semantic detection confidence')
                if not np.isfinite(evidence['sam_confidence']) or evidence['sam_confidence'] < .70:
                    raise ValueError('Low segmentation confidence')
                region = cv2.erode(mask, np.ones((3, 3), np.uint8))
                if target == 0:
                    # Restrict the surface reference to visible yellow pixels,
                    # avoiding a hand/robot merged into an occluded lemon mask.
                    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
                    yellow = cv2.inRange(hsv, (18, 70, 50), (45, 255, 255))
                    region &= yellow
                    points, quality = points_from_mask(depth, region, K)
                    information['depth_quality'] = quality
                    if quality['valid_depth_fraction'] < .35 or quality['depth_mad_m'] > .025:
                        raise ValueError('Depth support or dispersion failed')
                    point = np.median(points, axis=0)
                else:
                    _, ellipse = ring_interior(mask)
                    information['ring_interior'] = ellipse
                    point = ring_center_on_marker_plane(ellipse['center_px'],K,T_camera_marker)
                    information['plane'] = dict(method='current ring ellipse ray intersected with marker z=0 tabletop',
                                                ring_on_marker_tabletop_assumption=True)
                position = inverse[:3, :3] @ point + inverse[:3, 3]
                if not np.isfinite(position).all() or np.max(np.abs(position)) > 3:
                    raise ValueError('Invalid marker-frame object position')
                positions[target], flags[target] = position, True
                information.update(valid=True, position_marker_m=position.tolist())
            except ValueError as error:
                information['error'] = str(error)
            diagnostics.append(information)
            masks.append(mask)
        return positions.ravel(), flags, diagnostics, masks


def episode(source, output, name, estimator, *, workers=2):
    converted = source / 'converted' / name
    records = [json.loads(x) for x in (converted / 'frames.jsonl').read_text().splitlines()]
    metadata = json.loads((converted / 'metadata.json').read_text())
    native_report = json.loads((source / 'geometry' / name / 'report.json').read_text())
    expected = {row['file']:row['sha256'] for row in native_report['source_frame_sha256']}
    directories = {role:output / role / name for role in ['head', 'fix']}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    identity = dict(version=VERSION, episode=name,
                    estimator_code_sha256=sha(Path(__file__)),
                    segmentation_code_sha256=sha(Path(__file__).with_name('segment_pickplace_targets.py')),
                    geometry_sha256=sha(source/'geometry'/name/'head/geometry.npz'),
                    source_records_sha256=sha(converted/'frames.jsonl'))
    if all((d/'receipt.json').exists() for d in directories.values()):
        receipts = [json.loads((d/'receipt.json').read_text()) for d in directories.values()]
        for role, receipt in zip(directories, receipts):
            if receipt['identity'] != identity or sha(directories[role]/'conditions.npz') != receipt['sha256']:
                raise ValueError('Existing object conditions differ from current sources')
        return receipts
    with np.load(source/'geometry'/name/'head/geometry.npz',allow_pickle=False) as z:
        transforms = {'head':z['T_head_marker'].copy(),
                      'fix':np.broadcast_to(z['T_fix_marker'], (len(records),4,4)).copy()}
        np.testing.assert_array_equal(z['frame_index'], [r['index'] for r in records])
    arrays = {role:dict(object_position6=np.zeros((len(records),6),np.float32),
                        object_valid2=np.zeros((len(records),2),bool),
                        frame_index=np.asarray([r['index'] for r in records],np.int64),
                        camera_image_timestamp_ns=np.asarray([r[role]['image_timestamp_ns'] for r in records],np.int64))
              for role in directories}
    reports = {role:[] for role in directories}
    # Preview selection is independent of future actions/phase annotations.
    preview_rows = set(np.linspace(0,len(records)-1,9).round().astype(int).tolist())

    def read(item):
        index, record = item
        path = converted / record['file']
        if sha(path) != expected[record['file']]:
            raise ValueError('Raw source frame differs from marker processing receipt: '+str(path))
        with np.load(path,allow_pickle=False) as z:
            data = {role:(z[role+'_left_rgb'].copy(),z[role+'_depth_m'].copy()) for role in directories}
        return index, data

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Bounded prefetch retains chronological order without buffering a
        # complete recording's raw RGB-D while the GPU processes one frame.
        iterator = iter(enumerate(records))
        pending = deque()
        for _ in range(workers * 2):
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(read, item))
        while pending:
            index, data = pending.popleft().result()
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(read, item))
            for role, directory in directories.items():
                rgb, depth = data[role]
                K = np.asarray(metadata['cameras'][role]['left']['K'])
                position, flags, evidence, masks = estimator.estimate(rgb,depth,K,transforms[role][index])
                arrays[role]['object_position6'][index] = position
                arrays[role]['object_valid2'][index] = flags
                reports[role].append(dict(frame_index=int(records[index]['index']), targets=evidence))
                if index in preview_rows:
                    overlay = rgb.copy()
                    for target, mask in enumerate(masks):
                        color = (255,170,0) if target == 0 else (30,180,255)
                        if mask is not None:
                            inside=mask>0
                            overlay[inside]=(.65*overlay[inside]+.35*np.asarray(color)).astype(np.uint8)
                        if flags[target]:
                            point=transforms[role][index][:3,:3]@position.reshape(2,3)[target]+transforms[role][index][:3,3]
                            pixel=K@point;uv=tuple(np.rint(pixel[:2]/pixel[2]).astype(int))
                            cv2.drawMarker(overlay,uv,color,cv2.MARKER_CROSS,18,2)
                        label=('lemon' if target==0 else 'ring')+(': valid' if flags[target] else ': MISSING')
                        cv2.putText(overlay,label,(16,30+target*30),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                    cv2.imwrite(str(directory/f'frame_{index:06d}.jpg'),cv2.cvtColor(cv2.resize(overlay,(640,360)),cv2.COLOR_RGB2BGR))
            if index % 30 == 0 or index == len(records)-1:
                print(json.dumps(dict(episode=name,row=index+1,frames=len(records),elapsed_s=round(time.monotonic()-started,2))),flush=True)
    receipts=[]
    for role,directory in directories.items():
        description=dict(identity,camera_role=role,coordinate_frame='desk_marker',
                         positions_same_frame=True,positions_use_future_frames=False,
                         object_definition=['visible_yellow_lemon_surface_median','ring_ellipse_center_on_marker_z0_tabletop'],
                         ring_on_marker_tabletop_assumption=True,
                         invalid_position_storage='zero metres with validity=false; normalize to zero at model input',
                         actions_used_for_detection=False, held_or_interpolated_positions=False,
                         provenance=estimator.segmenter.provenance)
        arrays[role]['metadata_json']=np.asarray(json.dumps(description))
        checksum=save_archive(directory/'conditions.npz',arrays[role])
        receipt=dict(identity=identity,sha256=checksum,status='passed',camera_role=role,frames=len(records),
                     valid_counts=arrays[role]['object_valid2'].sum(0).tolist(),
                     valid_fraction=arrays[role]['object_valid2'].mean(0).tolist(),
                     preview_frames=sorted(preview_rows),elapsed_s=time.monotonic()-started,
                     completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(directory/'receipt.json',receipt)
        (directory/'diagnostics.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in reports[role]))
        receipts.append(receipt)
    return receipts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',nargs='*')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    estimator=ObjectPositionEstimator(args.device)
    names=args.episodes or sorted(p.name for p in (args.source/'converted').glob('episode_*'))
    for name in names:episode(args.source,args.output,name,estimator)


if __name__=='__main__':
    main()
