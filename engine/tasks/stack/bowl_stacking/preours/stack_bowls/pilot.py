"""Sampled-frame geometry replay for HEAD-only recordings."""
import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from bowls import NAMES, LOWER, UPPER, observe_capture
from geometry import detect, marker_pose
from distractors import KINDS, fit_distractors
from scene import WALL_M, BowlScene, build, drop_control


def from_native(source, output):
    camera_records, frame_indices, timestamps, images, camera_poses, object_poses, valid = ([] for _ in range(7))
    references = []
    with np.load(source, allow_pickle=False) as capture:
        for i in range(3):
            metadata = json.loads(str(capture[f'{i}_metadata']))
            camera = metadata['cameras']['head']
            left = capture[f'{i}_head_left_rgb']
            right = capture[f'{i}_head_right_rgb']
            depth = capture[f'{i}_head_depth_m']
            records = [json.loads(row) for row in capture[f'{i}_records']]
            transforms, error = detect(zip(left,right),camera)
            pose, tag_source, relation, evidence = marker_pose(transforms)
            camera_marker = np.linalg.inv(pose)
            K = np.array(camera['left']['K'])
            objects, observed, details = observe_capture(zip(left,depth), camera_marker, K, radii=(.062, .063))
            initial = np.stack([np.median(objects[:5,k,:3,3][observed[:5,k]],axis=0) for k in (LOWER, UPPER)])
            references.append(initial)
            props=fit_distractors(zip(left[:5],depth[:5]),camera_marker[:5],K)
            selected = [{key:(value.tolist() if isinstance(value,np.ndarray) else value)
                         for key,value in item.items()} if item is not None else None
                        for frame in details for item in frame]
            finite_error = error[np.isfinite(error)]
            name = metadata['session_id']
            camera_records.append(dict(episode=name, K=K.tolist(), calibration=evidence, relation=relation.tolist(),
                                       initial_rim_centers_m=initial.tolist(), detections=selected,
                                       distractors=props, frames=tag_source.tolist(), tag_reprojection_p95_px=float(np.percentile(finite_error,95))))
            frame_indices.append([row['index'] for row in records])
            timestamps.append([row['head']['image_timestamp_ns'] for row in records])
            images.append(np.stack([cv2.resize(frame,(640,360),interpolation=cv2.INTER_AREA) for frame in left]))
            camera_poses.append(camera_marker)
            object_poses.append(objects)
            valid.append(observed)
    np.savez_compressed(output, camera_metadata=np.asarray(json.dumps(camera_records)),
                        frame_index=frame_indices, timestamps_ns=timestamps,
                        rgb=images, marker_from_head=camera_poses, object_poses=object_poses,
                        object_valid=valid, initial_rim_centers=references)


def render(bundle, fixture, output, size_record, wall_m=WALL_M, upper_wall_m=None):
    output.mkdir(parents=True, exist_ok=False)
    diameter = float(size_record['tag_black_edge_m'])
    if not 0.05 <= diameter <= 0.20:
        raise ValueError('Expected a metric calibration tag edge between 50 and 200 mm')
    with np.load(bundle, allow_pickle=False) as data:
        camera_meta = json.loads(str(data['camera_metadata']))
        images, object_poses, valid = data['rgb'], data['object_poses'], data['object_valid']
        initial, head = data['initial_rim_centers'], data['marker_from_head']
        ids = data['frame_index']
        K = np.asarray(camera_meta[0]['K'])
        relation = np.asarray(camera_meta[0]['relation'])
        initial_pose = np.broadcast_to(np.eye(4),(2,4,4)).copy()
        initial_pose[:, :3,3] = initial[0]
        shapes = []
        for obj, color in zip((LOWER,UPPER),([.77,.81,.72],[.42,.62,.59])):
            radii = [entry['detections'][2*i+obj]['radius_m']
                     for entry in camera_meta for i in range(5) if entry['detections'][2*i+obj] is not None]
            shape = dict(name=NAMES[obj], radius_m=diameter/2, height_m=diameter/2,
                         rgb=color, sample_raw_estimate_radius_m=float(np.median(radii)),
                         sample_raw_estimate_height_m=float(np.median(initial[:,obj,2])))
            if obj==UPPER and upper_wall_m is not None:
                shape['wall_m']=upper_wall_m
            shapes.append(shape)
        props={name:dict(camera_meta[0]['distractors'][name]) for name in KINDS}
        for name,item in props.items():
            fitting=[entry['distractors'][name] for entry in camera_meta if name in entry['distractors']]
            item['visible_xy_span_m']=np.median([v['visible_xy_span_m'] for v in fitting],axis=0).tolist()
            item['height_p95_m']=float(np.median([v['height_p95_m'] for v in fitting]))
        scene_meta=build(fixture, output/'scene', head[0,0], K, relation, initial_pose, shapes, props, size_record,
                         wall_m=wall_m)
        preview = BowlScene(output/'scene')
        side_renderer = mujoco.Renderer(preview.model,height=480,width=640)
        try:
            geometry_control = drop_control(preview)
            sample_rows = []
            for slot, entry in enumerate(camera_meta):
                episode = entry['episode']
                side_frames = []
                lower_pose = np.eye(4)
                lower_pose[:3,3] = initial[slot, LOWER]
                lower_pose[2,3] = shapes[LOWER]['height_m']
                preview.set_distractors(entry['distractors'])
                for i, frame in enumerate(ids[slot]):
                    have_head = bool(np.isfinite(head[slot,i]).all())
                    if not have_head:
                        continue
                    poses = object_poses[slot,i].copy()
                    observed = valid[slot,i].copy()
                    poses[LOWER] = lower_pose
                    poses[UPPER,2,3] = shapes[UPPER]['height_m']+max(0.,poses[UPPER,2,3]-initial[slot,UPPER,2])
                    display = np.array([True, observed[UPPER]])
                    preview.camera('head',head[slot,i],np.asarray(entry['K']))
                    preview.objects(poses,display)
                    preview.gripper(None,False)
                    raw = cv2.resize(images[slot,i], (320,180),interpolation=cv2.INTER_AREA)
                    left = preview.rgb('head')
                    side_renderer.update_scene(preview.data,camera='side')
                    right_native = side_renderer.render()
                    side_scaled = cv2.resize(right_native,(240,180),interpolation=cv2.INTER_AREA)
                    right = cv2.copyMakeBorder(side_scaled,0,0,40,40,cv2.BORDER_CONSTANT)
                    # Output the original HEAD, simulation at the same pose, and the virtual right view.
                    compare = np.concatenate((raw,left,right),axis=1)
                    msg = f'HEAD {frame} | same-pose simulation | right simulation'
                    cv2.putText(compare,msg,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(19,19,19),3,cv2.LINE_AA)
                    cv2.putText(compare,msg,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                    sample_rows.append(dict(episode=episode,frame=int(frame),head_source=entry['frames'][i],
                        observed_lower=bool(observed[LOWER]),observed_upper=bool(observed[UPPER]),
                        lower_visual_pose_from_initial_head_measurements=True))
                    side_frames.append(compare)
                mosaic = np.vstack(side_frames)
                if not cv2.imwrite(str(output/f'head_replay_{slot+1}.jpg'),mosaic[:,:,::-1]):
                    raise OSError('Could not write replay preview')
        finally:
            side_renderer.close()
            preview.close()
        report = dict(status='sampled_geometry_replay',cameras_acquired=['head'],
                      trials_no_policy=True,capture_count=len(camera_meta),sampled_frames=len(sample_rows),
                      bowl_shapes=shapes,bowl_size_reference=size_record,distractors=scene_meta['distractors'],
                      bowl_collision_parameters=scene_meta['bowl_collision_parameters'],gravity_nesting_control=geometry_control,
                      bowl_observation_counts={name:int(valid[:,:,k].sum()) for k,name in enumerate(NAMES)},
                      rows=sample_rows,camera_calibration=camera_meta)
    (output/'pilot.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('status','capture_count','sampled_frames','bowl_shapes',
                                               'gravity_nesting_control','bowl_observation_counts')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native',type=Path)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--fixture',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--bowl-size-reference',type=Path)
    parser.add_argument('--wall-mm',type=float,default=WALL_M*1000)
    parser.add_argument('--upper-wall-mm',type=float)
    args=parser.parse_args()
    if args.native:
        from_native(args.native,args.bundle)
    else:
        if args.bowl_size_reference is None:
            parser.error('--bowl-size-reference is required for a scene build')
        render(args.bundle,args.fixture,args.out,json.loads(args.bowl_size_reference.read_text()),wall_m=args.wall_mm/1000,
               upper_wall_m=None if args.upper_wall_mm is None else args.upper_wall_mm/1000)
