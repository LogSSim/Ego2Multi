"""Add the existing interactive RGB-D point-cloud review to marker results."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time
import traceback

import cv2
import h5py
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('legacy_marker_cloud',ROOT/'visualize/lemon_53_head/build.py')
legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)


def read(path):return json.loads(Path(path).read_text())


def load(path,fields=None):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in (fields or z.files)}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    q=path.with_name(path.name+f'.{os.getpid()}.tmp')
    q.write_text(json.dumps(legacy.plain(value),ensure_ascii=False,allow_nan=False,separators=(',',':')))
    q.replace(path)


def cloud_values(depth,rgb,K,skeleton,T_camera_marker,marker_valid,mask,local_points,scene_points):
    points,colors,pixels,local_count=legacy.sample(depth,rgb,K,skeleton,local_points,scene_points)
    if marker_valid:points=legacy.transform(np.linalg.inv(T_camera_marker),points)
    native_mask=cv2.resize(np.asarray(mask,np.uint8),(depth.shape[1],depth.shape[0]),interpolation=cv2.INTER_NEAREST)
    hidden=(native_mask[pixels[:,0],pixels[:,1]]>0).astype('u1')
    return points.astype('<f4'),colors,pixels.astype('<u2'),local_count,hidden


def verify_cloud(points,colors,pixels,hidden,depth,rgb,K,T_camera_marker,marker_valid,mask):
    rows,columns=pixels.T
    rays=np.c_[columns,rows,np.ones(len(rows))]@np.linalg.inv(K).T
    camera=rays*depth[rows,columns,None]
    expected=legacy.transform(np.linalg.inv(T_camera_marker),camera) if marker_valid else camera
    np.testing.assert_allclose(points,expected,atol=3e-7,rtol=0)
    np.testing.assert_array_equal(colors,rgb[rows,columns])
    mapped_rows=rows.astype(np.int64)*mask.shape[0]//depth.shape[0]
    mapped_columns=columns.astype(np.int64)*mask.shape[1]//depth.shape[1]
    np.testing.assert_array_equal(hidden,(mask[mapped_rows,mapped_columns]>0).astype('u1'))
    return float(np.abs(points-expected).max()) if len(points) else 0.


def gripper_segments(pose,state,valid,config=None):
    if not valid:return None
    config=config or dict(gripper_closed_m=0.,gripper_open_m=.085,gripper_finger_length_m=.08,gripper_root_depth_m=.08)
    half=config['gripper_closed_m' if state==1 else 'gripper_open_m']/2
    finger=config['gripper_finger_length_m'];root=config['gripper_root_depth_m']
    local=np.array([[0,-finger-root,0],[-half,-finger,0],[half,-finger,0],[-half,0,0],[half,0,0]])
    points=legacy.transform(pose,local)
    return points[np.array([[0,1],[0,2],[1,3],[2,4]])]


def image(path,rgb):
    if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,90]):raise IOError(path)


def prepare_role(out,name,role,source_receipt,source_stat,limits):
    view=out/'viewer'/role/name
    geometry_path=out/'geometry'/name/role/'geometry.npz'
    fit_path=out/'hand'/role/name/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz'
    normal_dir=out/'data'/role/'normal'/name;ours_dir=out/'data'/role/'ours'/name
    paths=dict(geometry=geometry_path,fit=fit_path,raw=normal_dir/'actions_marker_raw.npz',
               normal=normal_dir/'actions_marker_smoothed.npz',ours=ours_dir/'actions_marker_ours.npz',
               normal_rgbd=normal_dir/'rgbd.npz',ours_rgbd=ours_dir/'rgbd.npz')
    signature=dict(version=1,camera=role,source_hdf5_sha256=source_receipt['sha256'],
                   source_size=source_stat.st_size,source_mtime_ns=source_stat.st_mtime_ns,
                   local_points=limits[0],scene_points=limits[1],
                   inputs={key:legacy.sha(path) for key,path in paths.items()},
                   exporter_sha256=legacy.sha(Path(__file__)))
    destination=out/'pointcloud'/role/name;destination.mkdir(parents=True,exist_ok=True)
    report_path=destination/'validation.json'
    if report_path.exists():
        report=read(report_path)
        if report['signature']!=signature:raise RuntimeError('Point-cloud inputs changed; use a new output directory: '+str(destination))
        for file,digest in report['files'].items():
            if legacy.sha(destination/file)!=digest:raise RuntimeError('Published point-cloud asset changed: '+file)
        shutil.copyfile(ROOT/'skills/skill-marker/assets/pointcloud.html',destination/'viewer.html')
        return dict(cached=True,role=role,report=report,destination=destination)
    geometry=load(geometry_path);fit=load(fit_path)
    raw,normal,ours=[load(paths[key]) for key in ('raw','normal','ours')]
    normal_images=load(paths['normal_rgbd'],['rgb','arm_removal_mask','frame_index','metadata_json'])
    ours_images=load(paths['ours_rgbd'],['rgb','arm_removal_mask','frame_index','metadata_json'])
    ids=geometry['frame_index'];times=geometry['head_image_timestamp_ns']
    for data in (fit,raw,normal,ours,normal_images,ours_images):np.testing.assert_array_equal(data['frame_index'],ids)
    np.testing.assert_array_equal(fit['zed_image_timestamp_ns'],times)
    for data in (raw,normal,ours):np.testing.assert_array_equal(data['head_image_timestamp_ns'],times)
    np.testing.assert_array_equal(normal_images['arm_removal_mask'],ours_images['arm_removal_mask'])
    configs=[]
    for bundle in (normal_images,ours_images):
        metadata=json.loads(str(bundle['metadata_json']))
        if metadata['source_hdf5_sha256']!=source_receipt['sha256'] or metadata['camera_role']!=role:raise ValueError('RGB-D camera/source identity mismatch')
        configs.append(metadata['visual_preprocessing_contract']['config'])
    if configs[0]!=configs[1]:raise ValueError('normal and ours use different gripper dimensions')
    trajectory=load(normal_dir/'trajectory.npz')
    for data in (raw,normal,ours):np.testing.assert_array_equal(data['grasp_state'],trajectory['grasp_state'])
    (destination/'frames').mkdir(exist_ok=True)
    return dict(cached=False,role=role,destination=destination,signature=signature,geometry=geometry,fit=fit,
                raw=raw,normal=normal,ours=ours,normal_images=normal_images['rgb'],ours_images=ours_images['rgb'],
                masks=normal_images['arm_removal_mask'],trajectory=trajectory,review=read(view/'review.json'),gripper_config=configs[0],
                frames=[],files={},max_error=0.,point_count=0,masked_count=0)


def build_episode(out_string,raw_string,name,limits):
    cv2.setNumThreads(1)
    out=Path(out_string);raw_root=Path(raw_string);source=raw_root/name/'episode.hdf5'
    source_stat=source.stat();source_receipt=read(raw_root/name/'.transfer_verified.json')
    if source_stat.st_size!=source_receipt['bytes']:raise ValueError('Raw capture size differs from verified intake')
    roles=[prepare_role(out,name,role,source_receipt,source_stat,limits) for role in ('fix','head')]
    active=[r for r in roles if not r['cached']]
    if active:
        with h5py.File(source,'r') as store:
            metadata=json.loads(store.attrs['metadata_json']);records=[json.loads(x) for x in store['frames']]
            if metadata['status']!='completed' or int(store.attrs['committed_frames'])!=len(records):raise ValueError('Capture is incomplete')
            ids=np.array([r['index'] for r in records])
            for item in active:
                role=item['role'];camera=metadata['cameras'][role];K=np.asarray(camera['left']['K'],float)
                np.testing.assert_array_equal(item['geometry']['frame_index'],ids)
                np.testing.assert_array_equal(item['geometry']['head_image_timestamp_ns'],[r[role]['image_timestamp_ns'] for r in records])
                np.testing.assert_allclose(K,item['geometry']['K_head'],atol=1e-8)
                np.testing.assert_allclose(K,item['fit']['camera_matrix'],atol=1e-5)
                item.update(K=K,image_size=camera['left']['image_size'])
            for row,record in enumerate(records):
                for item in active:
                    role=item['role'];geometry=item['geometry'];destination=item['destination']
                    rgb=store['data/'+role+'_left_rgb'][row];depth=store['data/'+role+'_depth_m'][row]
                    skeleton=item['fit']['keypoints_camera_m_standard21'][row].copy()
                    if not item['fit']['valid'][row]:skeleton[:]=np.nan
                    T=geometry['T_head_marker'][row];valid=bool(geometry['head_marker_valid'][row]);mask=item['masks'][row,0]
                    points,colors,pixels,local_count,hidden=cloud_values(depth,rgb,item['K'],skeleton,T,valid,mask,*limits)
                    prefix=f'frames/{row:06d}';cloud=prefix+'.cloud.bin';hand_mask=prefix+'.mask.bin'
                    payload=points.tobytes()+colors.astype('u1').tobytes()
                    (destination/cloud).write_bytes(payload);(destination/hand_mask).write_bytes(hidden.tobytes())
                    np.save(destination/(prefix+'.pixels.npy'),pixels)
                    saved=(destination/cloud).read_bytes();n=len(points)
                    error=verify_cloud(np.frombuffer(saved,'<f4',count=3*n).reshape(n,3),
                                       np.frombuffer(saved,'u1',offset=12*n).reshape(n,3),pixels,
                                       np.fromfile(destination/hand_mask,'u1'),depth,rgb,item['K'],T,valid,mask)
                    item['max_error']=max(item['max_error'],error);item['point_count']+=n;item['masked_count']+=int(hidden.sum())
                    image(destination/(prefix+'.jpg'),rgb)
                    image(destination/(prefix+'.normal.jpg'),item['normal_images'][row,0])
                    image(destination/(prefix+'.ours.jpg'),item['ours_images'][row,0])
                    if not cv2.imwrite(str(destination/(prefix+'.mask.png')),(mask>0).astype('u1')*255):raise IOError('Mask PNG write failed')
                    for suffix in ('.cloud.bin','.mask.bin','.pixels.npy','.jpg','.normal.jpg','.ours.jpg','.mask.png'):
                        relative=prefix+suffix;item['files'][relative]=legacy.sha(destination/relative)
                    trajectory=item['trajectory'];state=int(item['normal']['grasp_state'][row])
                    frame=dict(row=row,index=int(record['index']),time_s=item['normal']['time_s'][row],
                               cloud=cloud,point_count=n,local_count=local_count,hand_mask=hand_mask,
                               cloud_frame='marker' if valid else role+'_uncalibrated',T_head_marker=T,
                               marker_valid=valid,skeleton=legacy.transform(np.linalg.inv(T),skeleton) if valid else skeleton,
                               rgb=prefix+'.jpg',clean=prefix+'.normal.jpg',gripper=prefix+'.ours.jpg',mask=prefix+'.mask.png',
                               grasp_state=state,grasp_valid=item['normal']['grasp_valid'][row],phase=trajectory['phase'][row],
                               review_required=bool(trajectory['review_required'][row] or item['ours']['xyz_unresolved_mask'][row]),
                               raw_current_state_valid=bool(item['raw']['action_valid'][row]),grippers={})
                    for key,source_key in (('raw','raw'),('baseline','normal'),('optimized','ours')):
                        data=item[source_key];pose=data['T_marker_grasp'][row]
                        frame[key]=pose if valid and data['pose_valid'][row] else None
                        frame['grippers'][key]=gripper_segments(pose,state,valid and bool(data['action_valid'][row]),item['gripper_config'])
                    item['frames'].append(frame)
                if row%50==0:print(json.dumps(dict(episode=name,row=row,frames=len(records))),flush=True)
        after=source.stat()
        if (source_stat.st_size,source_stat.st_mtime_ns,source_stat.st_ino)!=(after.st_size,after.st_mtime_ns,after.st_ino):raise RuntimeError('Source changed during point-cloud export')
    result=[]
    for item in roles:
        role=item['role'];destination=item['destination']
        if not item['cached']:
            geometry=item['geometry'];good=np.flatnonzero(geometry['head_marker_valid'])
            if not len(good):raise ValueError('No marker pose available for point-cloud review')
            report=dict(episode=name,camera=role,frames=len(item['frames']),fps=float(1/np.median(np.diff(item['normal']['time_s']))),K=item['K'],
                        image_size=item['image_size'],initial_T_head_marker=geometry['T_head_marker'][good[0]],
                        marker_id=int(geometry['reference_marker_id']),marker_size_m=float(geometry['marker_size_m']),
                        clean_ready=True,gripper_ready=True,optimized_ready=True,frames_data=item['frames'],
                        clean_video=f'../../../viewer/{role}/{name}/normal_left.mp4',
                        gripper_video=f'../../../viewer/{role}/{name}/ours_left.mp4',
                        comparison_video=f'../../../viewer/{role}/{name}/index.html',
                        targets=dict(pick=item['review']['pick'],place=item['review']['place']),
                        source_hdf5_sha256=source_receipt['sha256'],
                        depth='Native same-frame measured left optical Z; no depth completion or altered XYZ',
                        mask_source='Same-frame saved 180x320 left arm-removal mask, nearest-neighbour mapped to native pixels',
                        virtual_gripper='Synthetic four-segment symbol using selected raw/normal/ours current-frame pose')
            write(destination/'episode.json',report)
            shutil.copyfile(ROOT/'skills/skill-marker/assets/pointcloud.html',destination/'viewer.html')
            item['files']['episode.json']=legacy.sha(destination/'episode.json')
            validation=dict(status='passed',episode=name,camera=role,frames=len(item['frames']),
                            points_checked=item['point_count'],masked_points=item['masked_count'],
                            max_xyz_rounding_error_m=item['max_error'],native_rgb_exact=True,
                            source_unchanged=True,signature=item['signature'],files=item['files'])
            write(destination/'validation.json',validation)
        result.append(dict(episode=name,role=role,status='complete',viewer=f'pointcloud/{role}/{name}/viewer.html',
                           frames=item['report']['frames'] if item['cached'] else len(item['frames'])))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--episode');p.add_argument('--local-points',type=int,default=12000);p.add_argument('--scene-points',type=int,default=6000)
    args=p.parse_args();out=args.output.resolve();config=read(out/'config.json');raw=Path(config['raw_root'])
    inventory=read(raw/'_transfer/source_inventory.json');gate=read(raw/'_transfer/processing_gate.json')
    if gate['status']!='ready' or gate['verified_episodes']!=len(inventory['episodes']):raise RuntimeError('Wait for complete verified transfer')
    names=[name for name in inventory['episodes'] if args.episode is None or name==args.episode]
    if not names:raise ValueError('Requested episode not in frozen inventory')
    tasks={name+'_'+role:dict(episode=name,role=role,status='pending') for name in names for role in ('fix','head')}
    started=time.time()
    def publish(phase):
        write(out/'pointcloud_status.json',dict(phase=phase,pid=os.getpid(),expected_camera_episodes=len(tasks),
              completed_camera_episodes=sum(t['status']=='complete' for t in tasks.values()),
              failed_camera_episodes=sum(t['status']=='failed' for t in tasks.values()),tasks=tasks,
              elapsed_seconds=round(time.time()-started,1),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    publish('processing')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(build_episode,str(out),str(raw),name,(args.local_points,args.scene_points)):name for name in names}
        for job in as_completed(jobs):
            name=jobs[job]
            try:
                for result in job.result():tasks[name+'_'+result['role']]=result
            except Exception as error:
                for role in ('fix','head'):tasks[name+'_'+role]=dict(episode=name,role=role,status='failed',error=repr(error))
                write(out/'pointcloud_failures'/(name+'.json'),dict(error=repr(error),traceback=traceback.format_exc()))
            publish('processing')
    publish('complete' if all(t['status']=='complete' for t in tasks.values()) else 'complete_with_failures')
    if any(t['status']=='failed' for t in tasks.values()):raise SystemExit(1)


if __name__=='__main__':main()
