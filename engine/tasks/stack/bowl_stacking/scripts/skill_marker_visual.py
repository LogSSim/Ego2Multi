"""Shared hand erasure, marker protection, per-variant grippers and RGB-D review."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'preours'))


def load(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}


def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,list):return [plain(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.bool_):return bool(value)
    return value


def marker_protection(geometry,role,row,eye,source_hw,output_hw):
    native=np.zeros(source_hw,np.uint8)
    for tag in (int(geometry['reference_marker_id']),int(geometry['backup_marker_id'])):
        corners=geometry[f'native_{role}_tag{tag}_corners_px'][row,eye]
        if np.isfinite(corners).all():cv2.fillConvexPoly(native,np.rint(corners).astype(np.int32),255)
    native=cv2.dilate(native,np.ones((5,5),np.uint8))
    return (cv2.resize(native,(output_hw[1],output_hw[0]),interpolation=cv2.INTER_AREA)>0).astype(np.uint8)*255


def run(args):
    from post_process import prepare_cuda_runtime
    prepare_cuda_runtime()
    from preprocess.EmbodimentCleanRGB import CleanImageEngine,CleanRGBConfig,render_virtual_gripper
    from lemon_multiview_data import camera_poses
    from stereo_rgbd_utils import stereo_depth_pair,scale_intrinsics
    import imageio_ffmpeg
    cv2.setNumThreads(1)
    if args.output.exists():raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    meta=json.loads((args.converted/'metadata.json').read_text())
    records=[json.loads(x) for x in (args.converted/'frames.jsonl').read_text().splitlines()]
    normal,ours,geometry,fit=[load(p) for p in (args.normal,args.ours,args.geometry,args.fit)]
    n=len(records);hw=(180,320);camera=meta['cameras'][args.role]
    for data in (normal,ours,geometry,fit):np.testing.assert_array_equal(data['frame_index'],[r['index'] for r in records])
    native_k=[np.asarray(camera[e]['K'],float) for e in ('left','right')]
    native_hw=tuple(reversed(camera['left']['image_size']))
    small_k=[scale_intrinsics(k,native_hw,hw) for k in native_k]
    T_marker_camera,encoding=camera_poses(geometry['T_head_marker'],camera['stereo_baseline_m'])
    config=CleanRGBConfig(protected_object_prompt='yellow lemon . yellow ball . blue ring .')
    engine=CleanImageEngine.from_default(device='cuda:0',config=config,threads=2)
    contract=engine.runtime_contract()
    contract.update(renderer_pose='T_camera_grasp=T_camera_marker@T_marker_grasp_variant',
                    marker_preservation='Native detected primary and backup polygons, 2px margin before resize; excluded after mask dilation',
                    offline_future_frames_used=True,virtual_gripper_tool_transform='identity by virtual grasp definition')
    rendered={v:np.empty((n,2,*hw,3),np.uint8) for v in ('normal','ours')}
    depth=np.empty((n,2,*hw),np.float32);masks=np.empty((n,2,*hw),np.uint8)
    diagnostics=[];review=np.zeros(n,bool);sheet=[];writers={}
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for variant in rendered:
        for eye,name in enumerate(('left','right')):
            f=args.output/f'{variant}_{name}.mp4'
            writers[(variant,eye)]=subprocess.Popen([ffmpeg,'-hide_banner','-loglevel','error','-y','-f','rawvideo',
                '-pixel_format','rgb24','-video_size',f'{hw[1]}x{hw[0]}','-framerate',str(meta['settings']['fps']),
                '-i','pipe:0','-an','-c:v','libx264','-threads','1','-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(f)],stdin=subprocess.PIPE)
    skeleton=fit['keypoints_camera_m_standard21']
    try:
        for i,record in enumerate(records):
            with np.load(args.converted/record['file'],allow_pickle=False) as f:
                rgb_native=[f[args.role+'_'+e+'_rgb'] for e in ('left','right')]
                raw_depth=f[args.role+'_depth_m']
            stereo_z=stereo_depth_pair(raw_depth,*native_k,camera['stereo_baseline_m'],output_hw=hw)
            frame_diag=[];panels=[]
            for eye in (0,1):
                rgb=cv2.resize(rgb_native[eye],(hw[1],hw[0]),interpolation=cv2.INTER_AREA)
                mask,detection=engine.segment(rgb,'human')
                protection,object_detection=engine.segment(rgb,'human',protect_objects=True,reuse_image_embedding=detection['box_count']>0)
                tags=marker_protection(geometry,args.role,i,eye,native_hw,hw)
                protection=np.maximum(protection,tags)
                cleaned,expanded=engine.inpaint(rgb,mask,protection)
                if not np.array_equal(cleaned[protection>0],rgb[protection>0]):raise RuntimeError('Protected object or marker changed')
                if not np.array_equal(cleaned[expanded==0],rgb[expanded==0]):raise RuntimeError('Background outside mask changed')
                z=stereo_z[eye].copy();z[expanded>0]=0;depth[i,eye]=z;masks[i,eye]=expanded>0
                j=skeleton[i].copy();j[:,0]-=camera['stereo_baseline_m'] if eye else 0
                uv=j[:,:2]/j[:,2:3]*[small_k[eye][0,0],small_k[eye][1,1]]+small_k[eye][:2,2]
                visible=np.isfinite(uv).all(1)&(j[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<hw[1])&(uv[:,1]>=0)&(uv[:,1]<hw[0])
                missing_hand_mask=bool(visible.sum()>=3 and not expanded.any())
                review[i]|=missing_hand_mask
                info=dict(mask_pixels=int((expanded>0).sum()),marker_protected_pixels=int((tags>0).sum()),
                          marker_pixels_preserved=True,missing_hand_mask_when_skeleton_visible=missing_hand_mask,
                          detection=detection,object_detection=object_detection)
                for variant,data in (('normal',normal),('ours',ours)):
                    state=data['action'][i].copy()
                    if not data['action_valid'][i] or not np.isfinite(T_marker_camera[i,eye]).all():state[:]=np.nan
                    image,render_diag=render_virtual_gripper(cleaned,state,small_k[eye],T_marker_camera[i,eye],np.eye(4),config)
                    rendered[variant][i,eye]=image;writers[(variant,eye)].stdin.write(image.tobytes())
                    info[variant+'_render']=render_diag
                frame_diag.append(info)
                if i in (0,n//2,n-1):panels.extend([rgb,rendered['normal'][i,eye],rendered['ours'][i,eye]])
            if panels:sheet.append(np.concatenate(panels,axis=1))
            diagnostics.append(frame_diag)
            if i%10==0:print(json.dumps({'frame':i,'frames':n,'role':args.role,'review_frames':int(review[:i+1].sum())}),flush=True)
    finally:
        for writer in writers.values():
            if writer.stdin:writer.stdin.close()
        codes=[writer.wait() for writer in writers.values()]
    if any(codes):raise RuntimeError('Video encoding failed: '+repr(codes))
    source_receipt=json.loads((args.raw/'.transfer_verified.json').read_text())
    skeleton_marker=np.full_like(skeleton,np.nan)
    for i in np.flatnonzero(geometry['head_marker_valid'] & fit['valid']):
        inverse=np.linalg.inv(geometry['T_head_marker'][i]);skeleton_marker[i]=skeleton[i]@inverse[:3,:3].T+inverse[:3,3]
    for variant,base,directory in [('normal',normal,args.normal_data),('ours',ours,args.ours_data)]:
        out=dict(base,rgb=rendered[variant],depth=depth,arm_removal_mask=masks,
                 camera_matrix=np.stack(small_k),original_camera_matrix=np.stack(native_k),
                 T_marker_camera=T_marker_camera,camera_pose_encoding18=encoding,
                 keypoints_marker_m_standard21=skeleton_marker)
        variant_contract=dict(contract,rendered_pose_variant=variant,
                              rendered_pose_uses_future_frames=True,
                              rendered_pose_target_guided=(variant=='ours'))
        description=json.loads(str(base['metadata_json']));description.update(camera_role=args.role,
             visual_preprocessing_contract=variant_contract,source_hdf5_sha256=source_receipt['sha256'],
             camera_names=[args.role+'_left',args.role+'_right'],right_depth_is_derived=True,
             depth_definition='Measured left optical Z, right Z-buffer reprojection; erased arm pixels zero; gripper rendered in RGB only',
             offline_future_frames_used=True)
        out['metadata_json']=np.asarray(json.dumps(description))
        temporary=directory/'rgbd.partial.npz';np.savez_compressed(temporary,**out)
        with np.load(temporary,allow_pickle=False) as saved:
            for key in ('rgb','depth','arm_removal_mask','frame_index','grasp_state'):
                np.testing.assert_array_equal(saved[key],out[key])
        temporary.replace(directory/'rgbd.npz')
    for eye in ('left','right'):
        original=args.raw/f'{args.role}_{eye}_rgb.mp4';target=args.output/f'raw_{eye}.mp4'
        try:os.link(original,target)
        except OSError:shutil.copyfile(original,target)
    targets=json.loads(args.targets.read_text())
    review_data=dict(episode=args.raw.name,role=args.role,fps=meta['settings']['fps'],
        frame_index=normal['frame_index'],time_s=normal['time_s'],normal_xyz=normal['position_marker_m'],
        ours_xyz=ours['position_marker_m'],skeleton_marker=skeleton_marker,grasp_state=normal['grasp_state'],
        normal_valid=normal['action_valid'],ours_valid=ours['action_valid'],
        pose_source=geometry['head_pose_source'],pick=targets['pick']['position_marker_m'],place=targets['place']['position_marker_m'],
        T_camera_marker=geometry['T_head_marker'],K_native=np.stack(native_k),
        baseline_m=camera['stereo_baseline_m'],native_size=camera['left']['image_size'])
    (args.output/'review.json').write_text(json.dumps(plain(review_data),ensure_ascii=False,allow_nan=False))
    report=dict(status='passed' if not review.any() else 'needs_review',frames=n,review_frames=int(review.sum()),
                review_frame_indices=normal['frame_index'][review].tolist(),native_rgb_unchanged=True,
                protected_pixels_checked_all_frames=True,visual_contract=contract,diagnostics=diagnostics)
    (args.output/'visual_report.json').write_text(json.dumps(plain(report),indent=2,allow_nan=False))
    cv2.imwrite(str(args.output/'comparison.jpg'),cv2.cvtColor(np.concatenate(sheet,axis=0),cv2.COLOR_RGB2BGR))
    shutil.copyfile(ROOT/'skills/skill-marker/assets/review.html',args.output/'index.html')
    print(json.dumps({'status':report['status'],'frames':n,'review_frames':int(review.sum())}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','converted','geometry','normal','ours','fit','targets','output','normal-data','ours-data'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--role',choices=('head','fix'),required=True)
    run(p.parse_args())
