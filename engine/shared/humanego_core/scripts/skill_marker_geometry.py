"""Two physical AprilTags, one canonical marker frame, for both stereo rigs."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from head_marker_geometry import detect_episode, episode_inputs, fit_stereo, digest


def consensus(transforms, minimum=3, translation_limit=.015, angle_limit_deg=5.):
    a = np.asarray(transforms, float)
    if len(a) < minimum:
        raise ValueError('Insufficient co-visible calibration frames')
    center = np.eye(4)
    center[:3, 3] = np.median(a[:, :3, 3], axis=0)
    center[:3, :3] = Rotation.from_matrix(a[:, :3, :3]).mean().as_matrix()
    translation = np.linalg.norm(a[:, :3, 3] - center[:3, 3], axis=1)
    angle = np.rad2deg(Rotation.from_matrix(center[:3, :3].T @ a[:, :3, :3]).magnitude())
    keep = (translation <= translation_limit) & (angle <= angle_limit_deg)
    if keep.sum() < minimum or keep.mean() < .7:
        raise ValueError('Marker relation or fixed camera is not sufficiently rigid')
    center[:3, 3] = np.median(a[keep, :3, 3], axis=0)
    center[:3, :3] = Rotation.from_matrix(a[keep, :3, :3]).mean().as_matrix()
    return center, dict(samples=len(a), inliers=int(keep.sum()),
                        translation_scatter_p95_m=float(np.percentile(translation[keep], 95)),
                        rotation_scatter_p95_deg=float(np.percentile(angle[keep], 95)))


def primary_from_backup(T_camera_backup, T_primary_backup):
    return T_camera_backup @ np.linalg.inv(T_primary_backup)


def build(episode, output, primary=0, backup=1, side=.1, dictionary='DICT_APRILTAG_36h11'):
    if output.exists():
        raise FileExistsError(output)
    meta, records, roles = episode_inputs(episode)
    observations, source_hashes = detect_episode(episode, records, roles, meta['cameras'], dictionary)
    n = len(records)
    measured, payload, diagnostics = {}, {}, {}
    for role in ('head', 'fix'):
        camera = meta['cameras'][role]
        matrices = [np.asarray(camera[eye]['K'], float) for eye in ('left', 'right')]
        measured[role] = {}
        for tag in (primary, backup):
            poses = np.full((n, 4, 4), np.nan)
            corners = np.full((n, 2, 4, 2), np.nan)
            rms = np.full(n, np.nan)
            for i, eyes in enumerate(observations[role]):
                for eye in (0, 1):
                    if tag in eyes[eye]:
                        corners[i, eye] = eyes[eye][tag]
                if np.isfinite(corners[i]).all():
                    pose, error, gap = fit_stereo(corners[i], matrices, camera['stereo_baseline_m'], side)
                    rms[i] = error
                    if pose is not None and error <= 2. and (not np.isfinite(gap) or gap > .05):
                        poses[i] = pose
            measured[role][tag] = poses
            payload[f'native_{role}_tag{tag}_corners_px'] = corners
            payload[f'native_{role}_tag{tag}_rms_px'] = rms
    relations = []
    relation_role = None
    for role in ('fix', 'head'):
        p, b = measured[role][primary], measured[role][backup]
        both = np.isfinite(p).all((1, 2)) & np.isfinite(b).all((1, 2))
        if both.sum() >= 3:
            relations = np.linalg.inv(p[both]) @ b[both]
            relation_role = role
            break
    relation, relation_report = consensus(relations)
    payload['T_primary_backup'] = relation
    selected, sources = {}, {}
    for role in ('head', 'fix'):
        p, b = measured[role][primary], measured[role][backup]
        good = np.isfinite(p).all((1, 2))
        fallback = ~good & np.isfinite(b).all((1, 2))
        selected[role] = p.copy()
        selected[role][fallback] = primary_from_backup(b[fallback], relation)
        sources[role] = np.where(good, 1, np.where(fallback, 2, 0)).astype(np.uint8)
    good_fix = np.isfinite(selected['fix']).all((1, 2))
    fixed, fixed_report = consensus(selected['fix'][good_fix], minimum=10)
    common = dict(frame_index=np.asarray([r['index'] for r in records], np.int64),
                  reference_marker_id=np.asarray(primary), backup_marker_id=np.asarray(backup),
                  marker_size_m=np.asarray(side), T_fix_marker=fixed,
                  K_fix=np.asarray(meta['cameras']['fix']['left']['K']), **payload)
    report = dict(schema_version=1, dictionary=dictionary, marker_id=primary, backup_marker_id=backup,
                  marker_size_m=side, size_note='Inherited 100 mm black-square print scale; physical print must match',
                  relation_source_camera=relation_role, relation=relation_report,
                  T_primary_backup=relation.tolist(), fixed_camera_constant_fit=fixed_report,
                  transform_convention='T_A_B maps B into A; metres',
                  fallback_equation='T_camera_primary=T_camera_backup@inverse(T_primary_backup)',
                  invalid_policy='Both tags absent in moving head: invalid, no held/interpolated camera pose',
                  fixed_camera_policy='Validated static extrinsic, including occluded frames',
                  source_metadata_sha256=digest(episode/'metadata.json'),
                  source_records_sha256=digest(episode/'frames.jsonl'), source_frame_sha256=source_hashes,
                  cameras={r: dict(source_role=r, valid_frames=int((sources[r]>0).sum()),
                                  primary_frames=int((sources[r]==1).sum()),
                                  backup_frames=int((sources[r]==2).sum())) for r in sources})
    for role in ('head', 'fix'):
        poses = selected[role] if role == 'head' else np.broadcast_to(fixed, (n, 4, 4)).copy()
        valid = np.isfinite(poses).all((1, 2))
        description = dict(report, camera_role_mapping={'head': role, 'fix': 'fix'},
                           selected_camera=role, head_pose_method='Per-frame primary tag or calibrated backup' if role=='head' else 'Validated static fix calibration')
        description['native_cameras'] = report['cameras']
        description['cameras'] = {
            'head': dict(report['cameras'][role], valid_frames=int(valid.sum())),
            'fix': dict(report['cameras']['fix'], valid_frames=n),
        }
        data = dict(common, T_head_marker=poses, head_marker_valid=valid,
                    head_pose_source=sources[role] if role=='head' else np.full(n, 3, np.uint8),
                    T_head_marker_measured=selected[role], fix_marker_valid=good_fix,
                    head_image_timestamp_ns=np.asarray([r[role]['image_timestamp_ns'] for r in records], np.int64),
                    fix_image_timestamp_ns=np.asarray([r['fix']['image_timestamp_ns'] for r in records], np.int64),
                    K_head=np.asarray(meta['cameras'][role]['left']['K']),
                    metadata_json=np.asarray(json.dumps(description)))
        folder=output/role;folder.mkdir(parents=True)
        np.savez_compressed(folder/'geometry.npz', **data)
        (folder/'report.json').write_text(json.dumps(description,indent=2))
    (output/'report.json').write_text(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    p.add_argument('--primary-id',type=int,default=0);p.add_argument('--backup-id',type=int,default=1)
    p.add_argument('--side-m',type=float,default=.1)
    args=p.parse_args()
    print(json.dumps(build(args.episode,args.output,args.primary_id,args.backup_id,args.side_m),default=str))
