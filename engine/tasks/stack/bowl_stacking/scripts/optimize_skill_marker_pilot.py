#!/usr/bin/env python3
"""Versioned five-episode marker pilot; reuse verified observations, never edit raw.

Shared hand identity is calibrated on the first three episodes (both cameras).
The last two episodes are held out of identity estimation. This is an offline
kinematic optimizer, not HaWoR's learned temporal model or a contact detector.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation
from smplx.lbs import batch_rodrigues

from fit_nn_v5_stereo_kinematics import (
    BASES, PARENTS, CHILDREN, build_hand_calibration, clipped_direction,
    finite_json, normalize_stereo, palm_frames, read, unit,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(finite_json(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def load_sequence(root, episode, role):
    folder = root/'hand'/role/episode/'nn_v5/episodes'/episode
    paths = dict(fit=folder/'nn_v5_stereo_fit.npz', stereo=folder/'stereo_observations.npz',
                 geometry=root/'geometry'/episode/role/'geometry.npz',
                 normal=root/'data'/role/'normal'/episode/'actions_marker_smoothed.npz')
    fit, obs, geo, normal = [read(paths[k]) for k in ('fit', 'stereo', 'geometry', 'normal')]
    for a in (obs, geo, normal):
        np.testing.assert_array_equal(a['frame_index'], fit['frame_index'])
    np.testing.assert_array_equal(fit['zed_image_timestamp_ns'], obs['zed_image_timestamp_ns'])
    ts = fit['zed_image_timestamp_ns']
    assert (np.diff(ts) > 0).all()
    original = fit['keypoints_wilor_camera_m_standard21']
    return dict(name=role+'/'+episode, episode=episode, role=role, hand='left', fit=fit,
                source=fit, stereo=normalize_stereo(obs), geometry=geo, normal=normal,
                original=original, rotation0=palm_frames(original),
                times=(ts-ts[0])*1e-9, provenance={k:dict(path=str(p.resolve()), sha256=sha(p))
                                                for k, p in paths.items()})


def projection(joints, K, baseline=0.):
    xyz = joints - np.array([baseline, 0., 0.])
    return xyz[..., :2]/xyz[..., 2:]*[K[0, 0], K[1, 1]] + K[:2, 2]


def distribution(values):
    x = np.asarray(values); x = x[np.isfinite(x)]
    return dict(count=len(x), median=float(np.median(x)), p95=float(np.percentile(x, 95)),
                mean=float(np.mean(x))) if len(x) else dict(count=0)


def errors(d, joints):
    s = d['stereo']
    return (np.linalg.norm(projection(joints, s['camera_matrix_left'])-s['left_uv'], axis=-1),
            np.linalg.norm(projection(joints, s['camera_matrix_right'], float(s['stereo_baseline_m']))-s['right_uv'], axis=-1))


def optimize(sequences, calibration, steps, device, learn_identity=False, holdout=False):
    """Shared fixed lengths, robust stereo projection and marker-frame motion.

    Whole frames 2,7,12,... are hidden from both image terms for an observation
    holdout diagnostic. No marker transform is interpolated across invalid data.
    """
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    length0 = tensor(calibration['bone_lengths_m'])
    offset0 = tensor(calibration['palm_base_offsets_m'])
    length_delta = torch.zeros(15, device=device, requires_grad=learn_identity)
    palm_delta = torch.zeros((), device=device, requires_grad=learn_identity)
    params, prepared = [], []
    for d in sequences:
        s = d['stereo']; n = len(d['times'])
        hidden = np.arange(n) % 5 == 2 if holdout else np.zeros(n, bool)
        old = d['fit']['keypoints_camera_m_standard21'].copy()
        if holdout:
            # Cached nn_v5 used every landmark. Starting hidden rows from that
            # fit would leak held-out observations into this diagnostic. Use
            # the image-only WiLoR pose and observed-row stereo translations.
            old = d['original'].copy()
            shifts = np.full((n, 3), np.nan)
            for i in np.flatnonzero(~hidden):
                keep = s['stereo_valid'][i] & (s['sigma_z_m'][i] < .04)
                palm_keep = keep.copy(); palm_keep[[j for j in range(21) if j not in [0, *BASES]]] = False
                if palm_keep.sum() >= 2:
                    keep = palm_keep
                if keep.sum() >= 2:
                    shifts[i] = np.median(s['stereo_points_camera_m'][i, keep]-old[i, keep], axis=0)
            for axis in range(3):
                known = np.isfinite(shifts[:, axis])
                shifts[:, axis] = np.interp(d['times'], d['times'][known], shifts[known, axis]) if known.any() else 0.
            old += shifts[:, None]
        r0 = d['rotation0']; rf = palm_frames(old)
        root = tensor(Rotation.from_matrix(rf @ r0.transpose(0, 2, 1)).as_rotvec()).requires_grad_()
        direction0 = unit(np.einsum('nji,nkj->nki', r0, d['original'][:, CHILDREN]-d['original'][:, PARENTS]))
        initial_direction = unit(np.einsum('nji,nkj->nki', rf, old[:, CHILDREN]-old[:, PARENTS]))
        delta = tensor(initial_direction-direction0).requires_grad_()
        wrist = tensor(old[:, 0]).requires_grad_()
        params += [dict(params=[wrist], lr=.0008), dict(params=[root, delta], lr=.004)]
        lv = s['left_valid'].astype(bool) & np.isfinite(s['left_uv']).all(-1)
        rv = s['stereo_valid'].astype(bool) & np.isfinite(s['right_uv']).all(-1)
        lw = np.clip(s['left_scores'], 0, 1)*lv
        rw = np.clip(s['right_scores'], 0, 1)*rv
        # Monocular coordinates remain useful when triangulation is uncertain;
        # reduce the right-view depth influence using the recorded uncertainty.
        rw *= np.minimum(1., .025/np.maximum(np.nan_to_num(s['sigma_z_m'], nan=1.), 1e-5))
        lw[:, 9:] *= .35; rw[:, 9:] *= .35
        lw[hidden] = 0; rw[hidden] = 0
        g = d['geometry']; good = g['head_marker_valid'].astype(bool)
        transforms = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
        transforms[good] = np.linalg.inv(g['T_head_marker'][good])
        dt = np.diff(d['times'])
        pair = good[1:] & good[:-1] & (dt < .12)
        triple = pair[1:] & pair[:-1]
        prepared.append(dict(d=d, n=n, r0=tensor(r0), root=root, delta=delta, wrist=wrist,
            dir0=tensor(direction0), left=tensor(np.nan_to_num(s['left_uv'])),
            right=tensor(np.nan_to_num(s['right_uv'])), lw=tensor(lw), rw=tensor(rw),
            kl=tensor(s['camera_matrix_left']), kr=tensor(s['camera_matrix_right']),
            baseline=float(s['stereo_baseline_m']), world=tensor(transforms),
            dt=tensor(dt), pair=tensor(pair), triple=tensor(triple),
            missing=tensor(~rv[:, CHILDREN]), hidden=hidden))
    if learn_identity:
        params += [dict(params=[length_delta, palm_delta], lr=.01)]

    def forward(p):
        # Bound deviations to avoid fitting stereo noise as arbitrary anatomy.
        lengths = length0*torch.exp(.18*torch.tanh(length_delta))
        offsets = offset0*torch.exp(.10*torch.tanh(palm_delta))
        rotation = batch_rodrigues(p['root']) @ p['r0']
        local = F.normalize(p['dir0']+p['delta'], dim=-1, eps=1e-8)
        directions = torch.einsum('nij,nkj->nki', rotation, local)
        points = [None]*21; points[0] = p['wrist']
        for f, b in enumerate(BASES):
            points[b] = p['wrist']+torch.einsum('nij,j->ni', rotation, offsets[f])
            prev = None
            for k in range(3):
                index = f*3+k; vec = directions[:, index]
                if prev is not None:
                    angle = np.deg2rad((145 if k == 1 else 115) if f == 0 else (120 if k == 1 else 100))
                    vec = clipped_direction(prev, vec, angle)
                points[b+k+1] = points[b+k]+lengths[index]*vec
                prev = vec
        return torch.stack(points, dim=1), local, lengths, offsets

    def project(j, k, b=0.):
        shifted = j-tensor([b, 0., 0.])
        return shifted[..., :2]/shifted[..., 2:].clamp_min(.05)*torch.stack([k[0, 0], k[1, 1]])+k[:2, 2]

    def weighted_huber(value, weights):
        loss = F.smooth_l1_loss(value, torch.zeros_like(value), reduction='none').sum(-1)
        return (loss*weights).sum()/weights.sum().clamp_min(1.)

    optimizer = torch.optim.Adam(params)
    all_vars = [x for group in params for x in group['params']]
    best, snapshot, logs = float('inf'), None, []
    for step in range(steps):
        optimizer.zero_grad(); loss = torch.zeros((), device=device)
        for p in prepared:
            j, local, lengths, offsets = forward(p)
            ll = weighted_huber((project(j, p['kl'])-p['left'])/2.5, p['lw'])
            lr = weighted_huber((project(j, p['kr'], p['baseline'])-p['right'])/2.5, p['rw'])
            world = torch.einsum('nij,nkj->nki', p['world'][:, :3, :3], j)+p['world'][:, None, :3, 3]
            vel = (world[1:]-world[:-1])/p['dt'][:, None, None]
            acc = 2*(vel[1:]-vel[:-1])/(p['dt'][1:]+p['dt'][:-1])[:, None, None]
            # Apply no world-motion cost across absent markers or capture gaps.
            la = weighted_huber((acc/4.).reshape(p['n']-2, -1), p['triple'])/21
            lv = weighted_huber(vel.reshape(p['n']-1, -1), p['pair'])/21
            # Root-relative articulation remains a meaningful prior even when
            # camera motion is large. We do not fill invisible joints as observed.
            dp = (local[1:]-local[:-1])/p['dt'][:, None, None]
            local_smooth = F.smooth_l1_loss(dp/4., torch.zeros_like(dp))
            prior = ((local-p['dir0']).square().sum(-1)*(.25+.75*p['missing'])).mean()
            vectors = F.normalize(j[:, CHILDREN]-j[:, PARENTS], dim=-1).reshape(p['n'], 5, 3, 3)
            plane = (torch.cross(vectors[:, :, 0], vectors[:, :, 1], dim=-1)*vectors[:, :, 2]).sum(-1).square().mean()
            loss = loss + ll+lr+.12*la+.01*lv+.04*local_smooth+.06*prior+.01*p['root'].square().mean()+.08*plane
            loss = loss + 1000*F.relu(.15-j[..., 2]).square().mean()
        loss = loss/len(prepared)
        if learn_identity:
            loss = loss + .08*((.18*torch.tanh(length_delta)/.10)**2).mean()+.08*(.10*torch.tanh(palm_delta)/.06)**2
        value = float(loss.detach())
        if value < best:
            best = value; snapshot = [v.detach().clone() for v in all_vars]
        loss.backward(); optimizer.step()
        if step % 200 == 0 or step == steps-1:
            logs.append(dict(step=step, loss=value))
            print(json.dumps(dict(stage='identity' if learn_identity else 'fit', sequences=len(sequences), **logs[-1])), flush=True)
    with torch.no_grad():
        for a, b in zip(all_vars, snapshot):
            a.copy_(b)
        result = {p['d']['name']:forward(p)[0].cpu().numpy() for p in prepared}
        _, _, lengths, offsets = forward(prepared[0])
        new_cal = dict(calibration, bone_lengths_m=lengths.cpu().numpy(), palm_base_offsets_m=offsets.cpu().numpy())
    return result, new_cal, logs


def action_data(d, joints, calibration):
    from extract_oct22_n_v5 import geometry_rotations
    from process_grasp_nn_v5 import MPS_MAP
    from reprocess_lemon_gripper_close085 import threshold_states
    mps = np.empty_like(joints); mps[:, :20] = joints[:, MPS_MAP]; mps[:, 20] = joints[:, [0, 5, 9]].mean(1)
    n = len(joints); finite = np.isfinite(joints).all((1, 2))
    rot, rvalid, fallback, flipped = geometry_rotations(mps, d['times'], finite)
    gap = np.linalg.norm(joints[:, 4]-joints[:, 8], axis=-1)
    palm = float(np.linalg.norm(np.asarray(calibration['palm_base_offsets_m'])[2]))
    signals = threshold_states(gap/palm, gap, np.full(n, palm), finite, close=.90, reopen=1.)
    g = d['geometry']; marker_valid = g['head_marker_valid'].astype(bool)
    T = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    T[:, :3, :3] = rot; T[:, :3, 3] = joints[:, [4, 8]].mean(1)
    pose_valid = finite & rvalid & marker_valid
    world = np.full_like(T, np.nan)
    world[pose_valid] = np.linalg.inv(g['T_head_marker'][pose_valid]) @ T[pose_valid]
    left, right = errors(d, joints); s = d['stereo']
    sigma = np.nan_to_num(s['sigma_z_m'], nan=1., posinf=1.)
    support = s['stereo_valid'] & (sigma < .04) & (left < 12) & (right < 12)
    # An explicit continuous training weight is delivered but not silently
    # installed in the existing trainer. Model-only fingertips remain visible.
    tip_supported = support[:, [4, 8]].all(1)
    quality = np.where(tip_supported, 1., np.where(support.sum(1) >= 4, .35, .1))*pose_valid
    valid = pose_valid & signals['grasp_valid']
    R = world[:, :3, :3]; xyz = world[:, :3, 3]
    quaternion = np.full((n, 4), np.nan); rpy = np.full((n, 3), np.nan)
    quaternion[pose_valid] = Rotation.from_matrix(R[pose_valid]).as_quat()
    rpy[pose_valid] = Rotation.from_matrix(R[pose_valid]).as_euler('xyz')
    skeleton_world = np.full_like(joints, np.nan)
    inv = np.linalg.inv(g['T_head_marker'][marker_valid])
    skeleton_world[marker_valid] = np.einsum('nij,nkj->nki', inv[:, :3, :3], joints[marker_valid])+inv[:, None, :3, 3]
    meta = dict(version='skill_marker_pilot_v2', camera_role=d['role'], coordinate_frame='desk_marker',
                controlled_frame='grasp_center_not_flange', position_units='metres',
                offline_future_frames_used=True, causal_current_state=False,
                grasp_label_source='fitted_thumb_index_gap / fixed_calibrated_wrist_middle_MCP; .90/1.0 hysteresis; legacy two-pass filter',
                grasp_is_measured_contact=False, quality_weight_requires_explicit_trainer_integration=True,
                method='shared multi-sequence anatomy + robust stereo + marker-space temporal regularization',
                physical_hand_measurement_supplied=False)
    out = dict(frame_index=d['fit']['frame_index'], time_s=d['times'],
        head_image_timestamp_ns=d['fit']['zed_image_timestamp_ns'], T_marker_grasp=world,
        position_marker_m=xyz, rotation_matrix=R, rotation_6d=R[:, :, :2].reshape(n, 6),
        quaternion_xyzw=quaternion, rpy_xyz_rad=rpy,
        action=np.c_[xyz, R[:, :, :2].reshape(n, 6), signals['grasp_state']],
        pose_valid=pose_valid, action_valid=valid, grasp_state=signals['grasp_state'], grasp_valid=signals['grasp_valid'],
        grasp_state_raw=signals['grasp_state_raw'], aperture_m=gap, normalized_gap=gap/palm,
        legacy_grasp_state=d['normal']['grasp_state'], quality_weight=quality.astype(np.float32),
        tip_stereo_supported=tip_supported, joint_stereo_supported=support,
        review_required=~tip_supported | ~valid, keypoints_marker_m_standard21=skeleton_world,
        keypoints_camera_m_standard21=joints, metadata_json=np.asarray(json.dumps(meta)))
    return out, left, right


def main(args):
    start = time.monotonic(); torch.set_num_threads(4)
    if args.output.exists():
        raise FileExistsError('Use a fresh output to preserve provenance: '+str(args.output))
    episodes = sorted(p.name for p in (args.source/'converted').glob('episode_*'))[:5]
    if len(episodes) != 5:
        raise ValueError('Five complete baseline episodes required')
    args.output.mkdir(parents=True)
    # Retain executable provenance even if the repository script evolves later.
    (args.output/'optimizer_source.py').write_text(Path(__file__).read_text())
    tasks = [(args.source, ep, role) for role in ('head', 'fix') for ep in episodes]
    with ThreadPoolExecutor(max_workers=6) as pool:
        seq = list(pool.map(lambda x: load_sequence(*x), tasks))
    # Receipt certifies prior full raw verification; check presence and identity.
    receipts = {}
    for ep in episodes:
        receipt_path = args.source.parent/'1112_50'/ep/'.transfer_verified.json'
        receipt = json.loads(receipt_path.read_text())
        if len(receipt.get('sha256', '')) != 64:
            raise ValueError('Missing original source hash: '+ep)
        receipts[ep] = dict(path=str(receipt_path), receipt=receipt)
    manifest = dict(version='skill_marker_pilot_v2', source=str(args.source.resolve()),
        episodes=episodes, roles=['head', 'fix'], frames_per_role=sum(len(d['times']) for d in seq if d['role']=='head'),
        calibration_episodes=episodes[:3], heldout_identity_episodes=episodes[3:],
        selection='first five, matching the pre-existing official HaWoR fixed-camera benchmark; no outcome-based selection',
        sources={d['name']:d['provenance'] for d in seq}, transfer_receipts=receipts,
        script_sha256=sha(__file__), device=args.device, fit_steps=args.steps, identity_steps=args.calibration_steps,
        robot_commands_sent=False, training_started=False)
    write(args.output/'manifest.json', manifest)
    write(args.output/'status.json', dict(stage='calibrating', completed_sequences=0, total_sequences=10))
    cal_seq = [d for d in seq if d['episode'] in episodes[:3]]
    # The image-only template can use all RGB frames, but the stereo metric
    # scale initialization must honor the same landmark holdout mask.
    masked_cal_seq = []
    for d in cal_seq:
        masked = dict(d, stereo={k:v.copy() for k,v in d['stereo'].items()})
        masked['stereo']['stereo_valid'][np.arange(len(d['times'])) % 5 == 2] = False
        masked_cal_seq.append(masked)
    initial = build_hand_calibration(masked_cal_seq)
    write(args.output/'calibration/initial_multisequence.json', initial)
    _, calibration, cal_log = optimize(cal_seq, initial, args.calibration_steps, args.device, True, True)
    calibration.update(version='marker_v2_multisequence_anatomy', identity_locked_after_calibration=True,
        calibration_episodes=episodes[:3], heldout_episodes=episodes[3:],
        learned_length_log_bound=.18, learned_palm_log_bound=.10,
        calibration_hidden_frames='frame ordinal % 5 == 2; no left/right landmark loss or stereo initialization; image-only WiLoR prior retained',
        physical_hand_measurement_supplied=False, source_episodes=[d['name'] for d in cal_seq])
    write(args.output/'calibration/hand_calibration.json', calibration)
    write(args.output/'calibration/optimization.json', cal_log)
    old_cal = json.loads((args.source/'calibration/hand_calibration.json').read_text())
    write(args.output/'calibration/bone_comparison.json', dict(
        old_bone_mm=np.array(old_cal['bone_lengths_m'])*1000,
        new_bone_mm=np.array(calibration['bone_lengths_m'])*1000,
        delta_percent=(np.array(calibration['bone_lengths_m'])/old_cal['bone_lengths_m']-1)*100,
        old_palm_mm=np.linalg.norm(old_cal['palm_base_offsets_m'], axis=1)*1000,
        new_palm_mm=np.linalg.norm(calibration['palm_base_offsets_m'], axis=1)*1000,
        inference='image/stereo estimated anatomy, not measured physical truth'))
    # Paired holdout: old and new lengths, same optimizer and hidden image rows.
    validation_seq = [d for d in seq if d['episode'] in episodes[3:]]
    validation = {}
    for label, cal in [('old_lengths', old_cal), ('new_lengths', calibration)]:
        pred, _, _ = optimize(validation_seq, cal, args.validation_steps, args.device, False, True)
        vals = []
        for d in validation_seq:
            a, b = errors(d, pred[d['name']]); hidden = np.arange(len(a))%5 == 2
            valid = d['stereo']['stereo_valid'] & hidden[:, None]
            vals.extend([a[valid], b[valid]])
        validation[label] = distribution(np.concatenate(vals))
    validation.update(metric='hidden left/right pixel residual, supported stereo joints; same v2 optimizer',
                      initialization='image-only WiLoR + stereo translations from non-hidden rows; no cached nn_v5 fit',
                      interpretation='detector consistency on withheld frames, not independent 3D ground truth')
    write(args.output/'calibration/heldout_validation.json', validation)
    reports = []
    from skill_marker_repair import optimize as repair
    for i, d in enumerate(seq):
        write(args.output/'status.json', dict(stage='fitting', current=d['name'], completed_sequences=i, total_sequences=10))
        result, _, logs = optimize([d], calibration, args.steps, args.device)
        joints = result[d['name']]; normal, left, right = action_data(d, joints, calibration)
        targets = json.loads((args.source/'targets'/d['episode']/'targets.json').read_text())
        try:
            ours, repair_report = repair(normal, targets)
        except ValueError as e:
            # A missing cycle must not silently become a fabricated target phase.
            ours = {k:v.copy() for k, v in normal.items()}
            ours['action_valid'][:] = False
            ours['xyz_repair_mask'] = np.zeros(len(joints), bool)
            ours['xyz_unresolved_mask'] = np.ones(len(joints), bool)
            repair_report = dict(status='rejected_missing_cycle', error=str(e))
        directory = args.output/'data'/d['role']/d['episode']; directory.mkdir(parents=True)
        np.savez_compressed(directory/'normal.npz', **normal)
        np.savez_compressed(directory/'ours.npz', **ours)
        np.savez_compressed(directory/'skeleton.npz', frame_index=d['fit']['frame_index'],
            zed_image_timestamp_ns=d['fit']['zed_image_timestamp_ns'], keypoints_camera_m_standard21=joints,
            keypoints_marker_m_standard21=normal['keypoints_marker_m_standard21'],
            fixed_bone_lengths_m=calibration['bone_lengths_m'], fixed_palm_base_offsets_m=calibration['palm_base_offsets_m'],
            stereo_measurement_valid=d['stereo']['stereo_valid'], valid=np.isfinite(joints).all((1, 2)),
            metadata_json=normal['metadata_json'])
        old_left, old_right = errors(d, d['fit']['keypoints_camera_m_standard21'])
        valid = d['stereo']['stereo_valid']
        def edges(state):
            return (np.flatnonzero(state[1:] != state[:-1])+1).tolist()
        report = dict(episode=d['episode'], role=d['role'], frames=len(joints),
            old_reprojection_px=distribution(np.r_[old_left[valid], old_right[valid]]),
            new_reprojection_px=distribution(np.r_[left[valid], right[valid]]),
            exact_bone_max_error_m=float(np.max(np.abs(np.linalg.norm(joints[:, CHILDREN]-joints[:, PARENTS], axis=-1)-calibration['bone_lengths_m']))),
            normal_valid_frames=int(normal['action_valid'].sum()), ours_valid_frames=int(ours['action_valid'].sum()),
            old_grasp_edges=edges(d['normal']['grasp_state']), new_grasp_edges=edges(normal['grasp_state']),
            low_confidence_frames=int(normal['review_required'].sum()),
            tip_supported_frames=int(normal['tip_stereo_supported'].sum()), repair=repair_report)
        write(directory/'report.json', report); write(directory/'optimization.json', logs)
        reports.append(report)
    write(args.output/'summary.json', dict(sequences=reports, frames=sum(r['frames'] for r in reports),
        heldout_validation=validation, elapsed_s=time.monotonic()-start,
        limitations=['No physical bone-length or contact ground truth.', 'Offline future-frame fitting.',
                     'HaWoR is an independent comparison, not a label or metric depth source.',
                     'Quality weights exported; no existing trainer or checkpoint changed.']))
    write(args.output/'status.json', dict(stage='actions_complete_visuals_pending', completed_sequences=10, total_sequences=10))
    print(str(args.output), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'our_data/1112_50_marker')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--calibration-steps', type=int, default=900)
    parser.add_argument('--validation-steps', type=int, default=500)
    main(parser.parse_args())
