"""Rotation-only replay comparison using 50%-overlapping HaWoR windows."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np

from hawor_pinch_frame import frames_from_joints
from new_skill_1118_remote_runtime import read, sha, write

ROOT = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
OUT = ROOT / 'trajectory_audit/overlapping_hawor'
SCENE = ROOT / 'calibration120_with_distractors/scene'
SCENE_SHA = sha(SCENE / 'scene.xml')
PINCH_WEIGHTS = np.sin(np.pi * (np.arange(16) + .5) / 16) ** 2
EXAMPLE = 'episode_20261130_103906_095321_246152'
NAMES = OUT / 'episodes.json'


def delta(R, use):
    i = np.flatnonzero(use)
    dot = (np.einsum('ijk,ijk->i', R[i - 1], R[i]) - 1.) / 2.
    return np.rad2deg(np.arccos(np.clip(dot, -1., 1.)))


def distribution(R, use):
    values = delta(R, use)
    return dict(n=len(values), jumps_ge30=int((values >= 30).sum()),
                jumps_ge60=int((values >= 60).sum()),
                p95_deg=float(np.percentile(values, 95)) if len(values) else None)


def action_labels(model, name, contract):
    from review_hawor_gripper_orientation import replace_rotation
    hpath = ROOT / 'hawor/head' / name
    source = ROOT / 'actions' / name / 'actions_marker_ours.npz'
    original = read(source)
    h = read(hpath / 'hawor.npz')
    original_contract = json.loads((hpath / 'inference.json').read_text())['runtime']
    for key in ('checkpoint_sha256', 'config_sha256', 'mano_sha256'):
        assert contract[key] == original_contract[key]
    np.testing.assert_array_equal(h['frame_index'], original['frame_index'])
    np.testing.assert_array_equal(h['image_timestamp_ns'], original['head_image_timestamp_ns'])
    n = len(h['frame_index'])
    both_closed = np.r_[False, (original['grasp_state'][:-1] == 1) & (original['grasp_state'][1:] == 1)]
    paired = np.r_[False, original['action_valid'][:-1] & original['action_valid'][1:]] & both_closed
    cut = np.zeros(n, bool)

    joints = h['joints_camera_m'][0].astype(float)
    joints -= joints[:, :1]
    total = np.zeros_like(joints)
    weight = np.zeros(n)
    updated = np.zeros(n, bool)
    first_input = hpath / 'input/000000.png'
    height, width = cv2.imread(str(first_input)).shape[:2]
    ids = np.flatnonzero(h['valid'][0])
    n_extra = 0
    for seg in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
        if not len(seg):
            continue
        weight[seg] = PINCH_WEIGHTS[np.arange(len(seg)) % 16]
        total[seg] = joints[seg] * weight[seg, None, None]
        boundaries = seg[16::16]
        cut[boundaries] = True
        for seam in boundaries[both_closed[boundaries]]:
            k = int(seam - seg[0])
            rows = seg[k - 8:k + 8]
            if len(rows) < 16:
                continue
            pred = model.inference([str(hpath / 'input' / f'{r:06d}.png') for r in rows],
                                   h['boxes_xyxy'][0, rows].copy(), img_focal=float(h['K'][0, 0]),
                                   img_center=[width / 2, height / 2], do_flip=True)
            result = model.mano(global_orient=pred['pred_rotmat'][:, :1].cuda(),
                                hand_pose=pred['pred_rotmat'][:, 1:].cuda(),
                                betas=pred['pred_shape'].cuda(), pose2rot=False)
            estimated = result.joints.cpu().numpy().astype(float)
            estimated[..., 0] *= -1
            estimated -= estimated[:, :1]
            total[rows] += estimated * PINCH_WEIGHTS[:, None, None]
            weight[rows] += PINCH_WEIGHTS
            updated[rows] = True
            n_extra += 1
    assert np.all(weight[updated] > 0)
    updated &= h['marker_valid']
    rows = np.flatnonzero(updated)
    local_joints = np.full_like(joints, np.nan)
    R_marker_camera = h['T_camera_marker'][rows, :3, :3].transpose(0, 2, 1)
    local_joints[rows] = np.einsum('nij,nkj->nki', R_marker_camera,
                                   total[rows] / weight[rows, None, None])
    alternative, usable, geometry = frames_from_joints(local_joints, updated)
    use = usable & original['orientation_valid'] & original['action_valid']
    rotation = original['rotation_matrix'].copy()
    rotation[use] = alternative[use]
    result = replace_rotation(original, rotation, original['orientation_valid'],
                              'closed_seam_overlap_16_stride_8')
    result['orientation_tip_gap_m'][use] = geometry['gap_m'][use]
    result['orientation_approach_lever_m'][use] = geometry['approach_lever_m'][use]
    meta = json.loads(str(original['metadata_json']))
    meta.update(stage='HAWoR closed-seam temporal overlap diagnostic',
                offline_rotation_only=True, original_validity_preserved=True,
                source_training_label_sha256=sha(source))
    result['metadata_json'] = np.asarray(json.dumps(meta))
    for key in ('position_marker_m', 'action_valid', 'pose_valid', 'orientation_valid',
                'frame_index', 'head_image_timestamp_ns', 'grasp_state', 'grasp_valid'):
        np.testing.assert_array_equal(result[key], original[key])
    np.testing.assert_array_equal(result['T_marker_grasp'][:, :3, 3], original['T_marker_grasp'][:, :3, 3])
    dest = OUT / 'actions' / name
    dest.mkdir(parents=True, exist_ok=True)
    temp = dest / 'actions.partial.npz'
    np.savez_compressed(temp, **result)
    temp.replace(dest / 'actions_marker_ours.npz')
    row = dict(episode=name, new_windows=n_extra, rotations_changed=int(use.sum()),
               geometry_rejected=int((updated & original['action_valid'] & ~usable).sum()),
               baseline_boundary=distribution(original['rotation_matrix'], paired & cut),
               overlap_boundary=distribution(rotation, paired & cut),
               baseline_interior=distribution(original['rotation_matrix'], paired & ~cut),
               overlap_interior=distribution(rotation, paired & ~cut))
    if name == EXAMPLE:
        one = np.arange(n) == 80
        row['sample_79_80_deg'] = dict(original=float(delta(original['rotation_matrix'], one)[0]),
                                      overlap=float(delta(rotation, one)[0]))
    write(dest / 'summary.json', row)
    print(json.dumps(row), flush=True)


def infer():
    from run_hawor_fixed_review import load_model
    ready = sorted(p.name for p in (ROOT / 'actions').iterdir()
                   if (p / 'receipt.json').is_file() and (ROOT / 'object_tracks' / f'{p.name}.json').is_file())
    names = [n for n in ready if json.loads((ROOT / 'object_tracks' / f'{n}.json').read_text())['estimator_version'] == 2]
    assert EXAMPLE in names
    write(NAMES, names)
    model, contract = load_model()
    for name in [EXAMPLE] + [n for n in names if n != EXAMPLE]:
        if not (OUT / 'actions' / name / 'summary.json').exists():
            action_labels(model, name, contract)


def replay():
    from replay import replay_one
    from simulation import BowlRig
    split = json.loads((ROOT / 'training_dataset/split.json').read_text())
    all_names = split['train'] + split['validation']
    names = json.loads(NAMES.read_text())
    link = OUT / 'object_tracks'
    if not link.is_symlink():
        link.symlink_to(ROOT / 'object_tracks', target_is_directory=True)
    rig = BowlRig(SCENE, ROOT / 'calibration.simulation.json', np.array([[-.43, .18], [-.20, .40]]))
    rows = []
    try:
        for name in names:
            original, _ = replay_one(rig, ROOT, name, all_names.index(name), SCENE_SHA)
            overlap, _ = replay_one(rig, OUT, name, all_names.index(name), SCENE_SHA)
            for key in ('included_frame_count', 'complete_grasp_cycle', 'scene_xml_sha256', 'object_track_sha256'):
                assert original[key] == overlap[key]
            if name == EXAMPLE:
                def loss_since_close(path):
                    commands = read(path)
                    state = commands['source_grasp_state']
                    return [int(np.flatnonzero(state == 1)[0]), int(np.flatnonzero(state == 1)[-1])]
                first_last_closed = loss_since_close(OUT / 'physical_replay' / f'{name}.npz')
            else:
                first_last_closed = None
            metrics = ('success', 'lifted', 'max_lift_mm', 'lift_with_two_fingers_s', 'stable_release_s',
                       'complete_grasp_cycle', 'included_frame_count', 'two_finger_contact')
            row = json.loads((OUT / 'actions' / name / 'summary.json').read_text())
            row.update(original={k: original[k] for k in metrics}, overlap={k: overlap[k] for k in metrics},
                       first_last_closed=first_last_closed)
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        rig.close()
    aggregate = {mode: {metric: sum(int(row[mode][metric]) for row in rows)
                        for metric in ('success', 'lifted', 'complete_grasp_cycle', 'two_finger_contact')}
                 for mode in ('original', 'overlap')}
    counts = {group: {metric: sum(row[group][metric] for row in rows) for metric in ('n', 'jumps_ge30', 'jumps_ge60')}
              for group in ('baseline_boundary', 'overlap_boundary', 'baseline_interior', 'overlap_interior')}
    write(OUT / 'summary.json', dict(episodes=len(rows), scene_sha256=SCENE_SHA,
          comparison='same HEAD observations, boxes, weights, validity mask, XYZ and gripper bits, recorded timestamps and bowl poses',
          counts=counts, aggregate=aggregate, runs=rows))
    print(json.dumps(dict(n=len(rows), counts=counts, aggregate=aggregate)), flush=True)


if __name__ == '__main__':
    {'infer': infer, 'replay': replay}[sys.argv[1]]()

