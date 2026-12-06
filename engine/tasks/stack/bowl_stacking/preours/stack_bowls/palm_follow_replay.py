"""Compare closed-grasp palm tracking with the original stack-bowls HEAD replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from new_skill_1118_remote_runtime import plain, read, sha, write

RUN = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
SELECTED = RUN / 'calibration120_wall4p5mm'
OUTPUT = SELECTED / 'palm_follow_replay'
SCENE = SELECTED / 'scene'
CALIBRATION = RUN / 'calibration.simulation.json'
RECIPE = 'stack_bowls_head_palm_follow_v1'
PALM_JOINTS = [0, 5, 9, 13, 17]
MAX_FRAME_GAP_NS = 120_000_000
REOPEN_TRANSITION_FRAMES = 3
EXAMPLES = ('episode_20261130_103906_095321_246152', 'episode_20261130_103125_373818_d74eca')


def palm_geometry(joints, valid):
    palm = joints[:, PALM_JOINTS].astype(np.float64)
    centered = palm - palm.mean(axis=1, keepdims=True)
    good_rows = np.flatnonzero(valid & np.isfinite(centered).all(axis=(1, 2)))
    good = np.zeros(len(palm), dtype=bool)
    if len(good_rows):
        spread = np.linalg.svd(centered[good_rows], compute_uv=False)
        good[good_rows] = (spread[:, 1] >= .006) & (spread[:, 1] >= .12 * spread[:, 0])
    return centered, good


def relative_palm(reference, current):
    """Fit the proper rotation taking the anchor palm to the same joints now."""
    left, _, right_t = np.linalg.svd(reference.T @ current)
    sign = np.linalg.det(right_t.T @ left.T)
    rotation = right_t.T @ np.diag([1., 1., sign]) @ left.T
    residual = np.sqrt(np.mean(np.sum((reference @ rotation.T - current) ** 2, axis=1)))
    return rotation, residual


def blend_rotation(first, second, weight):
    relative = Rotation.from_matrix(first.T @ second).as_rotvec()
    return first @ Rotation.from_rotvec(weight * relative).as_matrix()


def closed_spans(closed, stamps):
    rows = np.flatnonzero(closed)
    splits = np.flatnonzero((np.diff(rows) > 1) | (np.diff(stamps[rows]) > MAX_FRAME_GAP_NS)) + 1
    return [span for span in np.split(rows, splits) if len(span)]


def use_palm(ours, normal, joints, observed):
    stamps = ours['head_image_timestamp_ns']
    grip = ours['grasp_state']
    grasp_valid = ours['grasp_valid']
    usable = normal['action_valid'] & ours['position_valid'] & ours['marker_valid']
    palms, palm_valid = palm_geometry(joints, observed & ours['marker_valid'])
    anchor_valid = ours['action_valid'] & palm_valid & grasp_valid & (grip == 0)
    rotations = ours['rotation_matrix'].copy()
    orientation_valid = ours['orientation_valid'].copy()
    method = np.zeros(len(grip), dtype='u1')
    anchor_row = np.full(len(grip), -1, dtype='i4')
    fit_rms = np.full(len(grip), np.nan)

    for span in closed_spans(grasp_valid & (grip == 1), stamps):
        begin, end = int(span[0]), int(span[-1]) + 1
        if begin == 0 or not (grasp_valid[begin-1] and grip[begin-1] == 0):
            continue
        anchors = np.flatnonzero(anchor_valid[:begin] & (stamps[begin]-stamps[:begin] <= 240_000_000))
        if not len(anchors):
            continue
        anchor = int(anchors[-1])
        if np.any(np.diff(stamps[anchor:begin+1]) > MAX_FRAME_GAP_NS) or np.any(grip[anchor:begin] != 0):
            continue
        reference = palms[anchor]
        anchor_rotation = ours['rotation_matrix'][anchor]
        residual_limit = max(.003, .18 * np.sqrt(np.mean(np.sum(reference**2, axis=1))))
        stop = min(len(grip), end+REOPEN_TRANSITION_FRAMES)
        for row in range(begin, stop):
            if row >= end and (grip[row] != 0 or not grasp_valid[row] or
                               stamps[row]-stamps[row-1] > MAX_FRAME_GAP_NS or not method[end-1]):
                break
            if not (usable[row] and palm_valid[row]):
                continue
            relative, residual = relative_palm(reference, palms[row])
            fit_rms[row] = residual
            if residual > residual_limit:
                continue
            carried = relative @ anchor_rotation
            mode = 1
            if row >= end:
                if ours['orientation_valid'][row]:
                    weight = (row-end+1) / (REOPEN_TRANSITION_FRAMES+1)
                    carried = blend_rotation(carried, ours['rotation_matrix'][row], weight)
                    mode = 2
                else:
                    mode = 3
            rotations[row] = carried
            orientation_valid[row] = True
            anchor_row[row] = anchor
            method[row] = mode
    return rotations, orientation_valid, method, anchor_row, fit_rms


def prepare(name):
    from review_hawor_gripper_orientation import replace_rotation

    source = RUN / 'actions' / name / 'actions_marker_ours.npz'
    normal_path = RUN / 'baseline/episodes' / name / 'head/normal.npz'
    hand_path = RUN / 'hawor/head' / name / 'hawor.npz'
    original_replay = json.loads((SELECTED / 'physical_replay' / f'{name}.json').read_text())
    assert original_replay['source_actions_sha256'] == sha(source)
    out = OUTPUT / 'actions' / name
    out.mkdir(parents=True, exist_ok=True)
    destination = out / 'actions_marker_ours.npz'
    provenance = dict(recipe=RECIPE, original_sha256=sha(source), normal_sha256=sha(normal_path),
                      hawor_sha256=sha(hand_path), code_sha256=sha(Path(__file__)))
    receipt = out / 'palm_follow.json'
    if receipt.is_file() and destination.is_file():
        saved = json.loads(receipt.read_text())
        if saved['provenance'] == provenance and saved['candidate_action_sha256'] == sha(destination):
            return

    ours, normal = read(source), read(normal_path)
    with np.load(hand_path, allow_pickle=False) as hand:
        joints, observed = hand['joints_marker_m'][0], hand['valid'][0]
        np.testing.assert_array_equal(hand['frame_index'], ours['frame_index'])
        np.testing.assert_array_equal(hand['image_timestamp_ns'], ours['head_image_timestamp_ns'])
        np.testing.assert_array_equal(hand['marker_valid'], ours['marker_valid'])
    aligned = ('frame_index', 'head_image_timestamp_ns', 'time_s', 'grasp_state', 'grasp_valid')
    for key in aligned:
        np.testing.assert_array_equal(ours[key], normal[key])
    np.testing.assert_array_equal(ours['action_valid'], normal['action_valid'] & ours['orientation_valid'])

    rotations, valid, method, anchor, fit = use_palm(ours, normal, joints, observed)
    # Reapply original non-rotation validity to permit real measured palms to supply new rotations.
    base = {**ours, 'pose_valid': normal['pose_valid'], 'action_valid': normal['action_valid']}
    result = replace_rotation(base, rotations, valid, RECIPE)
    metadata = json.loads(str(ours['metadata_json']))
    metadata.update(stage='stack_bowls_palm_follow_replay_candidate', recipe_id=RECIPE,
                    preview_candidate=True, source_recipe='ours_hawor_pinch_v1',
                    orientation_source='original pinch until closure, then anchored HaWoR relative palm rotation',
                    palm_joints_standard21=PALM_JOINTS, reopen_slerp_frames=REOPEN_TRANSITION_FRAMES,
                    original_binary_grasp_preserved=True, candidate_provenance=provenance)
    result.update(metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                  orientation_valid=valid, palm_follow_mode=method, palm_anchor_source_row=anchor,
                  palm_alignment_rms_m=fit)
    for key in (*aligned, 'position_marker_m', 'position_valid', 'marker_valid'):
        np.testing.assert_array_equal(result[key], ours[key])
    np.testing.assert_array_equal(result['T_marker_grasp'][:, :3, 3], ours['T_marker_grasp'][:, :3, 3])
    np.testing.assert_array_equal(result['action'][:, [0, 1, 2, 9]], ours['action'][:, [0, 1, 2, 9]])
    np.testing.assert_array_equal(result['rotation_matrix'][method==0], ours['rotation_matrix'][method==0])
    assert not np.any(ours['action_valid'] & ~result['action_valid'])
    added = result['action_valid'] & ~ours['action_valid']
    assert (method[added] > 0).all() and observed[added].all() and ours['marker_valid'][added].all()
    rotations = result['rotation_matrix'][result['action_valid']]
    np.testing.assert_allclose(rotations.transpose(0, 2, 1) @ rotations,
                               np.broadcast_to(np.eye(3), rotations.shape), rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(rotations), 1., rtol=0, atol=1e-7)
    np.testing.assert_array_equal(result['action'][result['action_valid'], 3:9],
                                  rotations[:, :, :2].reshape(-1, 6))
    temporary = out / 'palm_follow.partial.npz'
    np.savez_compressed(temporary, **result)
    temporary.replace(destination)
    write(receipt, dict(episode=name, provenance=provenance, candidate_action_sha256=sha(destination),
                        closed_palm_frames=int((method == 1).sum()), reopen_transition_frames=int((method >= 2).sum()),
                        added_valid_frames=int(added.sum()),
                        added_valid_source_indices=ours['frame_index'][added]))


def step_turns(action):
    stamps = action['head_image_timestamp_ns']
    valid = action['action_valid']
    adjacent = np.flatnonzero(valid[1:] & valid[:-1] & (np.diff(stamps) <= MAX_FRAME_GAP_NS)) + 1
    rotation = action['rotation_matrix']
    dot = np.einsum('ijk,ijk->i', rotation[adjacent], rotation[adjacent-1])
    angles = np.full(len(stamps), np.nan)
    angles[adjacent] = np.degrees(np.arccos(np.clip((dot-1)/2, -1, 1)))
    return angles


def replay(names, all_names, subset):
    from replay import BowlRig, replay_one

    for target in (OUTPUT, SCENE, RUN / 'object_tracks'):
        assert target.resolve() == target
    alias = OUTPUT / 'object_tracks'
    if not alias.is_symlink():
        alias.symlink_to(RUN / 'object_tracks', target_is_directory=True)
    assert alias.resolve() == RUN / 'object_tracks'
    simulator = BowlRig(SCENE, CALIBRATION, np.array([[-.43,.18],[-.20,.40]]))
    scene_sha = sha(SCENE / 'scene.xml')
    rows = []
    try:
        for name in names:
            directory = OUTPUT / 'actions' / name
            prepared = json.loads((directory / 'palm_follow.json').read_text())
            original_path = RUN / 'actions' / name / 'actions_marker_ours.npz'
            candidate_path = directory / 'actions_marker_ours.npz'
            old = json.loads((SELECTED / 'physical_replay' / f'{name}.json').read_text())
            assert old['source_actions_sha256'] == prepared['provenance']['original_sha256'] == sha(original_path)
            assert prepared['candidate_action_sha256'] == sha(candidate_path)
            new, _ = replay_one(simulator, OUTPUT, name, all_names.index(name), scene_sha)
            for key in ('trial', 'scene_xml_sha256', 'object_track_sha256', 'source_frame_count',
                        'initial_upper_xy_m', 'initial_lower_xy_m', 'distractors'):
                assert old[key] == plain(new[key]), (name, key)
            a, b = read(original_path), read(candidate_path)
            angle_a, angle_b = step_turns(a), step_turns(b)
            closed = (a['grasp_state']==1) & np.r_[False, a['grasp_state'][:-1]==1]
            same_pairs = closed & np.isfinite(angle_a) & np.isfinite(angle_b)
            if name == EXAMPLES[0]:
                focus = 80
            elif name == EXAMPLES[1]:
                focus = 59
            else:
                focus = None
            row = dict(episode=name, original=old, candidate=new, preparation=prepared,
                       paired_closed_frames=int(same_pairs.sum()),
                       original_paired_closed_jumps_ge30=int((same_pairs & (angle_a >= 30)).sum()),
                       candidate_paired_closed_jumps_ge30=int((same_pairs & (angle_b >= 30)).sum()),
                       original_all_closed_pairs=int(np.count_nonzero(closed & np.isfinite(angle_a))),
                       candidate_all_closed_pairs=int(np.count_nonzero(closed & np.isfinite(angle_b))),
                       original_all_closed_jumps_ge30=int((closed & (angle_a >= 30)).sum()),
                       candidate_all_closed_jumps_ge30=int((closed & (angle_b >= 30)).sum()))
            if focus is not None:
                row['focus'] = dict(frame=focus, original_turn_deg=angle_a[focus], candidate_turn_deg=angle_b[focus],
                                    original_valid=bool(a['action_valid'][focus]), candidate_valid=bool(b['action_valid'][focus]),
                                    palm_anchor=int(b['palm_anchor_source_row'][focus]),
                                    original_xyz_mm=a['position_marker_m'][focus]*1000,
                                    candidate_xyz_mm=b['position_marker_m'][focus]*1000)
            rows.append(row)
            print(json.dumps(dict(episode=name, original_success=old['success'], candidate_success=new['success'],
                                  original_lifted=old['lifted'], candidate_lifted=new['lifted'],
                                  original_stop=old['exclusive_stop_row'], candidate_stop=new['exclusive_stop_row'])), flush=True)
    finally:
        simulator.close()
    aggregates = {}
    for side in ('original', 'candidate'):
        aggregates[side] = {k:sum(row[side][k] for row in rows)
                            for k in ('success', 'lifted', 'complete_grasp_cycle', 'included_frame_count')}
        for metric in ('paired_closed_jumps_ge30', 'all_closed_pairs', 'all_closed_jumps_ge30'):
            aggregates[side][metric] = sum(row[f'{side}_{metric}'] for row in rows)
    result = dict(status='complete', recipe=RECIPE, scene=str(SCENE), scene_sha256=scene_sha,
                  cameras=['head'], total=len(rows), aggregates=aggregates,
                  paired_closed_frames=sum(r['paired_closed_frames'] for r in rows),
                  added_valid_frames=sum(r['preparation']['added_valid_frames'] for r in rows),
                  per_episode=rows)
    write(OUTPUT / ('example_comparison.json' if subset else 'comparison.json'), result)
    print(json.dumps(dict(total=len(rows), aggregates=aggregates,
                          added_valid_frames=result['added_valid_frames'])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'replay'))
    parser.add_argument('--examples', action='store_true')
    args = parser.parse_args()
    assert OUTPUT.resolve() == OUTPUT
    OUTPUT.mkdir(exist_ok=True)
    verified = json.loads((RUN / 'head_transfer_complete.json').read_text())
    split = json.loads((RUN / 'training_dataset/split.json').read_text())
    all_names = split['train'] + split['validation']
    assert verified['status'] == 'verified' and verified['cameras'] == ['head']
    assert len(all_names) == 50 and set(all_names) == set(verified['episodes'])
    names = list(EXAMPLES) if args.examples else all_names
    if args.phase == 'prepare':
        for name in names:
            prepare(name)
        print(f'Prepared {len(names)} HEAD palm-follow paths in {OUTPUT}', flush=True)
    else:
        replay(names, all_names, args.examples)


if __name__ == '__main__':
    main()
