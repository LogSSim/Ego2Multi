"""Export the user-selected five-FIX HaWoR-pinch candidate without refitting."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import numpy as np

from build_skill_marker_gripper_compare import read, write, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();review=args.review.resolve();output=args.output.resolve()
    manifest=json.loads((review/'manifest.json').read_text())
    report=json.loads((review/'orientation_review/summary.json').read_text())
    validation=json.loads((review/'orientation_review/delivery_validation.json').read_text())
    assert validation['status']=='passed' and report['camera']=='fix'
    assert len(manifest['episodes'])==5 and report['frames']==728
    output.mkdir(parents=True,exist_ok=False)
    recipe=dict(id='ours_hawor_pinch_v1',name='ours',selection_date='2026-11-18',
        position_source='legacy nn_v5 metric stereo thumb/index fingertip midpoint',
        position_filter=dict(method='timestamp Gaussian',sigma_s=.10,support_each_side_s=.30,
                             max_point_displacement_m=.02,max_frame_gap_s=.12,
                             split_at_grasp_invalid_and_gaps=True,event_endpoints_locked=True),
        orientation_source='official temporal HaWoR, actual FIX sequence, anatomical left hand',
        orientation_frame=dict(x='normalize(index_tip - thumb_tip)',
            y='normalize(project_perpendicular_to_x(tip_midpoint - MCP_midpoint))',z='cross(x,y)',
            min_tip_gap_m=.015,min_orthogonal_approach_m=.015,degenerate='invalid, not filled'),
        new_orientation_filter=False,grasp_source='exact original nn_v5 baseline binary sequence',
        close_threshold=.90,reopen_threshold=1.,closure_hold=False,
        target_distance_monotonic_constraint=False,offline_future_frames_used=True,
        action_encoding='XYZ metres + R[:, :2].reshape(6) + grasp (0=open, 1=closed)',
        coordinate_frame='physical primary marker',evaluation_priority=['midpoint XYZ','gripper SO(3) orientation'])
    selection=dict(status='selected_by_user',recipe=recipe,roles=['fix'],episodes=manifest['episodes'],
        total_frames=0,exports=[],head_processed=False,full_batch_processed=False,training_started=False,
        previous_primary=manifest.get('primary_ours'),review_root=str(review),
        ground_truth_pose_evaluation_completed=False,
        auxiliary_review_metrics=report['variants']['hawor_pinch'],sources_preserved=True)
    for ep in manifest['episodes']:
        source=review/'orientation_review'/ep/'hawor_pinch.npz'
        sidecar=json.loads((source.parent/'episode.json').read_text())
        assert sidecar['validation']['status']=='passed'
        assert sha(source)==sidecar['candidate_sha256'][str(source)]
        candidate=read(source);baseline=read(review/'data/fix'/ep/'old_xyz20.npz')
        original_hash=sha(source);data={k:v.copy() for k,v in candidate.items()}
        for key in ['position_marker_m','grasp_state','frame_index','time_s','head_image_timestamp_ns']:
            np.testing.assert_array_equal(data[key],baseline[key])
        np.testing.assert_array_equal(data['action'][:,[0,1,2,9]],baseline['action'][:,[0,1,2,9]])
        metadata=json.loads(str(data['metadata_json']))
        metadata.update(stage='selected_ours_hawor_pinch',recipe_id=recipe['id'],recipe=recipe,
            purpose='user-selected FIX pilot actions; full batch and HEAD not processed',
            selected_candidate_source=str(source),selected_candidate_sha256=original_hash,
            current_ours_xyz_preserved=True,original_binary_grasp_preserved=True,
            original_rotation_preserved=False,original_grasp_and_rotation_preserved=False)
        data['metadata_json']=np.asarray(json.dumps(metadata,ensure_ascii=False))
        dest=output/'data/fix/ours'/ep;dest.mkdir(parents=True)
        path=dest/'actions_marker_ours.npz';np.savez_compressed(path,**data)
        saved=read(path)
        for key,value in candidate.items():
            if key!='metadata_json':np.testing.assert_array_equal(saved[key],value)
        prior=json.loads((review/'viewer/fix'/ep/'episode.json').read_text());frames=[]
        for frame,extra in zip(prior['frames_data'],sidecar['frames_data'],strict=True):
            value=extra['models']['hawor_pinch']['variants']['normal']
            images={eye:str((review/'viewer/fix'/ep/name).resolve()) for eye,name in value['images'].items()}
            assert all(Path(name).is_file() for name in images.values())
            frames.append(dict(row=frame['row'],index=frame['index'],time_s=frame['time_s'],
                timestamp_ns=frame['timestamp_ns'],valid=value['valid'],rendered=images))
        write(dest/'rendered_frames.json',dict(source_review=str(source.parent/'episode.json'),frames=frames))
        selection['exports'].append(dict(role='fix',episode=ep,frames=len(frames),path=str(path),
            source=str(source),source_sha256=original_hash,sha256=sha(path),numeric_arrays_exactly_preserved=True))
        selection['total_frames']+=len(frames)
        assert sha(source)==original_hash
    assert selection['total_frames']==728
    write(output/'selection.json',selection)
    write(output/'validation.json',dict(status='passed',episodes=5,frames=728,
        all_candidate_numeric_arrays_exact=True,baseline_xyz_grasp_timestamps_exact=True,
        rendered_images_checked=1456,head_export_created=False,source_candidates_unchanged=True))
    shutil.copyfile(__file__,output/Path(__file__).name)
    print(json.dumps(dict(status='selected',output=str(output),frames=728,roles=['fix'])),flush=True)


if __name__=='__main__':main()
