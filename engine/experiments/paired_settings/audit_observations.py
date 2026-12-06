"""Record the effective observation protocol beside the immutable training manifests."""
from pathlib import Path
from settings import CODE, OUT, RULE, read, sha, write


def main():
    root = OUT / 'audit'
    training = read(root / 'training.json')
    cells = read(root / 'results.json')['cells']
    verified = {}
    descriptions = []
    for fit in training:
        task, setting = fit['task'], fit['setting']
        manifest = Path(fit['paths']['marker_data']) / 'manifest.json'
        assert fit['marker_manifest'] == sha(manifest)
        rows = [v for v in cells if v['task'] == task and v['setting'] == setting and v['method'] == 'ours']
        verified[f'{task}/{setting}'] = dict(
            training_manifest_sha256=fit['marker_manifest'],
            archived_training_selections_checked=fit['training_source_choices_checked'],
            cells_with_observation_logs=sum(v.get('observations',0)>0 for v in rows),
            native_updates_checked=sum(v.get('observations',0) for v in rows),
            native_updates_using_side=sum(v.get('updates_using_side',0) for v in rows),
            native_objects_using_side=sum(v.get('objects_using_side',0) for v in rows),
            reused_previously_audited_cells=sum('prior_audit_sha256' in v for v in rows),
        )
        dropout = read(manifest).get('front_augmentation',{}).get('dropout')
        if dropout and 'reset' in dropout:
            descriptions.append(dict(task=task, setting=setting, manifest_sha256=fit['marker_manifest'],
                field='front_augmentation.dropout', stored_description=dropout,
                effective_behavior='When front is dropped, use the side-only estimate if valid. Otherwise mask the object.'))
    files = ['pose_source.py','priority_sensors.py','red_data.py','lemon_data.py','stack_data.py','native_drawer_data.py','eval_pair.py']
    write(root/'observation_protocol.json', dict(rule=RULE, selection_order=['valid front RGB-D','valid side RGB-D','masked'],
        independent_per_object=True, neural_image_channels_per_view=3, neural_image_type='RGB',
        depth_use='estimate supported object pose components', legacy_description_corrections=descriptions,
        archived_manifests_mutated=False, verified=verified, implementation_sha256={name:sha(CODE/name) for name in files}))


if __name__ == '__main__':
    main()

