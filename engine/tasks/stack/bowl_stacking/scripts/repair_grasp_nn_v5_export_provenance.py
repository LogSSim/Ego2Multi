#!/usr/bin/env python3
"""Repair early batch export provenance metadata without changing any arrays.

Run only with the batch export watcher stopped. This migrates staging-source
references to durable center files and refreshes the export completion hashes.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

import export_grasp_nn_v5_robot_batch as export


def fingerprint(data):
    h=hashlib.sha256()
    for key in sorted(k for k in data if k!='metadata_json'):
        value=np.asarray(data[key])
        h.update(key.encode());h.update(value.dtype.str.encode())
        h.update(str(value.shape).encode());h.update(value.tobytes())
    return h.hexdigest()


def update_metadata(path, mutate):
    data=export.load(path);before=fingerprint(data)
    meta=json.loads(str(data['metadata_json']));mutate(meta)
    data['metadata_json']=np.asarray(json.dumps(meta,ensure_ascii=False,allow_nan=False))
    np.savez_compressed(path,**data)
    assert fingerprint(export.load(path))==before, 'Non-metadata array changed: '+str(path)
    companion=path.with_suffix('.json')
    doc=json.loads(companion.read_text());frames=doc['frames']
    doc['metadata']=meta;export.write_json(companion,doc)
    assert json.loads(companion.read_text())['frames']==frames
    return before


def main():
    batch=Path(sys.argv[1] if len(sys.argv)>1 else export.ROOT/'our_data/policy_data').resolve()
    release=batch/'replay_upload/nn_v5';centers=batch/'nn_v5_robot'
    wrapper=str(Path(export.__file__).resolve());wrapper_hash=export.sha(wrapper)
    records=[];completed={}
    for marker in sorted(release.glob('trajectory_*/export_complete.json')):
        target=marker.parent;saved=json.loads(marker.read_text());name=saved['episode']
        local=centers/'episodes'/name
        checks={}
        for label in ('raw','smoothed'):
            for frame in ('camera','base'):
                p=local/f'grasp_center_{frame}_nn_v5_{label}.npz'
                def update_source(meta):
                    meta['source_sha256'][wrapper]=wrapper_hash
                checks[str(p.relative_to(batch))]=update_metadata(p,update_source)
                for suffix in ('.npz','.json'):
                    export.legacy.copy(p.with_suffix(suffix),target/'source_grasp_center'/p.with_suffix(suffix).name)
            p=target/f'robot_nn_v5_{label}.npz'
            def update_robot(meta):
                meta['source_sha256']={str((local/filename).resolve()):export.sha(local/filename) for filename in (
                    f'grasp_center_base_nn_v5_{label}.npz',f'grasp_center_camera_nn_v5_{label}.npz','gripper_signals.csv')}
                meta['source_grasp_center_metadata']=json.loads(str(export.load(local/f'grasp_center_base_nn_v5_{label}.npz')['metadata_json']))
                meta['processing_script_sha256']=wrapper_hash
            checks[str(p.relative_to(batch))]=update_metadata(p,update_robot)
            data=export.load(p);meta=json.loads(str(data['metadata_json']))
            for source,digest in meta['source_sha256'].items():
                assert '.staging/' not in source and Path(source).is_file()
                assert export.sha(source)==digest
        saved['source_sha256'][wrapper]=wrapper_hash
        saved['source_signature']=hashlib.sha256(json.dumps(saved['source_sha256'],sort_keys=True).encode()).hexdigest()
        saved['output_files']={p.relative_to(target).as_posix():export.sha(p) for p in target.rglob('*') if p.is_file() and p!=marker}
        export.write_json(marker,saved);completed[name]=saved
        records.append(dict(episode=name,frames=saved['frames'],nonmetadata_array_fingerprints=checks,
            all_nonmetadata_arrays_unchanged=True,all_persistent_source_paths_exist_and_hash_match=True))
    confirmation=json.loads((batch/'camera_calibration_confirmation.json').read_text())
    export.initialize_release(batch,Path(confirmation['calibration_path']),confirmation)
    export.legacy.copy(Path(__file__),release/'processing_code/scripts'/Path(__file__).name)
    manifest=json.loads((batch/'remote_transfer_manifest.json').read_text())
    names=sorted({Path(r['path']).parts[0] for r in manifest['files']})
    frames=sum(Path(r['path']).parent.name=='frames' and r['path'].endswith('.npz') for r in manifest['files'])
    export.write_json(centers/'provenance_metadata_repair.json',dict(status='passed',episodes=records,
        repaired_episodes=len(records),numeric_arrays_changed=0,checked_utc=export.now()))
    export.publish(batch,names,completed,{},frames)
    print(json.dumps(dict(status='passed',repaired_episodes=len(records),numeric_arrays_changed=0),indent=2))


if __name__=='__main__':main()
