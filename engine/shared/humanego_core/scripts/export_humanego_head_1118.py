#!/usr/bin/env python3
"""Export the two completed H20 runs and frozen real training-input fixtures."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch

from humanego_head_1118_data import load_pair
from ict_6d_policy import make_policy
from train_humanego_head_1118 import configuration


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    destination = args.output.resolve()
    assert destination.is_relative_to('/opt/ego2multi/workspace/others/humanego')
    destination.mkdir(parents=True, exist_ok=False)
    common = json.loads(args.config.read_text())
    experiment = Path(common['output'])
    assert json.loads((experiment/'pipeline_status.json').read_text())['phase'] == 'complete'
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    for variant in ['head_marker_ICT', 'head_obj_ICT']:
        run, bundle = experiment/'runs'/variant, destination/variant
        bundle.mkdir()
        status = json.loads((run/'status.json').read_text())
        assert status['status'] == 'complete' and status['epoch'] == 400
        checkpoint = torch.load(run/'best.pt', map_location='cpu', weights_only=False)
        assert checkpoint['variant'] == variant and checkpoint['epoch'] == status['best_epoch']
        for relative, expected in checkpoint['identity']['sources'].items():
            assert sha(root/relative) == expected, relative
            target = bundle/'source_snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, target)
        for name in ['best.pt','config.json','normalization.json','split.json','status.json',
                     'dataset.json','best_validation.json','metrics.json','identity.json',
                     'train_curve.png','eval_curve.png','validation_best.jpg']:
            shutil.copy2(run/name, bundle/name)
        for relative in ['preprocess/EmbodimentCleanRGB.py','scripts/prepare_ict_object_6d.py',
                         'scripts/extract_skill_marker_conditions.py','scripts/segment_pickplace_targets.py',
                         'scripts/lemon_multiview_data.py']:
            target = bundle/'source_snapshot'/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root/relative, target)
        cfg = configuration(common, variant, run)
        train, validation, stats, split = load_pair(Path(common['prepared']), variant, cfg, checkpoint['stats'])
        train.enable_augmentation = False
        selections = [(validation, i) for i in [0,len(validation)//2,len(validation)-1]]
        missing = next((i for i,p in enumerate(train.samples)
                        if 'obj1' not in json.loads(Path(p).read_text())['entities']['objects']), None)
        if missing is not None:
            selections.append((train, missing))
        model = make_policy(dict(horizon=50, max_ict=8, image_size=cfg.image_size)).to('cuda:0')
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        fixture = dict()
        sample_documents = []
        for sample_id, (dataset,index) in enumerate(selections):
            sample = dataset[index]
            document = json.loads(Path(sample['json_path']).read_text())
            document['obs'] = {}  # Do not retain H20-only image paths in the portable geometry document.
            sample_documents.append(document)
            prefix = f's{sample_id}_'
            for key in ['x_rgb','x_ict','ict_mask','anchor_uv','y_action']:
                fixture[prefix+key] = sample[key].numpy()
            with torch.inference_mode():
                generator = torch.Generator(device='cuda:0').manual_seed(17032+sample_id)
                noise = torch.randn((1,50,10), device='cuda:0', generator=generator)
                x = noise.clone()
                inputs = {k:sample[k][None].to('cuda:0') for k in ['x_rgb','x_ict','ict_mask','anchor_uv']}
                for step in range(20):
                    x = x + model(**inputs, x_t=x,
                        t=torch.full((1,1), step/20, device='cuda:0'))['v_pred'].float()/20
                fixture[prefix+'noise'] = noise[0].cpu().numpy()
                fixture[prefix+'prediction'] = x[0].cpu().numpy()
            # The exact stored 320x180 RGB, before the official cv2 resize.
            original = json.loads(Path(sample['json_path']).read_text())
            fixture[prefix+'rgb_canonical'] = cv2.imread(original['obs']['rgb_WoArm_WArmObjKpts_path'])[:,:,::-1]
        np.savez_compressed(bundle/'reference_inputs.npz', **fixture)
        write(bundle/'reference_documents.json', sample_documents)
        episode = split['validation'][0]
        source = Path(common['processed'])/'data/head/ours'/episode/'rgbd_small.npz'
        # Locate the verified processor's published RGB-D archive, whose name is versioned.
        if not source.exists():
            choices = list((Path(common['processed'])/'data/head/ours'/episode).glob('*rgbd*.npz'))
            assert len(choices) == 1, choices
            source = choices[0]
        with np.load(source, allow_pickle=False) as rgbd:
            metadata = json.loads(str(rgbd['metadata_json']))
            write(bundle/'visual_contract.json', metadata['visual_preprocessing_contract'])
        documents = sample_documents
        times = [json.loads(Path(p).read_text())['metadata']['time_s'] for p in validation.samples]
        fps = float(1/np.median(np.diff(times)))
        write(bundle/'deployment_contract.json', dict(version='head_left_1118_ICT_v1',variant=variant,
            horizon=50,max_ict=8,image_size=[240,320],canonical_image_size=[180,320],
            image_eye='left',training_camera='head',policy_right=False,policy_depth=False,policy_pointcloud=False,
            fps=fps,ode_steps=20,ode_precision='float32',
            action_reference='desk_marker' if variant=='head_marker_ICT' else 'current_observation_camera',
            output_pose='virtual_grasp',binary_grasp_threshold=.5,
            checkpoint_epoch=checkpoint['epoch'],checkpoint_sha256=sha(bundle/'best.pt'),
            training_epochs=400,split_counts=[49,1],reference_samples=len(documents),
            source_run=str(run),current_state_offline_future_fitted=True))
        manifest = {str(p.relative_to(bundle)):sha(p) for p in bundle.rglob('*') if p.is_file()}
        write(bundle/'SHA256.json', manifest)
        print(json.dumps(dict(variant=variant,best_epoch=checkpoint['epoch'],files=len(manifest),
            checkpoint_sha256=sha(bundle/'best.pt'),reference_samples=len(documents),fps=fps)),flush=True)
        del model
        torch.cuda.empty_cache()
    shutil.copy2(experiment/'pipeline_status.json', destination/'pipeline_status.json')
    shutil.copy2(experiment/'dataset_validation.json', destination/'dataset_validation.json')


if __name__ == '__main__':
    main()
