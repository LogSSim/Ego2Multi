#!/usr/bin/env python3
"""Independent frozen-trainer reference for one packaged validation input."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    meta = json.loads((bundle / 'package_metadata.json').read_text())
    checkpoint = torch.load(bundle / 'best.pt', map_location='cpu', weights_only=True)
    sys.path.insert(0, str(bundle / 'source_snapshot'))
    from train_our_data_act_rgb_standard import read_rgb_episode, RGBEpisodeDataset, move, forward_batch
    from act_rgbd_standard_policy import StandardACTRGBD
    config, stats = checkpoint['config'], checkpoint['stats']
    source = Path(config['source']) / (meta['sample_episode'] + '.npz')
    with source.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != json.loads((bundle / 'input_sha256.json').read_text())[meta['sample_episode']]:
        raise ValueError('Reference episode differs from the frozen training input')
    episode = read_rgb_episode(source, config['image_size'], config['dataset_variant'], True,
                               allow_offline_observations=True)
    dataset = RGBEpisodeDataset([episode], config, stats)
    selected = next(i for i, (_, frame) in enumerate(dataset.samples) if frame == meta['sample_row'])
    data = dataset[selected]
    model_config = dict(checkpoint['model_config'], vendor_path=str(bundle / 'source_snapshot/act_official_vendor'))
    torch.set_num_threads(4)
    model = StandardACTRGBD(model_config, pretrained=False).float().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    prepared = move({key: value[None] for key, value in data.items()}, torch.device('cpu'))
    with torch.inference_mode():
        predicted = forward_batch(model, prepared, training=False)
    normalized = predicted['actions'][0].float().numpy()
    np.savez_compressed(bundle / 'reference_prediction.npz', actions_normalized=normalized,
                        state_normalized=data['state'][None].numpy())
    report = dict(status='passed', source='frozen training RGBEpisodeDataset and original model',
                  checkpoint_epoch=checkpoint['epoch'], source_episode_sha256=digest,
                  sample_episode=meta['sample_episode'], sample_row=meta['sample_row'],
                  sample_split='validation', dtype='float32', device='cpu',
                  future_actions_conditioning=False, test_evaluations_added=0,
                  optimizer_updates=0, action_shape=list(normalized.shape))
    (bundle / 'reference_metadata.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
