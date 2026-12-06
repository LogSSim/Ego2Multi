#!/usr/bin/env python3
"""Package verified marker-frame actions without images or robot execution."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

from validate_marker_actions import load_npz, validate_episode


EPISODE_FILES = ('actions_marker_raw.npz', 'actions_marker_raw.csv',
                 'actions_marker_smoothed.npz', 'actions_marker_smoothed.csv',
                 'trajectory.npz', 'object_positions.npz', 'report.json', 'verification.json')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def package(episode_directory, geometry_directory, config, output_parent, release_name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', release_name):
        raise ValueError('Release name must be a single safe directory name')
    geometry_path = geometry_directory / 'geometry.npz'
    verified = validate_episode(episode_directory, geometry_path)
    geometry = load_npz(geometry_path)
    metadata = json.loads(str(geometry['metadata_json']))
    marker_id = int(geometry['reference_marker_id'])
    marker_size = float(geometry['marker_size_m'])
    destination = output_parent / release_name
    archive_path = output_parent / (release_name + '.zip')
    if destination.exists() or archive_path.exists():
        raise FileExistsError('Choose a new release name; existing releases are retained')
    sources = {f'episodes/{episode_directory.name}/{name}': episode_directory / name for name in EPISODE_FILES}
    sources.update({'geometry/geometry.npz': geometry_path,
                    'geometry/report.json': geometry_directory / 'report.json',
                    'postprocess_config.json': config,
                    'validate_marker_actions.py': Path(__file__).with_name('validate_marker_actions.py')})
    hashes = {relative: sha256(source) for relative, source in sources.items()}
    destination.mkdir(parents=True)
    for relative, source in sources.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if sha256(target) != hashes[relative]:
            raise RuntimeError('Copy or source hash changed: ' + relative)
    write_json(destination / 'validation.json', verified)
    write_json(destination / 'manifest.json', dict(
        schema_version=1, release=release_name, episode=episode_directory.name,
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_episode_directory=str(episode_directory.resolve()),
        source_file_sha256=hashes, coordinate_frame='desk_marker',
        controlled_frame='grasp_center_not_flange', default_stage='smoothed',
        marker=dict(id=marker_id, size_m=marker_size, dictionary=metadata['dictionary'],
                    coordinate_definition=metadata['coordinate_definition'], size_note=metadata.get('size_note')),
        action_encoding='XYZ3 + R[:,:2].reshape(6) interleaved + grasp_state1',
        gripper_definition='0=open, 1=closed; binary intent, not measured contact or force',
        robot_base_or_flange_calibration_applied=False,
        required_robot_conversion='T_base_flange = T_base_marker @ T_marker_grasp @ inverse(T_flange_grasp)',
        required_robot_calibration=['matching T_base_marker for this physical marker and its axes',
                                    'T_flange_grasp for the mounted gripper reference'],
        automatic_replay=False, robot_commands_sent=False))
    readme = f'''# Marker action release: {release_name}

Episode `{episode_directory.name}`; {verified['variants']['smoothed']['frames']} frames.
Default: `episodes/{episode_directory.name}/actions_marker_smoothed.npz` (and matching CSV).
`actions_marker_raw.*` is the unsmoothed comparison before the marker-frame postfilter.

## Coordinates and encodings

- {metadata['dictionary']}, ID {marker_id}, black-square side {marker_size:g} m.
- {metadata['coordinate_definition']}.
- The controlled frame is the thumb-tip/index-tip midpoint grasp frame. Values are absolute marker-frame grasp poses, with XYZ in metres, quaternion xyzw, and SciPy `xyz` extrinsic Euler angles in radians.
- `T_A_B` maps B coordinates into A. `T_marker_grasp[i] = inverse(T_head_marker[i]) @ T_head_grasp[i]`.
- `action` has 10 columns: XYZ3, `R[:,:2].reshape(6)` interleaved, gripper1. The six rotation numbers are `[R00,R01,R10,R11,R20,R21]`.
- `grasp_state`: 0=open, 1=closed. Honor `action_valid`; invalid samples are retained and must not be executed as ordinary targets.
- Frames outside the selected first grasp cycle are exactly preserved. Gripper transitions do not replace or lock poses.

## Robot replay conversion

These files contain marker-frame grasp poses. The existing legacy replay expects base-frame `link_eef` flange poses and requires a conversion before use:

`T_base_flange = T_base_marker @ T_marker_grasp @ inverse(T_flange_grasp)`

This release does not provide or assume `T_base_marker` or `T_flange_grasp`. Supply a measured transform for this physical marker ID, size and axes and the mounted tool. Calibration for a different physical marker, size or axes is incompatible. No robot connection or command occurs in packaging or validation.

## Read-only verification

Requires Python, NumPy and SciPy. From this release directory:

```bash
python3 validate_marker_actions.py episodes/{episode_directory.name} --geometry geometry/geometry.npz
sha256sum -c SHA256SUMS.txt
```

`report.json`, `verification.json`, `trajectory.npz`, `object_positions.npz`, geometry and configuration retain the processing provenance. Source images, videos and raw RGB-D recordings are intentionally excluded.
'''
    (destination / 'README.md').write_text(readme)
    members = sorted(path for path in destination.rglob('*') if path.is_file())
    (destination / 'SHA256SUMS.txt').write_text(''.join(
        f'{sha256(path)}  {path.relative_to(destination).as_posix()}\n' for path in members))
    with zipfile.ZipFile(archive_path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                archive.write(path, arcname=f'{release_name}/{path.relative_to(destination).as_posix()}')
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Packaged ZIP failed CRC verification')
    return dict(status='packaged', directory=str(destination.resolve()), archive=str(archive_path.resolve()),
                archive_bytes=archive_path.stat().st_size, archive_sha256=sha256(archive_path),
                validation=verified, hashed_members=len(members))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode-directory', type=Path, required=True)
    parser.add_argument('--geometry-directory', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-parent', type=Path, required=True)
    parser.add_argument('--release-name', required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.episode_directory, args.geometry_directory, args.config,
                             args.output_parent, args.release_name), indent=2))


if __name__ == '__main__':
    main()
