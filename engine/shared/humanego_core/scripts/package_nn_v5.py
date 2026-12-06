#!/usr/bin/env python3
"""Build the complete offline nn_v5 replay release and ZIP."""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import subprocess
import sys
import zipfile

from prepare_oct19_robot_trajectories import sha, write_json
from visualize_wilor_thumb_index import validate_video

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'our_data/20261023'
RELEASE = BATCH / 'replay_upload/nn_v5'
PREVIEW = BATCH / 'replay_preview_nn_v5'
FFMPEG = str(ROOT / 'preours/.env/bin/ffmpeg')
EPISODES = (
    'episode_20261023_174416_266780_b13ac5',
    'episode_20261023_174433_555011_78cef7',
)


def copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    assert sha(source) == sha(target), target


def main() -> None:
    preview_manifest = json.loads((PREVIEW / 'manifest.json').read_text())
    assert preview_manifest['total_frames'] == 286
    assert preview_manifest['all_source_frames_included'] is True

    # Keep all replay files produced by the exporter, then add the final videos.
    video_rows = []
    for number, episode in enumerate(EPISODES, 1):
        n = 150 if number == 1 else 136
        row = next(item for item in preview_manifest['episodes'] if item['episode'] == episode)
        assert row['frames'] == n
        names = {
            'skeleton': f'episode_{number:02d}_skeletons.mp4',
            'hand': f'episode_{number:02d}_hand_nn_v5.mp4',
            'stereo_rgb': f'episode_{number:02d}_stereo_rgb.mp4',
        }
        for kind, name in names.items():
            source = PREVIEW / name
            assert source.is_file()
            target = RELEASE / 'videos' / kind / name
            copy(source, target)
            info = validate_video(target, n, FFMPEG)
            video_rows.append(dict(episode=episode, kind=kind, file=str(target.relative_to(RELEASE)), validation=info))
    for name in ('all_skeletons.mp4', 'poster.jpg'):
        copy(PREVIEW / name, RELEASE / 'videos' / name)
    for source in sorted(PREVIEW.glob('ep*_frame_*.jpg')):
        copy(source, RELEASE / 'videos/posters' / source.name)
    for source in sorted(PREVIEW.glob('poster_*.jpg')):
        copy(source, RELEASE / 'videos/posters' / source.name)
    copy(PREVIEW / 'manifest.json', RELEASE / 'videos/render_manifest.json')
    copy(ROOT / 'scripts/visualize_nn_v5.py', RELEASE / 'processing_code/scripts/visualize_nn_v5.py')

    readme = RELEASE / 'README.md'
    text = readme.read_text()
    marker = '\n\n## 视频与选择\n'
    if marker not in text:
        text += marker + (
            'videos/skeleton/ 是两段完整四联骨架视频，包含左右目 RGB、nn_v5 双目骨架、\n'
            'HumanEgo 姿态轴和 raw/smoothed 抓取中心；videos/hand/ 是左目完整骨架叠加；\n'
            'videos/stereo_rgb/ 是左右目完整原始 RGB。videos/all_skeletons.mp4 按 episode 顺序拼接。\n'
            '轨迹同时提供 robot_nn_v5_raw 与 robot_nn_v5_smoothed：raw 用于核对原始拟合，\n'
            'smoothed 是额外 100 ms XYZ/SO(3) 平滑，更适合连续回放。平滑不会修正外参或系统性抓取偏差。\n'
        )
    readme.write_text(text)

    # Update the manifest only after every file has been copied.
    manifest = json.loads((RELEASE / 'manifest.json').read_text())
    manifest['videos'] = dict(
        full_length=True,
        total_frames=286,
        combined='videos/all_skeletons.mp4',
        skeleton='videos/skeleton',
        hand='videos/hand',
        stereo_rgb='videos/stereo_rgb',
        render_manifest='videos/render_manifest.json',
        validations=video_rows,
    )
    manifest['files'] = {
        p.relative_to(RELEASE).as_posix(): {'bytes': p.stat().st_size, 'sha256': sha(p)}
        for p in sorted(RELEASE.rglob('*'))
        if p.is_file() and p.name not in ('manifest.json', 'SHA256SUMS.txt')
    }
    write_json(RELEASE / 'manifest.json', manifest)
    paths = sorted(p for p in RELEASE.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (RELEASE / 'SHA256SUMS.txt').write_text(''.join(
        f'{sha(p)}  {p.relative_to(RELEASE).as_posix()}\n' for p in paths))
    subprocess.run([sys.executable, str(RELEASE / 'read_trajectories.py')], check=True)
    subprocess.run([sys.executable, str(RELEASE / 'read_trajectories.py'), '--smoothed'], check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=RELEASE, check=True)

    archive = RELEASE.with_suffix('.zip')
    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(RELEASE.rglob('*')):
            if path.is_file():
                z.write(path, 'nn_v5/' + path.relative_to(RELEASE).as_posix())
        assert z.testzip() is None
    digest = sha(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n')
    report = dict(status='complete', version='nn_v5', archive=str(archive),
                  archive_sha256=digest, archive_bytes=archive.stat().st_size,
                  files=len(paths), frames=286, episodes=2, full_length_videos=True,
                  raw_and_smoothed_loader_verified=True, local_video_validation=video_rows,
                  robot_commands_sent=False)
    write_json(BATCH / 'replay_upload/nn_v5_package_validation.json', report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
