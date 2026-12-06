#!/usr/bin/env python3
"""Append version-specific videos to existing verified Oct22 trajectory releases."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import uuid
import zipfile

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO/'our_data/20261022'
WORK = BATCH/'replay_upload'
EPISODES = (
    'episode_20261022_114108_396046_9dc3d2',
    'episode_20261022_114120_292045_c032b4',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def build(version):
    root = WORK/version
    out = root/'videos'
    preview = BATCH/f'replay_preview_{version}'
    render_manifest = json.loads((preview/'manifest.json').read_text())
    assert render_manifest['version'] == version
    assert render_manifest['total_frames'] == 216
    assert render_manifest['source_files_unchanged_after_render']
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    episodes = []
    for number, episode in enumerate(EPISODES, 1):
        files = {
            'hand': (BATCH/'work_v6/episodes'/episode/'hand_pose_wilor_official_zed_left.mp4',
                     f'hand/episode_{number:02d}_hand_wilor.mp4'),
            'skeleton': (preview/f'episode_{number:02d}_skeletons.mp4',
                         f'skeleton/episode_{number:02d}_skeletons.mp4'),
            'poster': (preview/f'poster_{number:02d}.jpg', f'posters/episode_{number:02d}.jpg'),
        }
        for source, relative in files.values():
            target = out/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        episodes.append(dict(number=number, episode=episode, frames=(106 if number==1 else 110),
                             **{key: 'videos/'+relative for key, (_, relative) in files.items()}))
    for name in ('all_skeletons.mp4', 'poster.jpg'):
        shutil.copy2(preview/name, out/name)
    shutil.copy2(preview/'manifest.json', out/'render_manifest.json')
    shutil.copy2(REPO/'scripts/visualize_oct22_n_v3_n_v4.py', out/'render_skeletons.py')
    video_note = ('n_v5 使用 n_v3 深度融合三维骨架，姿态轴为 HumanEgo MidpointFrameBuilder 的 MCP/腕部几何姿态。'
                  if version == 'n_v5' else
                  'n_v3使用旧深度融合3D骨架，n_v4使用纯WiLoR模型3D骨架；不是旧n_v2视频改名。')
    (out/'README.md').write_text(f'''# {version} 手部及骨架视频

hand/ 是原始WiLoR手部估计视频，两版本共享相同RGB推理结果。
skeleton/ 是本版本重新渲染的整段骨架视频，各106/110帧；all_skeletons.mp4连接两段，共216帧。15fps。
四联图依次显示完整RGB、固定手部裁剪、Sapiens2二维骨架、本版本三维骨架投影与保存的抓取中心位姿轴。
{video_note}
骨架是源帧三维点投影，中心轨迹显示保存的raw/smoothed；XYZ轴来自精确保存的smoothed位姿，没有新增可视化平滑。
开合信号独立，切换帧不锁定位姿。模型3D投影到RGB不能单独证明绝对深度准确，来源标注和数值保留在视频与轨迹文件中。
render_manifest.json记录逐帧标识、时间戳、视频帧数与源文件哈希验证。
''')
    files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(out.rglob('*')) if p.is_file()}
    manifest = dict(schema_version=1, version=version, total_frames=216, source_fps=15,
                    video_width=1600, video_height=1120, episodes=episodes,
                    combined_skeleton='videos/all_skeletons.mp4', poster='videos/poster.jpg',
                    same_source_hand_estimation_for_both_versions=True, robot_commands_sent=False, files=files)
    write_json(out/'manifest.json', manifest)
    members = [p for p in sorted(out.rglob('*')) if p.is_file()]
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in members))
    archive = WORK/f'{version}_videos.zip'
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_STORED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                z.write(path, version+'/videos/'+path.relative_to(out).as_posix())
        assert z.testzip() is None
    return root, archive


REMOTE_SCRIPT = r'''
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import hashlib, json, stat, sys, uuid, zipfile
part, expected, version = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
assert version in ('n_v3','n_v4','n_v5')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(part)==expected, 'Archive digest mismatch'
root=part.parent/version
manifest=json.loads((root/'manifest.json').read_text())
assert manifest['version']==version and manifest['frames']==216
original={rel: sha(root/rel) for rel in manifest['files']}
assert all(original[rel]==info['sha256'] for rel,info in manifest['files'].items())
assert not (root/'videos').exists(), 'Refusing to overwrite video directory'
stage=part.parent/('.'+version+'_video_staging_'+uuid.uuid4().hex)
stage.mkdir()
with zipfile.ZipFile(part) as z:
 assert z.testzip() is None
 names=set()
 for info in z.infolist():
  p=PurePosixPath(info.filename)
  assert not p.is_absolute() and '..' not in p.parts and len(p.parts)>=3
  assert p.parts[:2]==(version,'videos') and info.filename not in names
  assert not stat.S_ISLNK(info.external_attr>>16)
  names.add(info.filename)
  dest=stage.joinpath(*p.parts[1:])
  assert not info.is_dir()
  dest.parent.mkdir(parents=True,exist_ok=True)
  with z.open(info) as src, dest.open('xb') as dst:
   import shutil
   shutil.copyfileobj(src,dst)
videos=stage/'videos'
checked=[]
for line in (videos/'SHA256SUMS.txt').read_text().splitlines():
 digest,rel=line.split('  ',1)
 p=PurePosixPath(rel)
 assert not p.is_absolute() and '..' not in p.parts
 assert sha(videos/rel)==digest,rel
 checked.append(rel)
assert set(checked)=={p.relative_to(videos).as_posix() for p in videos.rglob('*') if p.is_file()}-{'SHA256SUMS.txt'}
vm=json.loads((videos/'manifest.json').read_text())
assert vm['version']==version and vm['total_frames']==216
(stage/'videos').rename(root/'videos')
stage.rmdir()
archive=part.parent/(version+'_videos.zip')
assert not archive.exists()
part.rename(archive)
receipt=dict(status='verified', host='example.invalid', version=version,
             remote_directory=str(root/'videos'),remote_archive=str(archive),
             archive_sha256=expected, archive_bytes=archive.stat().st_size,
             video_members_verified=len(checked), trajectory_files_unchanged=True,
             verified_at_utc=datetime.now(timezone.utc).isoformat())
(root/'VIDEO_UPLOAD_RECEIPT.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
manifest['videos']=dict(manifest='videos/manifest.json',episodes=vm['episodes'],
                       combined_skeleton=vm['combined_skeleton'],poster=vm['poster'])
for p in [*sorted((root/'videos').rglob('*')),root/'VIDEO_UPLOAD_RECEIPT.json',root/'UPLOAD_RECEIPT.json']:
 if p.is_file():manifest['files'][p.relative_to(root).as_posix()]={'bytes':p.stat().st_size,'sha256':sha(p)}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
inventory=sorted([*manifest['files'], 'manifest.json'])
(root/'SHA256SUMS.txt').write_text(''.join(sha(root/rel)+'  '+rel+'\n' for rel in inventory))
assert all(sha(root/rel)==digest for rel,digest in original.items()), 'Original trajectory release changed'
for rel in inventory:
 assert (root/rel).is_file()
print(json.dumps({'receipt':receipt,'manifest':manifest,'sha256sums':(root/'SHA256SUMS.txt').read_text()}))
'''


def upload(root, archive, control_path):
    version = root.name
    host = 'operator@example.invalid'
    destination = '/home/operator/Ego/Process_Ego'
    options = ['-o', 'ControlPath='+control_path, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               '-o', 'StrictHostKeyChecking=yes']
    remote_part = destination+'/.'+archive.name+'.'+uuid.uuid4().hex[:10]+'.part'
    subprocess.run(['scp', *options, str(archive), host+':'+remote_part], check=True)
    command = 'python3 - '+' '.join(shlex.quote(x) for x in (remote_part, sha(archive), version))
    result = subprocess.run(['ssh', *options, host, command], input=REMOTE_SCRIPT,
                            text=True, capture_output=True, check=True)
    verified = json.loads(result.stdout)
    write_json(root/'VIDEO_UPLOAD_RECEIPT.json', verified['receipt'])
    write_json(root/'manifest.json', verified['manifest'])
    (root/'SHA256SUMS.txt').write_text(verified['sha256sums'])
    source_receipt = WORK/(version+'.upload_receipt.json')
    if source_receipt.exists():
        copy_receipt = json.loads(source_receipt.read_text())
        write_json(root/'UPLOAD_RECEIPT.json', copy_receipt)
    for line in verified['sha256sums'].splitlines():
        digest, rel = line.split('  ', 1)
        assert sha(root/rel) == digest, rel
    write_json(WORK/(version+'_videos.upload_receipt.json'), verified['receipt'])
    print(json.dumps(verified['receipt'], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', choices=['n_v3', 'n_v4', 'n_v5'], required=True)
    parser.add_argument('--control-path', default='/tmp/humanego-nv34-video.sock')
    args = parser.parse_args()
    root, archive = build(args.version)
    upload(root, archive, args.control_path)


if __name__ == '__main__':
    main()
