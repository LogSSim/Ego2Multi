#!/usr/bin/env python3
"""Package finalized midpoint trajectory exports and the checked comparison.

This command is intentionally separate from generation: run it only after all
trajectory exports and independent QA have completed. It preserves the old
comparison archive, writes a new archive atomically, and verifies every member.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OLD_ROOT = 'HumanEgo_midpoint_depth_comparison_20260929'
NEW_ROOT = 'HumanEgo_midpoint_depth_trajectories_20260929'
VARIANTS = ('center_raw', 'center_xyz_smoothed', 'patch_raw', 'patch_xyz_smoothed')

README = '''# 双指2D中点深度轨迹交付包

本包交付三段数据的四种新轨迹，共12套NPZ/CSV，保留所有362个采集时刻。解压后进入本目录，目录结构保留HumanEgo项目相对路径。

## 使用的轨迹文件

`new_data/midpoint_depth_trajectories/episode_*/`是本次用于后续对比的轨迹目录，每段包含：

| 文件前缀 | XYZ来源与处理 |
|---|---|
| `center_raw` | 双指2D中点的单像素深度直接反投影，原始位置 |
| `center_xyz_smoothed` | 同一单像素方案，仅对XYZ做离线平滑 |
| `patch_raw` | 同一2D中点7×7有效邻域深度中位数反投影，原始位置 |
| `patch_xyz_smoothed` | 同一7×7方案，仅对XYZ做离线平滑 |

四种方案均使用相同的WiLoR手部几何构建的末端朝向R，以及相同的连续开合代理量。`xyz_smoothed`只改变XYZ，不平滑或替换R与开合。连续开口0=闭合、1=张开；若字段提供closure，其方向相反。具体字段、有效掩码、来源和导出核验见轨迹目录中的说明和JSON。

XYZ为ZED左目光学相机坐标，单位米（X向右、Y向下、Z向前）。这些是相机系虚拟夹持点轨迹，尚未经过机器人基座与真实TCP标定，不是可直接下发的机器人基座TCP目标。本次仅交付文件，没有控制机器人。

## 有效性与平滑

直接深度方案没有回退到旧融合位置，也不插值或前向填补缺失。请读取每套文件的有效性标记，保留无效帧与NaN，不能把它们当作零位置。数值有效只表示采样通过筛选，不保证采到了手部；双指张开时，中点射线可能穿过指间空隙取到桌面或物体。7×7中位数也可能稳定地取到错误表面。

XYZ平滑是离线高斯σ=100ms、前后300ms窗口，不跨无效样本或超过200ms的时间间隔；它使用未来帧，改变运动，不能修正采样表面选错的问题，也不能证明精度提高。

## 包内其他内容

- `new_data/midpoint_depth_trajectories/independent_export_qa.json`：独立导出核验结果。
- `new_data/midpoint_depth_comparison/`：原三列位置对比数据、统计、README、代表性RGB/深度图和视频，原相对路径保持不变。
- `new_data/midpoint_depth_comparison/preview/index.html`：保存好的三列视频，支持慢放、逐帧与分段选择。
- `new_data/episode_*/`及`new_data/model_gripper_comparison/`：已推理关键点、旧融合和共享朝向/开合来源。
- `scripts/`、`cfg/`、`requirements.txt`：处理与可视化代码及依赖说明。
- `SHA256SUMS.txt`：除清单自身外覆盖所有包内文件。

不包含原采集RGB/深度`frames/`、模型权重、Python环境或登录凭据。已有轨迹和视频可直接使用；从已保存比较结果重新导出不需原RGB/深度。重做深度提取、原始深度独立检查或重新渲染RGB视频，需要补回原采集帧。

## 在解压目录运行

以下命令使用本机`python3`，包内没有原机器的`preours`运行时。

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 scripts/export_midpoint_depth_trajectories.py
python3 scripts/serve_hand_comparison.py --port 8884 --directory new_data/midpoint_depth_comparison/preview
```

浏览器打开`http://127.0.0.1:8884/`查看已生成视频。补齐原采集帧后，可重做以下步骤：

```bash
python3 scripts/extract_midpoint_depth_comparison.py
python3 scripts/check_midpoint_depth_comparison.py
python3 scripts/visualize_midpoint_depth_comparison.py --ffmpeg /path/to/ffmpeg
python3 scripts/plot_midpoint_depth_comparison.py
```

FFmpeg与ffprobe需另行安装。视频脚本必须通过`--ffmpeg`指定本机可执行文件，或修改其默认路径；已有MP4/WebM无需重新生成即可观看。原实验的完整计算、阈值、无效帧、可视化与限制说明见`new_data/midpoint_depth_comparison/README.md`。
'''


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_relative(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:
        raise ValueError(f'Unsafe archive path: {name}')
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison-archive', type=Path,
                        default=ROOT / f'new_data/exports/{OLD_ROOT}.zip')
    parser.add_argument('--trajectory-root', type=Path,
                        default=ROOT / 'new_data/midpoint_depth_trajectories')
    parser.add_argument('--independent-qa', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / f'new_data/exports/{NEW_ROOT}.zip')
    args = parser.parse_args()
    episodes = sorted(p for p in args.trajectory_root.glob('episode_*') if p.is_dir())
    if len(episodes) != 3:
        raise ValueError(f'Expected exactly three finalized episodes, got {len(episodes)}')
    required = [ep / f'{variant}.{extension}' for ep in episodes for variant in VARIANTS
                for extension in ('npz', 'csv')]
    for path in required + [args.independent_qa, ROOT / 'scripts/export_midpoint_depth_trajectories.py']:
        if not path.is_file():
            raise FileNotFoundError(path)
    # Require valid structured QA before packaging; semantic success is checked
    # by the independent auditor/root before this separate command is launched.
    json.loads(args.independent_qa.read_text())
    final_files = sorted(p for p in args.trajectory_root.rglob('*') if p.is_file())
    allowed = {'.npz', '.csv', '.json', '.md', '.txt', '.png', '.pdf'}
    for path in final_files:
        if path.is_symlink() or path.suffix.lower() not in allowed:
            raise ValueError(f'Unexpected export artifact: {path}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix('.zip.partial')
    checksums = {}
    added = set()
    with zipfile.ZipFile(args.comparison_archive) as old:
        if old.testzip() is not None:
            raise ValueError('The source comparison archive has a CRC failure')
        existing_sums = {}
        for line in old.read(f'{OLD_ROOT}/SHA256SUMS.txt').decode().splitlines():
            digest, filename = line.split('  ', 1)
            existing_sums[filename] = digest
        with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as new:
            def add_stream(relative, stream, expected=None):
                safe_relative(relative)
                if relative in added:
                    raise ValueError(f'Duplicate target member: {relative}')
                added.add(relative)
                h = hashlib.sha256()
                with new.open(f'{NEW_ROOT}/{relative}', 'w') as dst:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        h.update(block)
                        dst.write(block)
                if expected is not None and h.hexdigest() != expected:
                    raise ValueError(f'Source archive SHA mismatch: {relative}')
                checksums[relative] = h.hexdigest()

            for info in old.infolist():
                if info.is_dir():
                    continue
                member = safe_relative(info.filename)
                if member.parts[0] != OLD_ROOT:
                    raise ValueError(f'Unexpected source archive root: {info.filename}')
                relative = member.relative_to(OLD_ROOT).as_posix()
                if relative in ('README.md', 'SHA256SUMS.txt'):
                    continue
                if 'frames' in PurePosixPath(relative).parts:
                    raise ValueError(f'Unexpected raw frames in comparison archive: {relative}')
                if relative not in existing_sums:
                    raise ValueError(f'Old member absent from checksum list: {relative}')
                with old.open(info) as src:
                    add_stream(relative, src, existing_sums[relative])
            for path in final_files:
                relative = 'new_data/midpoint_depth_trajectories/' + path.relative_to(args.trajectory_root).as_posix()
                if relative.endswith('/independent_export_qa.json'):
                    continue  # use the explicitly finalized QA file below
                with path.open('rb') as src:
                    add_stream(relative, src)
            with args.independent_qa.open('rb') as src:
                add_stream('new_data/midpoint_depth_trajectories/independent_export_qa.json', src)
            for script in ('export_midpoint_depth_trajectories.py', 'package_midpoint_depth_trajectories.py'):
                with (ROOT / 'scripts' / script).open('rb') as src:
                    add_stream('scripts/' + script, src)
            add_stream('README.md', io.BytesIO(README.encode('utf8')))
            text = ''.join(f'{checksums[name]}  {name}\n' for name in sorted(checksums))
            new.writestr(f'{NEW_ROOT}/SHA256SUMS.txt', text)
    with zipfile.ZipFile(partial) as archive:
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f'ZIP CRC failed: {corrupt}')
        actual_members = {i.filename for i in archive.infolist() if not i.is_dir()}
        expected_members = {f'{NEW_ROOT}/{name}' for name in checksums} | {f'{NEW_ROOT}/SHA256SUMS.txt'}
        if actual_members != expected_members:
            raise ValueError('ZIP member list does not match generated checksums')
        for relative, digest in checksums.items():
            h = hashlib.sha256()
            with archive.open(f'{NEW_ROOT}/{relative}') as source:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    h.update(block)
            if h.hexdigest() != digest:
                raise ValueError(f'Final ZIP SHA failed: {relative}')
    partial.replace(args.output)
    report = dict(archive=str(args.output.resolve()), size_bytes=args.output.stat().st_size,
                  sha256=sha256_file(args.output), files_including_checksum=len(checksums) + 1,
                  trajectory_variants=12, trajectory_npz_csv=24,
                  zip_crc_passed=True, all_member_sha256_passed=True,
                  reused_comparison_archive=str(args.comparison_archive.resolve()))
    args.output.with_suffix('.verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
