#!/usr/bin/env python3
"""Package audited binary-gripper trajectories, compatible version paths and replay inputs."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'new_data/wilor_binary_gripper_v2_v3_v4'
NAME = 'HumanEgo_wilor_binary_gripper_v2_v3_v4_20260929'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    qa = json.loads((DATA / 'independent_qa.json').read_text())
    replay = json.loads((DATA / 'reproducibility.json').read_text())
    visual = json.loads((DATA / 'preview/visualization_manifest.json').read_text())
    preservation = json.loads((DATA / 'source_preservation.json').read_text())
    summary = json.loads((DATA / 'summary.json').read_text())
    assert qa['status'] == replay['status'] == visual['status'] == preservation['status'] == 'passed'
    assert qa['variants'] == 18 and qa['trajectory_files'] == 54
    assert qa['original_episode_frames'] == 362
    assert replay['all_export_sha256_exact'] and replay['all_npz_arrays_byte_exact']
    assert preservation['before_sha256'] == preservation['after_sha256'] == qa['source_sha256']
    for rel, digest in {**qa['source_sha256'], **qa['output_sha256']}.items():
        assert sha((ROOT / rel).read_bytes()) == digest, rel
    for rel, digest in visual['input_sha256'].items():
        path = ROOT / 'new_data' / rel[7:] if rel.startswith('source:') else DATA / rel
        assert sha(path.read_bytes()) == digest, rel
    files = {}

    def add(path, target=None):
        assert path.is_file() and not path.is_symlink(), str(path)
        files[target or path.relative_to(ROOT).as_posix()] = path.read_bytes()

    for p in sorted(DATA.rglob('*')):
        if p.is_file():
            add(p)
    code = ('reprocess_wilor_binary_gripper.py', 'check_wilor_binary_gripper.py',
            'plot_wilor_binary_gripper.py', 'package_wilor_binary_gripper.py',
            'activate_wilor_binary_gripper_remote.py', 'convert_wilor_to_robot_actions.py',
            'serve_hand_comparison.py')
    for name in code:
        add(ROOT / 'scripts' / name)
    add(ROOT / 'preprocess/WiLoRHands.py')
    add(ROOT / 'LICENSE')
    # Historical continuous inputs stay inside a clearly named archive for exact
    # reproduction; active version directories contain binary trajectory files only.
    source_buffer = io.BytesIO()
    source_files = dict(qa['source_sha256'])
    for rel in ('scripts/convert_wilor_to_robot_actions.py', 'preprocess/WiLoRHands.py'):
        source_files[rel] = sha((ROOT / rel).read_bytes())
    with zipfile.ZipFile(source_buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        for rel, digest in sorted(source_files.items()):
            value = (ROOT / rel).read_bytes()
            assert sha(value) == digest
            z.writestr(rel, value)
        z.writestr('SHA256SUMS_SOURCE.txt', ''.join(f'{digest}  {rel}\n' for rel, digest in sorted(source_files.items())))
    source_value = source_buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(source_value)) as z:
        assert z.testzip() is None
        for rel, digest in source_files.items():
            assert sha(z.read(rel)) == digest
    files['processing_inputs/CONTINUOUS_SOURCE_INPUTS_ONLY.zip'] = source_value
    for version in (2, 3, 4):
        version_files = {}
        for ep in summary['episodes']:
            for stage in ('raw', 'smoothed'):
                for suffix in ('.npz', '.csv', '.json'):
                    p = DATA / f'v{version}' / ep / f'wilor_v{version}_{stage}{suffix}'
                    rel = f'new_data/wilor_four_anchor_v{version}/{ep}/{p.name}'
                    version_files[rel] = p.read_bytes()
        version_files['README.md'] = f'''# V{version}：当前HumanEgo二值夹爪版

轨迹在new_data/wilor_four_anchor_v{version}/episode_*/wilor_v{version}_{{raw,smoothed}}.{{npz,csv,json}}。
每段102/126/134帧，共362帧；两stage共6套、18文件。
动作7D/10D末列和grasp_state为1闭合/0张开；gripper_open_fraction相反，1张开/0闭合。
raw/smoothed保持原V{version}位置与姿态，只改二值夹爪；不新增夹爪滤波。
全部pose/时间戳逐字节保留；XYZ单位米、ZED左光学相机系、四元数xyzw。
共同代码、报告、预览在所属HumanEgo_wilor_binary_gripper_v2_v3_v4_20260929包根目录。
旧连续版已归档到远端Process_Ego以外的历史目录。这里不包含旧连续开合视频。
'''.encode()
        version_files['SHA256SUMS.txt'] = ''.join(f'{sha(v)}  {r}\n' for r, v in sorted(version_files.items())).encode()
        for rel, value in version_files.items():
            files[f'v{version}/{rel}'] = value
    files['requirements.txt'] = b'numpy\nmatplotlib\n'
    files['README.md'] = '''# HumanEgo V2/V3/V4：当前二值夹爪处理数据

v2/、v3/、v4/为当前数据，每个版本3段raw/smoothed、6套18文件，合计18套54文件。
各版本下轨迹路径沿用new_data/wilor_four_anchor_vX/episode_*/wilor_vX_{raw,smoothed}。
共有362捕获帧，18套全部有效；NPZ、CSV、JSON均已独立核验。

控制用grasp_state或grasp_state_binary：1闭合、0张开。7D/10D动作末列同grasp。
gripper_closure_fraction=grasp，gripper_open_fraction=1-grasp；有效帧只有0/1。
两个stage都用原HumanEgo最终二值标签，夹爪不再进行高斯平滑。
XYZ、姿态、全部T和时间戳保持对应旧版本；二值开合切换不改变pose。
闭合区间（从0开始、含两端）：第1段15–47，第2段32–71，第3段35–81。
XYZ为ZED左光学相机系、米；四元数xyzw，RPY外旋xyz弧度。按action_valid选择有效动作。

new_data/wilor_binary_gripper_v2_v3_v4/包含共同报告、完整本地目录副本及本次二值曲线预览。
scripts/包含转换、独立QA、绘图、打包和远端入口切换代码。
processing_inputs/CONTINUOUS_SOURCE_INPUTS_ONLY.zip仅是历史连续导出的转换输入归档，
不是当前控制轨迹；按原目录解压并将转换脚本放入scripts即可在隔离目录复现，无需模型。

复现：在新隔离目录解压上述输入zip，将scripts/reprocess_wilor_binary_gripper.py复制到
该目录scripts下，运行python3 scripts/reprocess_wilor_binary_gripper.py；仅依赖NumPy。
原始源和pose均未改。相机到基座、TCP和真实夹爪开闭端点需使用已有标定；本次未控制机器人。
'''.encode()
    files['SHA256SUMS.txt'] = ''.join(f'{sha(value)}  {rel}\n' for rel, value in sorted(files.items())).encode()
    archive = ROOT / 'new_data/exports' / (NAME + '.zip')
    if archive.exists():
        raise FileExistsError(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    part = archive.with_suffix('.zip.part')
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel, value in sorted(files.items()):
            z.writestr(NAME + '/' + rel, value)
    with zipfile.ZipFile(part) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files)
        for rel, value in files.items():
            assert sha(z.read(NAME + '/' + rel)) == sha(value), rel
        for version in (2, 3, 4):
            for ep in summary['episodes']:
                for stage in ('raw', 'smoothed'):
                    rel = f'v{version}/new_data/wilor_four_anchor_v{version}/{ep}/wilor_v{version}_{stage}.npz'
                    with np.load(io.BytesIO(z.read(NAME + '/' + rel)), allow_pickle=False) as d:
                        for key in d.files:
                            d[key]
                        assert np.isin(d['grasp_state'][d['action_valid']], [0, 1]).all()
                        assert np.array_equal(d['action_camera_10d_closure'][d['action_valid'], -1], d['grasp_state'][d['action_valid']])
    part.rename(archive)
    report = dict(status='verified', archive=str(archive), archive_sha256=sha(archive.read_bytes()),
                  archive_bytes=archive.stat().st_size, members=len(files), variants=18,
                  compatible_version_paths=True, crc_passed=True, member_hashes_passed=True,
                  binary_npz_readback_passed=True)
    archive.with_suffix('.verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
