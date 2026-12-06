#!/usr/bin/env python3
"""Regenerate V6 from only its saved V5 inputs in an isolated directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'new_data/wilor_four_anchor_v6'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DATA / 'reproducibility.json')
    args = parser.parse_args()
    preservation = json.loads((DATA / 'source_preservation.json').read_text())
    assert preservation['status'] == 'passed'
    inputs = preservation['before_sha256']
    assert len(inputs) == 24
    scripts = {rel: sha(ROOT / rel) for rel in (
        'scripts/extract_wilor_four_anchor_v6.py',
        'scripts/make_continuous_gripper_trajectories.py')}
    before = {rel: sha(ROOT / rel) for rel in inputs}
    assert before == inputs == preservation['after_sha256']
    rows = []
    with tempfile.TemporaryDirectory(prefix='humanego-v6-replay-') as temporary:
        isolated = Path(temporary)
        for rel in (*inputs, *scripts):
            target = isolated / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
        run = subprocess.run([sys.executable, 'scripts/extract_wilor_four_anchor_v6.py'],
                             cwd=isolated, capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stdout + '\n' + run.stderr)
        regenerated = isolated / 'new_data/wilor_four_anchor_v6'
        outputs = sorted(p for p in regenerated.rglob('*') if p.is_file())
        assert len(outputs) == 28, len(outputs)
        npz_count = 0
        for output in outputs:
            rel = output.relative_to(regenerated).as_posix()
            expected = DATA / rel
            assert expected.read_bytes() == output.read_bytes(), rel
            row = dict(path=rel, sha256=sha(expected), file_bytes_equal=True)
            if output.suffix == '.npz':
                npz_count += 1
                with np.load(expected, allow_pickle=False) as a, np.load(output, allow_pickle=False) as b:
                    assert a.files == b.files, rel
                    for key in a.files:
                        assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, (rel, key)
                        assert a[key].tobytes(order='C') == b[key].tobytes(order='C'), (rel, key)
                    row.update(arrays=len(a.files), all_array_values_and_dtype_bitwise_equal=True)
            rows.append(row)
        assert npz_count == 9
        assert {rel: sha(isolated / rel) for rel in inputs} == inputs
    assert {rel: sha(ROOT / rel) for rel in inputs} == before
    assert {rel: sha(ROOT / rel) for rel in scripts} == scripts
    report = dict(status='passed',
        method='Fresh isolated directory contains only 24 saved V5/frame inputs and two Python scripts; regenerate without model inference, then compare every generated file and every NPZ array bit-for-bit',
        source_inputs=inputs, scripts=scripts, source_input_files=len(inputs),
        script_files=len(scripts), generated_files=len(rows), npz_files=npz_count,
        python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        isolated_replay_directory_removed=True, files=rows)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('files', 'source_inputs', 'scripts')}, indent=2))


if __name__ == '__main__':
    main()
