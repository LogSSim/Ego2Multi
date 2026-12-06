#!/usr/bin/env python3
"""Create flat, writable processing episodes without editing transferred data."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]


def stage(raw_root, work_root):
    work_root.mkdir(parents=True, exist_ok=True)
    mappings = []
    incomplete = []
    seen = set()
    for metadata in sorted(raw_root.rglob('metadata.json')):
        ep = metadata.parent
        if not ep.name.startswith('episode_'):
            continue
        meta = json.loads(metadata.read_text())
        assert ep.name == meta['session_id'] and ep.name not in seen
        seen.add(ep.name)
        manifest = ep / 'frames.jsonl'
        if not manifest.is_file():
            incomplete.append(ep.name)
            continue
        rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        expected = [ep / row['file'] for row in rows]
        actual = sorted((ep / 'frames').glob('*.npz'))
        if len(rows) != meta['saved_pairs'] or expected != actual or not all(p.stat().st_size > 0 for p in expected):
            incomplete.append(ep.name)
            continue
        assert [row['index'] for row in rows] == list(range(len(rows)))
        times = [row['zed']['image_timestamp_ns'] for row in rows]
        assert all(b > a for a, b in zip(times, times[1:]))
        target = work_root / ep.name
        target.mkdir(exist_ok=True)
        for source in (metadata, manifest):
            dest = target / source.name
            if dest.exists():
                assert dest.read_bytes() == source.read_bytes(), dest
            else:
                dest.write_bytes(source.read_bytes())
        frame_link = target / 'frames'
        if frame_link.is_symlink():
            assert frame_link.resolve() == (ep / 'frames').resolve()
        else:
            assert not frame_link.exists()
            frame_link.symlink_to((ep / 'frames').resolve(), target_is_directory=True)
        mappings.append(dict(episode=ep.name, raw_directory=str(ep.resolve()),
            processing_directory=str(target.resolve()), frames=len(rows),
            metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),
            frames_jsonl_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    report = dict(complete_episodes=len(mappings), unique_frames=sum(m['frames'] for m in mappings),
        raw_root=str(raw_root.resolve()), work_root=str(work_root.resolve()),
        incomplete_episodes=incomplete, episodes=mappings,
        note='Raw hierarchy is preserved, including nested episode; only metadata/manifest copied, frame directories linked read-only by processing convention')
    (work_root.parent / 'episode_mapping.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=ROOT / 'our_data/raw/policy_data')
    parser.add_argument('--work-root', type=Path, default=ROOT / 'our_data/work_v6/episodes')
    args = parser.parse_args()
    report = stage(args.raw_root, args.work_root)
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}, indent=2))


if __name__ == '__main__':
    main()
