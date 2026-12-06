"""Check both physical replay results against the transferred originals and recorded waypoints."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from transport import digest, json_write


def read(path):
    return json.loads(path.read_text())


def inspect_episode(data, out, source):
    name = source["episode"]
    original = data / name / "episode.hdf5"
    path = out / "actions" / name / "actions_marker_ours.npz"
    receipt = read(path.parent / "receipt.json")
    assert receipt["verified_original_hdf5_sha256"] == source["files"]["episode.hdf5"]["sha256"]
    assert receipt["actions_sha256"] == digest(path)
    with h5py.File(original, "r") as capture:
        records = [json.loads(frame) for frame in capture["frames"]]
    frames = np.array([r["index"] for r in records])
    timestamps = np.array([r["head"]["image_timestamp_ns"] for r in records], dtype=np.int64)
    with np.load(path, allow_pickle=False) as actions:
        chain = {name: actions[name] for name in ("T_marker_grasp", "grasp_state", "frame_index",
                                                 "action_valid", "head_image_timestamp_ns")}
    np.testing.assert_array_equal(chain["frame_index"], frames)
    np.testing.assert_array_equal(chain["head_image_timestamp_ns"], timestamps)
    return name, chain


def check_profile(out, directory, profile, sources):
    base = out / directory
    summary = read(base / "summary.json")
    assert summary["complete"] and summary["gripper_profile"] == profile
    assert summary["total"] == len(sources) == summary["processed"]
    assert [r["episode"] for r in summary["results"]] == list(sources)
    expected = sum(r["success"] for r in summary["results"])
    assert summary["successes"] == expected
    assert summary["training_qualified"] == (100 * expected >= 95 * len(sources))
    with (base / "trials.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert [r["episode"] for r in csv_rows] == list(sources)
    assert sum(r["success"] == "True" for r in csv_rows) == expected

    failures = Counter()
    checks = []
    for result in summary["results"]:
        name = result["episode"]
        if not result["success"]:
            failures[result["failure_stage"]] += 1
        if "error" in result:
            continue
        folder = base / name
        path = folder / "trace.npz"
        assert result["trace_sha256"] == digest(path)
        assert result["scene_xml_sha256"] == digest(folder / "scene.xml")
        scene = read(folder / "reconstruction.json")
        assert scene["gripper_profile"] == profile
        source = sources[name]
        start, stop = result["first_source_row"], result["exclusive_stop_row"]
        subset = slice(start + 1, stop)
        with np.load(path, allow_pickle=False) as trace:
            np.testing.assert_array_equal(trace["source_frames"], source["frame_index"])
            np.testing.assert_array_equal(trace["source_timestamps_ns"], source["head_image_timestamp_ns"])
            np.testing.assert_array_equal(trace["source_valid"], source["action_valid"])
            np.testing.assert_array_equal(trace["source_grasp_state"], source["grasp_state"])
            np.testing.assert_array_equal(trace["source_T_marker_grasp"], source["T_marker_grasp"])
            commands = trace["commands"]
            assert len(trace["qpos"]) == len(commands) + 1
            assert np.isfinite(trace["qpos"]).all() and np.isfinite(commands).all()
            exact = commands[:stop-start-1]
            np.testing.assert_allclose(exact[:, :3], source["T_marker_grasp"][subset, :3, 3],
                                       atol=1e-10, rtol=0)
            np.testing.assert_allclose(Rotation.from_quat(exact[:, 3:7]).as_matrix(),
                                       source["T_marker_grasp"][subset, :3, :3], atol=1e-8, rtol=0)
            np.testing.assert_array_equal(exact[:, 7], source["grasp_state"][subset])
        assert source["action_valid"][start:stop].all()
        gaps = np.diff(source["head_image_timestamp_ns"][start:stop])
        assert (gaps > 0).all() and (gaps <= 120_000_000).all()
        checks.append(result["replayed_source_frames"])
    return dict(gripper_profile=profile, total=summary["total"], successes=expected,
                success_rate=summary["success_rate"], failures=dict(failures), verified_traces=len(checks),
                original_frames_replayed=sum(checks), lift=summary["lifted"], stacked=summary["placed_stable"],
                complete_cycles=summary["complete_grasp_cycle"], controls=summary["control_success"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    upload = read(out / "upload_verified.json")
    with ThreadPoolExecutor(6) as workers:
        sources = dict(workers.map(lambda r: inspect_episode(args.data, out, r), upload["episodes"]))
    choice = read(out / "replay_profile.json")
    split = read(out / "split.json")
    assert set(choice["calibration_episodes"]) <= set(split["train"])
    assert set(choice["calibration_episodes"]).isdisjoint(split["test"])
    selected = choice["selected"]
    reports = [check_profile(out, "replay", selected, sources)]
    if selected != "lemon_fixture":
        reports.append(check_profile(out, "replay_lemon_fixture", "lemon_fixture", sources))
    decision = read(out / "training_decision.json")
    assert decision["successes"] == reports[0]["successes"]
    gaps = {name: int(np.sum(np.diff(x["head_image_timestamp_ns"]) > 120_000_000))
            for name, x in sources.items()}
    result = dict(status="verified", raw_episodes=len(sources), raw_files=upload["original_file_count"],
                  raw_frames=upload["frames"], raw_bytes=upload["original_bytes"],
                  calibrated_profile=selected, gripper_calibration_count=len(choice["calibration_episodes"]),
                  valid_action_frames=sum(int(row["action_valid"].sum()) for row in sources.values()),
                  episodes_with_capture_gaps={name: count for name, count in gaps.items() if count},
                  training_gate=decision, profiles=reports)
    json_write(out / "replay_verification.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
