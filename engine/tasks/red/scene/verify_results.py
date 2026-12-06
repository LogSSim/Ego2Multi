"""Check the dataset receipts and the physical replay traces against original captures."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from original_hash_evidence import original_hashes
from transport import MAGIC, json_write


def media_checks(source, entry):
    with h5py.File(source/"episode.hdf5","r") as file:
        assert int(file.attrs["committed_frames"])==entry["frames"]==len(file["frames"])
        assert json.loads(file.attrs["metadata_json"])["status"]=="completed"
        for key, spec in entry["datasets"].items():
            assert list(file["data/"+key].shape)==spec["shape"]
        records=[json.loads(row) for row in file["frames"]]
        frames=np.array([row["index"] for row in records])
        np.testing.assert_array_equal(frames,np.arange(entry["frames"]))
        timestamps={role:np.array([r[role]["image_timestamp_ns"] for r in records],np.int64)
                    for role in ("head","fix")}
        for seq in timestamps.values():
            assert np.all(np.diff(seq)>0)
        return timestamps


def trace_checks(out, row, timestamps=None):
    ep=row["episode"]
    matches=[]
    for base in (out,out/"local_results"):
        candidate=base/"actions"/ep/"actions_marker_ours.npz"
        if candidate.is_file() and hashlib.sha256(candidate.read_bytes()).hexdigest()==row["source_actions_sha256"]:
            matches.append(candidate)
    assert matches, f"Missing source actions used by replay: {ep}"
    with np.load(matches[0]) as labels, np.load(out/"replay"/ep/"trace.npz") as trace:
        if timestamps is not None:
            np.testing.assert_array_equal(labels["head_image_timestamp_ns"],timestamps)
        np.testing.assert_array_equal(labels["frame_index"],trace["source_action_frames"])
        np.testing.assert_array_equal(labels["head_image_timestamp_ns"],trace["source_action_timestamps_ns"])
        start,stop=row["first_source_row"],row["exclusive_stop_row"]
        count=stop-start-1
        assert np.all(labels["action_valid"][start:stop])
        np.testing.assert_array_equal(trace["commands"][:count,-1],labels["grasp_state"][start+1:stop])
        poses=labels["T_marker_grasp"][start+1:stop]
        np.testing.assert_allclose(trace["commands"][:count,:3],poses[:,:3,3],atol=1e-10,rtol=0)
        matrices=Rotation.from_quat(trace["commands"][:count,3:7]).as_matrix()
        np.testing.assert_allclose(matrices,poses[:,:3,:3],atol=1e-8,rtol=0)
        assert np.isfinite(trace["qpos"]).all()
    return count+1


def verify_hash(entry):
    path,digest=entry
    with path.open("rb") as stream:
        actual=hashlib.file_digest(stream,"sha256").hexdigest()
    if actual==digest:
        return 0
    with subprocess.Popen(["dd",f"if={path}","iflag=direct","bs=4194304","status=none"],
                          stdout=subprocess.PIPE) as process:
        direct=hashlib.file_digest(process.stdout,"sha256").hexdigest()
        if process.wait()!=0:
            raise IOError(f"Direct verification failed: {path}")
    with path.open("rb") as stream:
        repeated=hashlib.file_digest(stream,"sha256").hexdigest()
    if repeated!=digest or direct!=digest:
        raise ValueError(f"Published file disagrees with source: {path} (buffered {repeated}, direct {direct}, expected {digest})")
    return 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    a=p.parse_args()
    sources=json.loads((a.out/"transfer/inventory.json").read_text())["episodes"]
    summary=json.loads((a.out/"replay/summary.json").read_text())
    assert summary["complete"] and summary["expected"]==len(sources)==21
    assert set(sources)=={r["episode"] for r in summary["results"]}
    assert {d.name for d in a.data.glob("episode_*") if d.is_dir()}==set(sources)
    expected_bytes=0
    total_frames=0
    published=[]
    corrected_source_receipts=[]
    counts=dict(original_files=0,full_grasp_cycles=0,tabletop_start=0,stacked_start=0,
                no_complete_grasp_cycle=0,valid_cycle_no_lift=0,lifted_without_placement=0,
                exact_trace_waypoints=0,failed_to_replay=0)
    for row in summary["results"]:
        ep=row["episode"]
        entry=sources[ep]
        receipt=json.loads((a.out/"transfer"/f"{ep}.verified.json").read_text())
        with (a.out/"transfer"/f"{ep}.head.pack").open("rb") as pack:
            assert pack.read(len(MAGIC))==MAGIC
            source_hashes=json.loads(pack.readline())["hashes"]
        checked_source_hashes=original_hashes(a.out,ep,entry,source_hashes)
        if checked_source_hashes!=source_hashes:
            corrected_source_receipts.append(ep)
        assert receipt["episode"]==ep
        assert receipt["frames"]==entry["frames"]
        assert set(receipt["files"])==set(source_hashes)==set(entry["files"])
        for name, file in receipt["files"].items():
            path=a.data/ep/name
            assert path.stat().st_size==file["bytes"]==entry["files"][name]["bytes"]
            assert file["sha256"]==checked_source_hashes[name]
            published.append((path,file["sha256"]))
            expected_bytes+=file["bytes"]
            counts["original_files"]+=1
        captured=media_checks(a.data/ep,entry)
        total_frames+=entry["frames"]
        if "error" in row:
            counts["failed_to_replay"]+=1
            continue
        counts["exact_trace_waypoints"]+=trace_checks(a.out,row,captured["head"])
        counts["stacked_start" if row["stacked_start"] else "tabletop_start"]+=1
        counts["full_grasp_cycles"]+=int(row["complete_grasp_cycle"])
        if not row["success"]:
            if not row["complete_grasp_cycle"]:
                counts["no_complete_grasp_cycle"]+=1
            elif not row["lifted"]:
                counts["valid_cycle_no_lift"]+=1
            else:
                counts["lifted_without_placement"]+=1
    assert total_frames==3651 and expected_bytes==67424588308
    assert counts["exact_trace_waypoints"]==summary["replayed_action_frames"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        repeated_reads=sum(pool.map(verify_hash,published))
    result=dict(status="verified",source_episodes=len(sources),source_frames=total_frames,
                original_bytes=expected_bytes,rehash_verified_files=len(published),
                repeat_reads_verified=repeated_reads,source_hash_rereads=corrected_source_receipts,**counts)
    json_write(a.out/"verification.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
