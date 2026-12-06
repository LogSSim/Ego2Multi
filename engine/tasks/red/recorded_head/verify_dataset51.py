"""Independently verify the final originals in the consolidated dataset."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

import h5py
import numpy as np

from original_hash_evidence import original_hashes
from transport import MAGIC, json_write


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def checked_file(pair):
    path,expected=pair
    observed=sha(path)
    if observed==expected:
        return 0
    with subprocess.Popen(["dd",f"if={path}","iflag=direct","bs=4194304","status=none"],
                          stdout=subprocess.PIPE) as process:
        direct=hashlib.file_digest(process.stdout,"sha256").hexdigest()
        if process.wait()!=0:
            raise IOError(f"Independent direct read failed: {path}")
    observed=sha(path)
    if observed!=expected or direct!=expected:
        raise ValueError(f"Retained file differs from verified source: {path} ({observed}, {direct}, {expected})")
    return 1


def verify(out,data,previous):
    transfer=out/"transfer"
    full=json.loads((transfer/"inventory51.json").read_text())["episodes"]
    source=json.loads((transfer/"inventory.json").read_text())["episodes"]
    reused=json.loads((transfer/"reused_originals.json").read_text())["episodes"]
    assert len(full)==51 and len(source)==30 and len(reused)==21 and full.keys()==source.keys()|reused.keys()
    assert {p.name for p in data.glob("episode_*") if p.is_dir()}==set(full)
    files=[]
    renewed=[]
    bytes_total=0
    frames=0
    result_episodes={}
    for ep,entry in full.items():
        copy=data/ep
        prior=ep in reused
        parent=previous if prior else out
        manifest=parent/"transfer"/f"{ep}.verified.json"
        if prior:
            assert str(copy.resolve())==reused[ep]["original_dataset_path"]
            assert sha(manifest)==reused[ep]["receipt_sha256"]
        else:
            assert not copy.is_symlink()
        receipt=json.loads(manifest.read_text())
        pack_file=parent/"transfer"/f"{ep}.head.pack"
        with pack_file.open("rb") as pack:
            assert pack.read(len(MAGIC))==MAGIC
            recorded=json.loads(pack.readline())["hashes"]
        hashes=original_hashes(parent,ep,entry,recorded)
        if hashes!=recorded:
            renewed.append(ep)
        assert receipt["frames"]==entry["frames"]
        assert receipt["episode"]==ep and set(receipt["files"])==set(hashes)==set(entry["files"])
        for name,info in receipt["files"].items():
            path=copy/name
            assert path.is_file() and not path.is_symlink()
            assert path.stat().st_size==info["bytes"]==entry["files"][name]["bytes"]
            assert info["sha256"]==hashes[name]
            bytes_total+=info["bytes"]
            files.append((path,info["sha256"]))
        with h5py.File(copy/"episode.hdf5","r") as h:
            count=int(h.attrs["committed_frames"])
            metadata=json.loads(h.attrs["metadata_json"])
            assert metadata==entry["metadata"] and count==entry["frames"]==len(h["frames"])
            assert set(h["data"])==set(entry["datasets"])
            for name,spec in entry["datasets"].items():
                assert list(h["data"][name].shape)==spec["shape"]
            records=[json.loads(row) for row in h["frames"]]
            assert [row["index"] for row in records]==list(range(count))
            for role in ("head","fix"):
                timestamps=np.array([row[role]["image_timestamp_ns"] for row in records],np.int64)
                assert np.all(np.diff(timestamps)>0)
            frames+=count
        result_episodes[ep]=dict(origin="prior_verified" if prior else "new_transferred",
                                original_files={name:v["sha256"] for name,v in receipt["files"].items()},frames=count)
    assert len(files)==255 and frames==8725 and bytes_total==161127027519
    with ThreadPoolExecutor(max_workers=5) as pool:
        repeats=sum(pool.map(checked_file,files))
    result=dict(status="verified",episodes=len(full),original_files=len(files),raw_frames=frames,
                original_bytes=bytes_total,new_episodes=len(source),reused_episodes=len(reused),
                rechecked_files=repeats,source_hash_rereads=renewed,per_episode=result_episodes)
    json_write(out/"verification.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="per_episode"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","data","previous"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    verify(a.out,a.data,a.previous)
