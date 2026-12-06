"""Verify the uploaded originals, prepare recorded actions, and build the replay manifest."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import time

from transport import json_write, unpack


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def process(code, out, inventory, episode, gpu):
    cfg = out/"yolo"/f"gpu{gpu}"
    cfg.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), YOLO_CONFIG_DIR=str(cfg))
    command = [sys.executable, "-u", str(code/"prepare_block.py"), "--raw", str(out/"head_input"),
               "--out", str(out), "--inventory", str(inventory), "--episode", episode]
    with (out/"logs"/f"{episode}_prepare.log").open("ab") as log:
        result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, timeout=1800)
    if result.returncode:
        raise RuntimeError(f"prepare exited {result.returncode} on GPU {gpu}")


def verified_action(out, name):
    for base in (out, out/"local_results"):
        folder = base/"actions"/name
        receipt = folder/"receipt.json"
        geometry = base/"reset_geometry"/(name+".json")
        if not receipt.is_file() or not geometry.is_file():
            continue
        report = json.loads(receipt.read_text())
        data = folder/"actions_marker_ours.npz"
        if data.is_file() and sha(data) == report["actions_sha256"]:
            return folder, geometry
    return None


def run(args):
    code = Path(__file__).resolve().parent
    out = args.out
    transfer = out/"transfer"
    inventory = transfer/"inventory.json"
    source = json.loads(inventory.read_text())
    names = list(source["episodes"])
    gpus = args.gpus
    reserved = set([names[0], names[-1], names[-2]])
    status_file = out/"pipeline_status.json"
    unpacking, preparing = {}, {}
    transfer_errors, action_errors = {}, {}
    prepared = {}
    since = time.monotonic()
    last = None
    with ThreadPoolExecutor(max_workers=4) as disk, ThreadPoolExecutor(max_workers=len(gpus)) as gpu_pool:
        while True:
            for key, future in tuple(unpacking.items()):
                if not future.done():
                    continue
                unpacking.pop(key)
                try:
                    future.result()
                except Exception as err:
                    transfer_errors[":".join(key)] = repr(err)
            for name, (slot, future) in tuple(preparing.items()):
                if not future.done():
                    continue
                preparing.pop(name)
                try:
                    future.result()
                except Exception as err:
                    action_errors[name] = repr(err)

            head = {ep for ep in names if (out/"head_input"/ep/"head_verified.json").is_file()}
            originals = {ep for ep in names if (transfer/(ep+".verified.json")).is_file()}
            for ep in names:
                if ep not in prepared:
                    hit = verified_action(out,ep)
                    if hit is not None:
                        prepared[ep] = hit
            for failed, message in tuple(transfer_errors.items()):
                ep, role = failed.split(":")
                packet = re.search(r"packet (\d{4}):", message)
                if packet and (transfer/"repairs"/f"{ep}.{role}.{packet[1]}.raw.zst").is_file():
                    transfer_errors.pop(failed)
            for ep in names:
                for role, already in (("head", head), ("fix", originals)):
                    if len(unpacking) >= 4:
                        break
                    key = (ep,role)
                    if ep in already or key in unpacking or ":".join(key) in transfer_errors:
                        continue
                    if role == "fix" and ep not in head:
                        continue
                    p = transfer/f"{ep}.{role}.pack"
                    if p.is_file() and p.with_suffix(".json").is_file():
                        unpacking[key] = disk.submit(unpack,p,source,args.data,out)

            if len(prepared) < len(names):
                if not (out/"hand_calibration.json").is_file():
                    local = out/"local_results"/"hand_calibration.json"
                    if local.is_file() and names[0] in prepared:
                        shutil.copyfile(local, out/"hand_calibration.json")
                slots = [slot for slot in gpus if slot not in {value[0] for value in preparing.values()}]
                if not (out/"hand_calibration.json").is_file():
                    slots = slots[:1] if not preparing else []
                for slot in slots:
                    eligible = [ep for ep in names if ep in head and ep not in prepared
                                and ep not in preparing and ep not in action_errors
                                and (ep not in reserved or time.monotonic() - since >= 1800)]
                    if eligible:
                        ep = eligible[0]
                        preparing[ep] = slot, gpu_pool.submit(process, code,out,inventory,ep,slot)

            complete = len(originals) == len(names) and len(prepared.keys() | action_errors.keys()) == len(names) and not preparing
            status = dict(total=len(names), head_verified=len(head), originals_verified=len(originals),
                          extracted=len(prepared), unpacking=[list(k) for k in unpacking],
                          preparing={k:v[0] for k,v in preparing.items()}, transfer_errors=transfer_errors,
                          action_errors=action_errors, complete=complete)
            snapshot=json.dumps(status,sort_keys=True)
            if last != snapshot:
                print(snapshot,flush=True)
                last=snapshot
            status["updated_utc"]=datetime.now(timezone.utc).isoformat()
            json_write(status_file,status)
            if len(prepared.keys() | action_errors.keys()) == len(names) and not preparing:
                ready = out/"ready_actions"
                ready.mkdir(exist_ok=True)
                poses = {}
                for ep in names:
                    if ep in prepared:
                        action_folder, path = prepared[ep]
                        if not (ready/ep).exists():
                            (ready/ep).symlink_to(action_folder)
                        poses[ep] = json.loads(path.read_text())
                    else:
                        path = out/"reset_geometry"/(ep+".json")
                        if path.is_file():
                            poses[ep] = json.loads(path.read_text())
                json_write(out/"replay_geometry.json",poses)
                json_write(out/"replay_coverage.json",dict(total=len(names), names=names,
                           processed=list(prepared), errors=action_errors))
            if complete:
                return
            if time.monotonic() - since > args.timeout:
                raise TimeoutError("Pipeline reached its configured run time")
            time.sleep(5)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--gpus",nargs="+",type=int,default=[2,3])
    p.add_argument("--timeout",type=int,default=24000)
    args=p.parse_args()
    with (args.out/"pipeline.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__=="__main__":
    main()
