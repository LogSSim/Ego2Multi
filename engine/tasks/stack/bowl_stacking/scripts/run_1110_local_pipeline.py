#!/usr/bin/env python3
"""Process verified November 10 captures serially on the local GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import threading
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "preours/.egoforce_env/bin/python"
SAPIENS = ROOT / "preours/.sapiens2_runtime/bin/python"
CONVERT = ROOT.parents[1] / "anaconda3/envs/robocasa/bin/python"
DEFAULT_OUTPUT = ROOT / "our_data/1110_lemon_combined/local_processing"
INTAKE = ROOT / "our_data/1110_lemon_processed/intake"
CONFIGURATION = ROOT / "our_data/1109_10_demos_processed"
STATE_LOCK = threading.RLock()
CPU_STAGES = {"head_removal_qa", "gripper", "publish_head_review", "prune_cache", "aggregate_validation"}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def manifest_row(output, name):
    episode = output / "processing/episodes" / name
    return dict(episode=name, source_batch="1110_lemon", raw_episode=str(episode / "converted" / name),
                geometry=str(episode / "geometry/geometry.npz"),
                trajectory=str(episode / "baseline/trajectory.npz"),
                raw_actions=str(episode / "baseline/actions_marker_raw.npz"),
                fit=str(episode / "hand/nn_v5/episodes" / name / "nn_v5_stereo_fit.npz"),
                optimized_actions=str(episode / "target_variants/early_reference/optimized/actions_marker_optimized.npz"),
                humanego_head=str(output / "original_humanego" / name / "head"),
                gripper_head=str(output / "gripper" / name / "head"))


def run_step(output, name, stage, command, state):
    worker = "cpu_postprocess" if stage in CPU_STAGES else "gpu_pipeline"
    with STATE_LOCK:
        episode_state = state["episodes"].setdefault(name, {})
        state.update(status="running", current_episode=name, current_stage=stage, updated_utc=now())
        episode_state[stage] = dict(status="running", started_utc=now(), command=list(map(str, command)))
        state.setdefault("active_workers", {})[worker] = dict(episode=name, stage=stage)
        write(output / "status.json", state)
    log = output / "logs" / name / (stage + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="" if stage in CPU_STAGES else "0", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                       PYTHONUNBUFFERED="1", HF_HOME=str(ROOT / "preours/post_cache"),
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with log.open("a") as stream:
        stream.write(json.dumps(dict(started_utc=now(), command=list(map(str, command)))) + "\n")
        stream.flush()
        process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT)
        with STATE_LOCK:
            state["active_workers"][worker]["pid"] = process.pid
            write(output / "status.json", state)
        code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, list(map(str, command)))
    with STATE_LOCK:
        episode_state[stage].update(status="passed", completed_utc=now(), elapsed_s=time.monotonic() - start)
        state["active_workers"].pop(worker, None)
        write(output / "status.json", state)


def transfer_command(args, inventory, row):
    source = args.output / "raw_cache" / row["episode"]
    source.mkdir(parents=True, exist_ok=True)
    available = shutil.disk_usage(args.output).free
    if available < max(15 << 30, row["bytes"] * 3):
        raise RuntimeError(f"Insufficient free space for a complete episode: {available} bytes")
    ssh = ["ssh", "-S", args.control_socket, "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]
    remote = f"{args.remote_user}@{inventory['source_host']}:{inventory['source_root']}/{row['episode']}/"
    return ["rsync", "-az", "--compress-choice=zstd", "--compress-level=3", "--stats", "--partial", "--timeout=120",
            "-e", shlex.join(ssh), "--include=episode.hdf5", "--exclude=*", remote, str(source) + "/"]


def trajectory_command(args, name, ready, stage="all", inventory_path=None, status_output=None):
    output = args.output
    command = [MAIN, "-u", ROOT / "scripts/process_lemon_marker_batch.py", "--inventory", inventory_path or args.inventory,
        "--raw-root", output / "raw_cache", "--ready-manifest", ready, "--output", output / "processing",
        "--viewer-root", output / "intermediate_viewers", "--python", MAIN, "--convert-python", CONVERT,
        "--wilor-python", MAIN, "--sapiens-python", SAPIENS, "--hand-calibration", CONFIGURATION / "calibration/hand_calibration.json",
        "--postprocess-config", CONFIGURATION / "postprocess_config.json", "--target-variant", "early_reference",
        "--marker-size-note", "User-confirmed same left-hand operator and 100 mm ID0/ID1 markers as November 9; per-frame head pose.",
        "--stage", stage, "--episode", name, "--strict-conversion"]
    if status_output is not None:
        command.extend(["--status-output", status_output])
    return command


def prefetch_episode(args, inventory, row):
    source = args.output / "raw_cache" / row["episode"] / "episode.hdf5"
    started = time.monotonic()
    log = args.output / "logs" / row["episode"] / "prefetch.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_file() or source.stat().st_size != row["bytes"]:
        command = transfer_command(args, inventory, row)
        with log.open("a") as stream:
            stream.write(json.dumps(dict(started_utc=now(), command=command)) + "\n")
            stream.flush()
            subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    write(log.with_suffix(".json"), dict(status="transferred_pending_sha256", episode=row["episode"],
          completed_utc=now(), bytes=source.stat().st_size, elapsed_s=time.monotonic() - started))
    if args.prepare_next:
        receipt = read(args.ready_manifest)["episodes"][row["episode"]]
        observed = [digest(source), digest(source)]
        if observed != [receipt["sha256"]] * 2:
            raise RuntimeError("Prefetched source failed two SHA256 checks: " + row["episode"])
        status_root = args.output / "prefetch_prepare" / row["episode"]
        inventory_path, ready_path = status_root / "inventory.json", status_root / "ready_manifest.json"
        write(inventory_path, dict(inventory, episodes=[row]))
        write(ready_path, dict(episodes={row["episode"]: receipt}))
        command = trajectory_command(args, row["episode"], ready_path, "prepare", inventory_path, status_root)
        with (log.parent / "prefetch_prepare.log").open("a") as stream:
            stream.write(json.dumps(dict(started_utc=now(), command=list(map(str, command)))) + "\n")
            stream.flush()
            subprocess.run(list(map(str, command)), cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                           env=dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4"), check=True)
        receipts = args.output / "processing/episodes" / row["episode"] / "receipts"
        for stage in ("convert", "geometry"):
            if read(receipts / (stage + ".json"))["status"] != "passed":
                raise RuntimeError("CPU pre-processing failed: " + row["episode"] + " " + stage)


def process_episode(args, inventory, row, receipt, state, source_ready=None, submit_postprocess=None):
    output, name = args.output, row["episode"]
    source = output / "raw_cache" / name
    source.mkdir(parents=True, exist_ok=True)
    hdf5 = source / "episode.hdf5"
    if args.wait_for_source:
        deadline = time.monotonic() + 1800
        with STATE_LOCK:
            state.update(status="waiting_for_source", current_episode=name, updated_utc=now())
            write(output / "status.json", state)
        while not hdf5.is_file() or hdf5.stat().st_size != row["bytes"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("Source transfer did not complete within 30 minutes")
            time.sleep(5)
    if not args.skip_transfer and (not hdf5.is_file() or hdf5.stat().st_size != row["bytes"]):
        run_step(output, name, "transfer", transfer_command(args, inventory, row), state)
    if not hdf5.is_file() or hdf5.stat().st_size != row["bytes"]:
        raise RuntimeError(f"Source transfer is incomplete: {hdf5}")
    with STATE_LOCK:
        state.update(status="verifying_source", current_episode=name, updated_utc=now())
        write(output / "status.json", state)
    hashes = [digest(hdf5), digest(hdf5)]
    source_check = dict(status="passed" if hashes == [receipt["sha256"]] * 2 else "failed",
                        observed_sha256=hashes, expected_sha256=receipt["sha256"], completed_utc=now())
    write(output / "source_checks" / (name + ".json"), source_check)
    if source_check["status"] != "passed":
        raise RuntimeError("Local source failed two SHA256 checks: " + name)
    if source_ready is not None:
        source_ready()
    ready = output / "ready_manifest.json"
    ready_data = read(ready) if ready.is_file() else dict(episodes={})
    ready_data["episodes"][name] = dict(receipt, status="verified", local_source=str(hdf5))
    write(ready, ready_data)
    run_step(output, name, "trajectories", trajectory_command(args, name, ready), state)
    episode = output / "processing/episodes" / name
    required = [episode / "receipts/baseline.json", episode / "receipts/optimized_early_reference.json"]
    if any(not path.is_file() or read(path)["status"] != "passed" for path in required):
        raise RuntimeError("One or both trajectory variants failed: " + name)
    row_paths = manifest_row(output, name)
    run_step(output, name, "humanego", [ROOT / "scripts/run_original_humanego_head_local.sh",
        "--source-episode", row_paths["raw_episode"], "--output", row_paths["humanego_head"]], state)
    if submit_postprocess is not None:
        submit_postprocess(row, receipt)
    else:
        postprocess_episode(args, inventory, row, receipt, state)


def postprocess_episode(args, inventory, row, receipt, state):
    output, name = args.output, row["episode"]
    episode = output / "processing/episodes" / name
    hdf5 = output / "raw_cache" / name / "episode.hdf5"
    row_paths = manifest_row(output, name)
    head_qa = output / "qa" / name / "head_removal_qa.json"
    run_step(output, name, "head_removal_qa", [CONVERT, ROOT / "scripts/audit_original_humanego_episode.py",
        "--source-hdf5", hdf5, "--product", row_paths["humanego_head"],
        "--expected-source-sha256", receipt["sha256"], "--expected-frames", row["committed_frames"],
        "--receipt", head_qa, "--events", episode / "hand/nn_v5/episodes" / name / "gripper_events.json"], state)
    run_step(output, name, "gripper", [MAIN, ROOT / "scripts/render_original_humanego_gripper.py",
        "--humanego-head", row_paths["humanego_head"], "--raw-actions", row_paths["raw_actions"],
        "--geometry", row_paths["geometry"], "--output", row_paths["gripper_head"], "--resume"], state)
    with (output / "publication.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish_processed_episode(args, inventory, row, receipt, state, head_qa)


def publish_processed_episode(args, inventory, row, receipt, state, head_qa):
    output, name = args.output, row["episode"]
    episode = output / "processing/episodes" / name
    run_step(output, name, "publish_head_review", [CONVERT, ROOT / "scripts/publish_1110_local_head_review.py",
        "--episode", name, "--head-qa", head_qa], state)
    if args.prune_cache:
        run_step(output, name, "prune_cache", [CONVERT, ROOT / "scripts/publish_1110_local_head_review.py",
            "--episode", name, "--prune-cache"], state)
    issue_path = episode / "processing_issue.json"
    if issue_path.is_file():
        issue = read(issue_path)
        if issue.get("status") in ("failed", "deferred_phase_review"):
            write(issue_path, dict(issue, status="resolved", resolved_utc=now(),
                                  resolution="Episode passed processing and publication verification on retry"))
    run_step(output, name, "aggregate_validation", [CONVERT, ROOT / "scripts/aggregate_lemon53_validation.py",
        "--report-only-status", "--require-episode-validated", name], state)
    with STATE_LOCK:
        state["episodes"][name].update(status="complete", completed_utc=now(),
                                   source_sha256=receipt["sha256"], frames=row["committed_frames"])
        completed = [name for name, result in state["episodes"].items() if result.get("status") == "complete"]
        state.update(total_complete_count=len(completed),
                 selected_complete_count=sum(name in completed for name in state["selected_episodes"]),
                 all_1110_complete=len(completed) == len(inventory["episodes"]))
        write(output / "status.json", state)


def record_episode_failure(args, row, state, error):
    name = row["episode"]
    episode = args.output / "processing/episodes" / name
    baseline_log = episode / "logs/baseline.log"
    no_cycle = baseline_log.is_file() and "Phase selection failed: no_complete_first_cycle" in baseline_log.read_text()
    status = "deferred_phase_review" if no_cycle else "failed"
    result = dict(status=status, episode=name, error=repr(error), failed_utc=now(),
                  reason="No complete open-close-open cycle; original observations preserved" if no_cycle else "See original stage logs and receipts",
                  traceback=traceback.format_exc(), retained_for_review=True)
    history = args.output / "failure_history" / name / (now().replace(":", "-") + ".json")
    write(history, result)
    write(episode / "processing_issue.json", result)
    with STATE_LOCK:
        state["episodes"].setdefault(name, {}).update(result)
        state.update(status="continuing_after_episode_issue", error=repr(error), updated_utc=now())
        for worker, active in list(state.get("active_workers", {}).items()):
            if active["episode"] == name:
                del state["active_workers"][worker]
        write(args.output / "status.json", state)
    print(json.dumps(dict(episode=name, status=status, error=repr(error))), flush=True)


def run_selected(args, inventory, rows, ready, state):
    with ThreadPoolExecutor(max_workers=args.prefetch_depth) as executor, ThreadPoolExecutor(max_workers=1) as post_executor:
        futures = {}
        post_future = None

        def postprocess(row, receipt):
            try:
                postprocess_episode(args, inventory, row, receipt, state)
            except Exception as error:
                record_episode_failure(args, row, state, error)
                if not args.continue_on_error:
                    raise

        def submit_postprocess(row, receipt):
            nonlocal post_future
            if post_future is not None:
                post_future.result()
            post_future = post_executor.submit(postprocess, row, receipt)

        def schedule(index):
            if args.prefetch and index < len(rows) and index not in futures:
                futures[index] = executor.submit(prefetch_episode, args, inventory, rows[index])

        for index in range(min(args.prefetch_depth, len(rows))):
            schedule(index)
        for row_index, row in enumerate(rows):
            try:
                if row_index in futures:
                    with STATE_LOCK:
                        state.update(status="waiting_for_next", current_episode=row["episode"],
                                 current_stage="prefetch_and_prepare" if args.prepare_next else "prefetch", updated_utc=now())
                        write(args.output / "status.json", state)
                    futures.pop(row_index).result()
                schedule(row_index + args.prefetch_depth)
                if getattr(args, "overlap_postprocess", False):
                    process_episode(args, inventory, row, ready[row["episode"]], state,
                                    submit_postprocess=submit_postprocess)
                else:
                    process_episode(args, inventory, row, ready[row["episode"]], state)
            except Exception as error:
                record_episode_failure(args, row, state, error)
                schedule(row_index + args.prefetch_depth)
                if not args.continue_on_error:
                    raise
        if post_future is not None:
            post_future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=INTAKE / "inventory.json")
    parser.add_argument("--ready-manifest", type=Path, default=INTAKE / "ready_manifest.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--episode", action="append")
    selection.add_argument("--all-remaining", action="store_true")
    parser.add_argument("--skip-transfer", action="store_true")
    parser.add_argument("--wait-for-source", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--prefetch-depth", type=int, choices=(1, 2), default=1)
    parser.add_argument("--prepare-next", action="store_true")
    parser.add_argument("--prune-cache", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--overlap-postprocess", action="store_true")
    parser.add_argument("--retry-deferred", action="store_true")
    parser.add_argument("--remote-user", default="capture_host")
    parser.add_argument("--control-socket", default="/tmp/humanego1110-control.sock")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    inventory, ready = read(args.inventory), read(args.ready_manifest)["episodes"]
    if args.all_remaining:
        rows = []
        for row in inventory["episodes"]:
            publication = args.output / "processing/episodes" / row["episode"] / "review_publication.json"
            issue = publication.parent / "processing_issue.json"
            if not args.retry_deferred and issue.is_file() and read(issue).get("status") == "deferred_phase_review":
                continue
            if not publication.is_file() or read(publication).get("status") != "passed":
                rows.append(row)
    else:
        rows = [row for row in inventory["episodes"] if row["episode"] in set(args.episode)]
    if not args.all_remaining and {row["episode"] for row in rows} != set(args.episode):
        parser.error("Selected episodes must be in the source inventory")
    if args.prefetch and (args.skip_transfer or args.wait_for_source):
        parser.error("Prefetch cannot be combined with externally managed transfers")
    if args.prepare_next and not args.prefetch:
        parser.error("Preparing the next episode requires --prefetch")
    state_path = args.output / "status.json"
    state = read(state_path) if state_path.is_file() else dict(episodes={})
    if state.get("status") == "failed":
        write(args.output / "failure_history" / ("controller_" + now().replace(":", "-") + ".json"), state)
    state.pop("error", None)
    state.pop("traceback", None)
    state.update(pid=os.getpid(), selected_episodes=[row["episode"] for row in rows], updated_utc=now(),
                 scope="selected_episodes", expected_total=len(inventory["episodes"]))
    try:
        run_selected(args, inventory, rows, ready, state)
        completed = [row["episode"] for row in inventory["episodes"]
                     if state["episodes"].get(row["episode"], {}).get("status") == "complete"]
        all_complete = len(completed) == len(inventory["episodes"])
        state.update(status="complete" if all_complete else "selected_complete", completed_utc=now(),
                     selected_complete_count=sum(row["episode"] in completed for row in rows),
                     total_complete_count=len(completed), all_1110_complete=all_complete,
                     episode_issues={name: result["status"] for name, result in state["episodes"].items()
                                     if result.get("status") in ("failed", "deferred_phase_review")})
        if state["episode_issues"] and not all_complete:
            state["status"] = "completed_with_episode_issues"
        write(state_path, state)
        return 0
    except Exception as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc(), updated_utc=now())
        write(state_path, state)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
