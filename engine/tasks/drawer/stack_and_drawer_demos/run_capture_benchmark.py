"""Run the captured-demo experiment after its uploaded originals have been verified."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import time

from prepare_new_capture_batch import read, sha, write


class Experiment:
    def __init__(self, recipe):
        self.recipe = recipe
        self.root = Path(recipe["out"])
        self.code = Path(__file__).resolve().parent
        self.raw = Path(recipe["raw"])
        self.intake = self.root / "intake"
        self.run = self.root / "run"
        self.logs = self.root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                        MKL_NUM_THREADS="1", LP_NUM_THREADS="2", HF_HUB_OFFLINE="1", WANDB_MODE="disabled",
                        MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
                        ULTRALYTICS_AUTOINSTALL="false", YOLO_OFFLINE="true")

    def state(self, stage, **details):
        row = dict(task=self.recipe["task"], stage=stage, time=datetime.now().isoformat(timespec="seconds"), **details)
        write(self.root / "status.json", row)
        print(row, flush=True)

    def run_command(self, label, interpreter, file, *args, path=None, gpu=None, **environment):
        env = dict(self.env, PYTHONPATH=path or self.recipe["base_path"], **environment)
        if gpu is not None:
            yolo = self.root / "yolo" / f"gpu{gpu}"
            yolo.mkdir(parents=True, exist_ok=True)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), YOLO_CONFIG_DIR=str(yolo))
        cmd = [self.recipe[interpreter], "-u", str(file), *map(str, args)]
        with (self.logs / (label + ".log")).open("a", buffering=1) as log:
            print(cmd, file=log)
            subprocess.run(cmd, cwd=self.root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    def await_upload(self):
        recipe = self.recipe
        rows = read(Path(recipe["inventory"]))[recipe["task"]]
        names = [row["episode"] for row in rows]
        receipts = self.raw / "_transfer"
        published = -1
        attempted = set()
        batch_inventory = self.root / "arrived_inventory.json"
        while True:
            available = [row for row in rows if (receipts / (row["episode"] + ".json")).is_file()]
            count = len(available)
            if count == len(names):
                return names
            pending = [row["episode"] for row in available if row["episode"] not in attempted]
            if pending:
                self.state("preparing_verified_captures", verified=count, expected=len(names), pending=len(pending))
                write(batch_inventory, {recipe["task"]: available})
                try:
                    self.registration(batch_inventory)
                    self.extract_actions(pending, prefetch=True)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    print(f"Verified-batch preparation will be retried with the full inventory: {error}", flush=True)
                attempted.update(pending)
                published = -1
                continue
            if count != published:
                self.state("waiting_for_upload", verified=count, expected=len(names))
                published = count
            time.sleep(30)

    def registration(self, batch_inventory=None):
        recipe = self.recipe
        if batch_inventory is None:
            self.state("registering_uploads")
        shared = ("--task", recipe["task"], "--raw", self.raw, "--out", self.intake)
        code = self.code / "prepare_new_capture_batch.py"
        self.run_command("register", "sim", code, "register", *shared, "--previous", recipe["previous"],
                         "--inventory", batch_inventory or recipe["inventory"])
        if batch_inventory is None:
            self.state("measuring_captures")
        self.run_command("geometry", "sim", code, "measure", *shared, "--reference", recipe["geometry_reference"],
                         "--workers", recipe["geometry_workers"], path=recipe["prep_path"])

    def extract_actions(self, names, *, prefetch=False):
        recipe = self.recipe
        if not prefetch:
            self.state("extracting_actions", captures=len(names))
        code = Path(recipe["task_code"])
        stack = recipe["task"] == "stack_blocks"
        entry = self.code / "prepare_stack_capture_actions.py" if stack else code / "prepare_actions.py"
        data_option = "--data" if stack else "--captures"
        status = self.intake / "action_status.json"
        prior = read(status) if status.is_file() else dict(completed=[], errors={})
        done = set(prior["completed"])
        failures = prior["errors"]

        def prepare_episode(name, gpu):
            receipt = self.intake / "actions" / name / "receipt.json"
            action = receipt.with_name("actions_marker_ours.npz")
            source = read(self.raw / "_transfer" / (name + ".json"))["files"]["episode.hdf5"]["sha256"]
            measurement = self.intake / "measurements" / (name + ".json")
            evidence = dict(verified_original_hdf5_sha256=source)
            if not stack:
                evidence["drawer_measurement_sha256"] = sha(measurement)
            if receipt.is_file() and action.is_file():
                saved = read(receipt)
                if all(saved.get(key) == value for key, value in evidence.items()):
                    if saved["actions_sha256"] == sha(action):
                        return name
                    raise ValueError(f"Action receipt differs for {name}")
                if not stack and "drawer_measurement_sha256" in saved:
                    raise ValueError(f"Drawer capture or measurement changed after action extraction for {name}")
            self.run_command(name + "_action", "train", entry, data_option, self.raw, "--out", self.intake,
                             "--episode", name, path=recipe["prep_path"], gpu=gpu)
            saved = read(receipt)
            if saved["actions_sha256"] != sha(action):
                raise ValueError(f"Action receipt differs for {name}")
            if not stack:
                write(receipt, dict(saved, **evidence))
            return name

        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = {pool.submit(prepare_episode, name, recipe["prep_gpu"]): name for name in names}
            for job in as_completed(tasks):
                name = tasks[job]
                try:
                    done.add(job.result())
                    failures.pop(name, None)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    done.discard(name)
                    failures[name] = str(error)
                write(status, dict(completed=sorted(done), errors=failures))
            if failures and not stack and not prefetch:
                raise ValueError(f"Actions failed for {', '.join(failures)}")

    def replay(self):
        recipe = self.recipe
        self.state("replaying_new_captures")
        code = Path(recipe["task_code"])
        summary = self.intake / "replay" / "summary.json"
        assemble = self.code / "assemble_paired_replay_runs.py"
        combined = ("--new", self.intake, "--out", self.run, "--previous", recipe["previous_trial"])
        if recipe["task"] == "stack_blocks":
            prior = self.root / "resized_prior_replays"
            dimensions_file = self.intake / "dimensions.json"
            dimensions = read(dimensions_file)
            dimensions["green_edge_xy_m"] = dimensions["edge_m"] + recipe["green_growth_m"]
            write(dimensions_file, dimensions)
            self.run_command("replay", "sim", self.code / "replay_stack.py", "--data", self.raw,
                             "--out", self.intake, "--fixture", recipe["fixture"], "--skip-previews",
                             path=recipe["prep_path"])
            result = read(summary)
            root = self.intake
            if not result["training_qualified"]:
                self.state("calibrating_stack_replay", successful=result["successes"], total=result["total"])
                root = self.root / "calibrated_replays"
                self.run_command("repair_replay", "sim", self.code / "repair_stack_replays.py", "--raw", self.raw,
                                 "--source", self.intake, "--out", root, path=recipe["optimization_path"])
            self.run_command("replay_prior", "sim", self.code / "replay_wider_stack_prior.py", "--out", prior,
                             "--prior", recipe["previous_trial"], "--fixture", recipe["fixture"],
                             "--green-growth-m", recipe["green_growth_m"], path=recipe["prep_path"])
            self.run_command("replay_gate", "sim", assemble, "stack_blocks", *combined,
                             "--replays", root, "--prior-replays", prior)
        else:
            self.run_command("replay", "sim", code / "drawer_sim.py", "--measurements", self.intake / "measurements",
                             "--out", self.intake / "replay", "--actions", self.intake / "actions")
            self.run_command("replay_gate", "sim", assemble, "drawer", *combined)
        self.state("qualified_replay", summary=str(self.run / "replay" / "summary.json"))

    def prepare_training(self):
        recipe = self.recipe
        self.state("generating_paired_training_data")
        if recipe["task"] == "stack_blocks":
            entry = self.code / "prepare_capture_stack_flow.py"
            self.run_command("prepare_marker", "sim", entry, "--out", self.run, "--metadata", recipe["metadata"],
                             "--calibration", recipe["calibration"], "--reference-scene", recipe["reference_scene"],
                             "--workers", recipe["render_workers"], gpu=recipe["prep_gpu"])
        else:
            entry = self.code / "drawer" / "prepare_training.py"
            self.run_command("prepare_marker", "sim", entry, "--out", self.run, "--data", recipe["processed"],
                             "--metadata", recipe["metadata"], "--upstream", recipe["upstream"],
                             "--workers", recipe["render_workers"], "--extend-from", recipe["previous_data"],
                             "--append-captures", path=recipe["paper_path"], gpu=recipe["prep_gpu"],
                             DRAWER_PAPER_RUNTIME=recipe["paper_runtime"])
            test = read(Path(recipe["processed"]) / "placements.json")["test"]
            reference = read(Path(recipe["previous_data"]) / "placements.json")["test"]
            fixtures = read(self.run / "test_fixture.json")
            if test != reference or len(test) != 100 or fixtures["successes"] != len(test):
                raise ValueError("The original 100 Drawer fixtures must pass unchanged")

    def train(self):
        recipe = self.recipe
        paired = Path(recipe["paper_recipe"])
        preparation = read(paired)
        source = Path(preparation["source"])
        marker = self.run / ("ours_training" if recipe["task"] == "stack_blocks" else "training_marker")
        human = self.run / ("humanego_training" if recipe["task"] == "stack_blocks" else "training_humanego")
        epochs, batch = recipe["epochs"], preparation["batch_size"]
        self.state("training_from_scratch", epochs=epochs, batch=batch)

        def fit_marker():
            self.run_command("train_marker", "train", recipe["marker_trainer"], "--data", source, "--out", marker,
                             "--scratch-metadata", recipe["metadata"], "--epochs", epochs, "--batch", batch,
                             gpu=recipe["marker_gpu"])

        def fit_humanego():
            self.run_command("prepare_humanego", "sim", self.code / "prepare_paired_humanego.py", "--config", paired,
                             "--workers", recipe["render_workers"], path=recipe["paper_path"], gpu=recipe["human_gpu"],
                             DRAWER_PAPER_RUNTIME=recipe["paper_runtime"])
            self.run_command("train_humanego", "train", self.code / "matched_humanego_replay.py", "--config", paired,
                             "train", "--out", human, "--epochs", epochs, path=recipe["paper_path"], gpu=recipe["human_gpu"])

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(fit) for fit in (fit_marker, fit_humanego)]
            for job in as_completed(jobs):
                job.result()
        baseline, ours = read(human / "status.json"), read(marker / "status.json")
        manifest = read(source / "manifest.json")
        baseline_data = read(Path(preparation["packed_data"]) / "dataset.json")
        if (baseline["state"] != "complete" or ours["state"] != "complete" or ours["steps"] != baseline["steps"]
                or ours["epoch"] != epochs or baseline["epoch"] != epochs
                or baseline_data["source_manifest_sha256"] != sha(source / "manifest.json")
                or manifest["splits"] != baseline_data["splits"] or manifest["counts"] != baseline_data["counts"]):
            raise ValueError("The two trained checkpoints did not use matching data and update counts")
        write(self.run / "training_protocol.json", dict(train_windows=baseline["train_windows"],
              validation_windows=baseline["validation_windows"], gradient_updates=baseline["steps"], epochs=epochs,
              initialization="random", batch=batch, source_manifest_sha256=baseline_data["source_manifest_sha256"],
              same_marker_checkpoint_for_single_and_dual=True))
        return marker / "policy.pt", human / "latest.pt"

    def evaluate(self, marker, human):
        recipe = self.recipe
        self.state("evaluating_frozen_test_placements", placements=100)
        if recipe["task"] == "stack_blocks":
            evaluation = self.root / "native_evaluation"
            self.run_command("frozen_native_bank", "sim", self.code / "prepare_matched_stack_bank.py",
                             "--source", self.run, "--previous-source", recipe["previous_trial"],
                             "--previous-bank", recipe["previous_bank"], "--out", evaluation,
                             "--menagerie", recipe["menagerie"])
            marker_sha, human_sha = sha(marker), sha(human)
            write(self.run / "evaluation" / "comparison.json", dict(weights_sha256=dict(ours=marker_sha,
                  single_fix=marker_sha, humanego=human_sha), epochs=dict(humanego=recipe["epochs"])))
            native = self.code / "native_stack"
            self.run_command("native_suite", "sim", native / "run_native_suite.py", "--source", self.run,
                             "--out", evaluation, "--python", recipe["sim"], "--calibration", recipe["calibration"],
                             "--reference-scene", recipe["reference_scene"], "--gpus", *recipe["eval_gpus"],
                             "--lanes-per-gpu", 2, STACK_NATIVE_PYTHONPATH=recipe["base_path"],
                             STACK_HUMANEGO_PYTHONPATH=recipe["paper_path"])
            self.run_command("audit_native_suite", "sim", native / "audit_native_suite.py", "--run", evaluation,
                             "--source", self.run)
            return evaluation / "aggregate.csv"

        def job(method, condition, shard):
            name = f"{method}_{condition}_{shard}"
            target = self.run / "evaluation" / method / condition / f"shard_{shard}"
            self.run_command(name, "sim", Path(recipe["task_code"]) / "evaluate.py", "--run", self.run, "--data",
                             recipe["processed"], "--checkpoint", human if method == "humanego" else marker,
                             "--upstream", recipe["upstream"], "--method", method, "--condition", condition,
                             "--shards", 2, "--shard", shard, "--batch", 6, "--out", target,
                             path=recipe["paper_path"], gpu=recipe["eval_gpus"][shard],
                             DRAWER_PAPER_RUNTIME=recipe["paper_runtime"])

        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = [pool.submit(job, method, condition, shard) for method in ("humanego", "single", "dual")
                    for condition in ("clear", "occluded") for shard in range(2)]
            for future in as_completed(jobs):
                future.result()
        self.run_command("audit_drawer", "sim", Path(recipe["task_code"]) / "verify_results.py", "--run", self.run,
                         "--data", recipe["processed"])
        return self.run / "comparison.csv"

    def execute(self):
        with (self.root / "driver.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                names = self.await_upload()
                self.registration()
                self.extract_actions(names)
                self.replay()
                self.prepare_training()
                report = self.evaluate(*self.train())
                self.state("complete", report=str(report), sha256=sha(report))
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                prior = read(self.root / "status.json")["stage"]
                self.state("failed", at=prior, error=str(error), log_directory=str(self.logs))
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    Experiment(read(args.config)).execute()


if __name__ == "__main__":
    main()
