"""Train the Ours policy on nested 100/1 replay data with aligned milestones."""
import argparse
import fcntl
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

import train2000 as previous
import training.FlowMatchingTrainer as trainer
from select49 import read, sha, write
from setting100 import (
    BATCH_SIZE, EPOCHS, PHASES, TASKS, budget, checkpoint, fixed_inputs_sha, task_data, training,
)


def export(task, phase, model, ema, cfg, stats, identity):
    epoch, steps = budget(task, phase)
    path = checkpoint(task, "ours", phase)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = dict(model.state_dict())
    state.update(ema.shadow)
    write(path.parent / "config.json", vars(cfg))
    write(path.parent / "dataset_stats.json", stats)
    previous.atomic_torch(path, dict(model=state, cfg=vars(cfg), stats=stats, epoch=epoch, steps=steps,
                                    global_step=steps, experiment=identity, variant="two_head_marker_ICT"))
    write(path.parent / "verified.json", dict(phase=phase, epoch=epoch, steps=steps, sha256=sha(path),
          manifest_sha256=identity["data_manifest_sha256"]))
    print(f"Checkpoint {phase} at epoch {epoch}, step {steps}", flush=True)


class MatchedEMA(trainer.EMAModel):
    def __init__(self, model, cfg, milestones, save):
        super().__init__(model, decay=cfg.ema_decay)
        self.steps = 0
        self.milestones = milestones
        self.save = save

    def update(self):
        super().update()
        self.steps += 1
        phase = self.milestones.get(self.steps)
        if phase:
            self.save(phase, self)


def run(task, root):
    source = task_data(task) / "manifest.json"
    manifest = read(source)
    if sha(source) != fixed_inputs_sha(task) or [len(manifest["splits"][k]) for k in ("train", "validation")] != [100, 1]:
        raise ValueError("The frozen 100/1 manifest changed")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    previous.task_data = task_data
    model, cfg, stats, batches, validation = previous.marker_data(task, manifest, root)
    updates = len(batches)
    plan = {phase: budget(task, phase)[1] for phase in PHASES}
    if updates * EPOCHS != plan["final"]:
        raise ValueError("Unexpected training update count")
    identity = dict(task=task, method="ours", initialization="random", seed=cfg.seed, epochs=EPOCHS,
                    batch=BATCH_SIZE, lr=cfg.lr, steps_per_epoch=updates, budgets=plan, train_replays=100,
                    data_manifest_sha256=sha(source), parent_49_manifest_sha256=manifest["parent_49_manifest_sha256"],
                    embodiment_conditioning="free_gripper_one_hot_v1", right_rgbd_pose=manifest["right_rgbd_pose"])
    write(root / "protocol.json", identity)
    schedule = trainer.get_lr_cosine_with_warmup

    def reference_schedule(lr, step, warmup, total, minimum_ratio):
        matched = plan["matched"]
        return schedule(lr, min(step, matched), warmup, matched, minimum_ratio)

    trainer.get_lr_cosine_with_warmup = reference_schedule
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)
    ema = MatchedEMA(model, cfg, {steps: name for name, steps in plan.items() if name != "final"},
                    lambda phase, ema: export(task, phase, model, ema, cfg, stats, identity))
    resume = root / "resume.pt"
    begin = 1
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("Resume checkpoint uses a different protocol")
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        ema.shadow = {key: value.to(cfg.device) for key, value in saved["ema"].items()}
        ema.steps = saved["steps"]
        begin = saved["epoch"] + 1
        torch.set_rng_state(saved["torch_cpu"])
        torch.cuda.set_rng_state(saved["torch_gpu"])
        np.random.set_state(saved["numpy"])
        random.setstate(saved["python"])
        del saved
    print(identity, "first epoch", begin, flush=True)
    for epoch in range(begin, EPOCHS + 1):
        batches.epoch = epoch
        losses, steps = trainer.train_one_epoch(model, batches, optim, scaler, cfg, epoch,
                                               ema.steps, plan["final"], ema)
        if steps != epoch * updates or steps != ema.steps:
            raise ValueError("Training steps drifted")
        if epoch == begin or epoch % 5 == 0:
            values = dict(state="training", epoch=epoch, steps=steps, total_steps=plan["final"],
                          lr=losses["lr"], loss=losses["loss"])
            write(root / "status.json", values)
            with (root / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(values) + "\n")
            print(values, flush=True)
        if epoch % 40 == 0:
            previous.atomic_torch(resume, dict(identity=identity, epoch=epoch, steps=steps, model=model.state_dict(),
                ema=ema.shadow, optimizer=optim.state_dict(), scaler=scaler.state_dict(),
                torch_cpu=torch.get_rng_state(), torch_gpu=torch.cuda.get_rng_state(),
                numpy=np.random.get_state(), python=random.getstate()))
    export(task, "final", model, ema, cfg, stats, identity)
    ema.apply_shadow()
    from train_embodiment_camera import evaluate

    validation_metrics, _ = evaluate(model, validation, cfg, stats)
    write(root / "validation.json", validation_metrics)
    write(root / "status.json", dict(state="complete", epoch=EPOCHS, steps=plan["final"],
                                  total_steps=plan["final"], sha256=sha(checkpoint(task, "ours"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    task = parser.parse_args().task
    root = training(task)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(task, root)
