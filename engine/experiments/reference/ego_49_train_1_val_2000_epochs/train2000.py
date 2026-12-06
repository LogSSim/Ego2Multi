"""Train matched 49/1 policies with the original Flow Matching update function."""
import argparse
from dataclasses import fields
import fcntl
import json
from pathlib import Path
import random
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

import training.FlowMatchingTrainer as trainer
from select49 import read, sha, write
from setting2000 import (
    BATCH_SIZE, EPOCHS, HISTORICAL_STEPS, METHODS, PREVIOUS, REFERENCE_META, TASKS, UPSTREAM,
    checkpoint, fixed_inputs_sha, task_data, training,
)


def atomic_torch(path, values):
    temp = path.with_suffix(".partial")
    torch.save(values, temp)
    temp.replace(path)


class ResidentReplayLoader:
    def __init__(self, dataset, cfg, shuffle):
        self.dataset = dataset
        self.device = cfg.device
        self.rows = DataLoader(range(len(dataset)), batch_size=cfg.batch_size, shuffle=shuffle, num_workers=0)
        self.values = {key: value.to(cfg.device) for key, value in dataset.values.items()}

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        for indices in self.rows:
            indices = indices.to(self.device)
            batch = {key: values.index_select(0, indices) for key, values in self.values.items()}
            batch["x_rgb"] = batch["x_rgb"].float().mul_(1. / 255.)
            yield batch


def humanego_data(task, manifest, directory):
    from train_humanego49 import ReplayWindows

    dataset = PREVIOUS / "data" / f"{task}_humanego"
    receipt = read(dataset / "dataset.json")
    if (receipt["source_manifest_sha256"] != fixed_inputs_sha(task)
            or receipt["splits"] != manifest["splits"] or receipt["counts"] != manifest["counts"]):
        raise ValueError("Paired HumanEgo input manifest differs from the frozen 49/1 replay set")
    stats = read(PREVIOUS / "fit" / task / "humanego/dataset_stats.json")
    raw = yaml.safe_load((UPSTREAM / "cfg/training/serve_bread/HumanEgo.yaml").read_text())
    allowed = {field.name for field in fields(trainer.TrainConfig)}
    options = {key: value for key, value in raw.items() if key in allowed}
    options.update(
        model_horizon_weighting=raw["model_h_weighting"], model_horizon_beta=raw["model_h_beta"],
        task=None, data_sources=None, out_dir=str(directory), single_hand_side="left", device="cuda",
        use_aux_obj_dynamics=True, use_aux_visual_foresight=True, use_aux_temporal_contrastive=True,
        use_state_noise=True, state_grasp_noise_std=.02, make_video=False, enable_aug_interpolation=False,
        num_workers=0, seed=7, batch_size=BATCH_SIZE, epochs=EPOCHS, eval_every=EPOCHS,
    )
    cfg = trainer.TrainConfig(**options)
    trainer.set_seed(cfg.seed)
    loaders = []
    for role in ("train", "validation"):
        specs = [trainer.MPSSessions(str(dataset / (name + ".npz"))) for name in receipt["splits"][role]]
        for spec, name in zip(specs, receipt["splits"][role], strict=True):
            with np.load(spec.mps_path, allow_pickle=False) as replay:
                if str(replay["source_sha"]) != manifest["training_and_validation_replays"][name]["sha256"]:
                    raise ValueError(f"Wrong HumanEgo replay bytes for {name}")
        replay = ReplayWindows(specs, cfg.image_size, stats, enable_augmentation=role == "train")
        loaders.append(ResidentReplayLoader(replay, cfg, shuffle=role == "train"))
    model = trainer.FlowMatchingModel(
        single_hand=cfg.single_hand, pred_horizon=cfg.pred_horizon, max_ict=cfg.max_ict,
        img_size=cfg.image_size, patch_size=cfg.patch_size, vision_embed_dim=cfg.vision_embed_dim,
        num_decoder_layers=cfg.num_decoder_layers, num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout,
        horizon_weighting=cfg.model_horizon_weighting, horizon_beta=cfg.model_horizon_beta,
        use_pcd_features=cfg.use_pcd_features, use_aux_obj_dynamics=cfg.use_aux_obj_dynamics,
        use_aux_visual_foresight=cfg.use_aux_visual_foresight, use_aux_temporal_contrastive=cfg.use_aux_temporal_contrastive,
        use_region_attn=cfg.use_region_attn, use_pre_norm=cfg.use_pre_norm, use_ctx_norm=cfg.use_ctx_norm,
        use_done_in_flow=cfg.use_done_in_flow,
    ).to(cfg.device)
    return model, cfg, stats, *loaders


def marker_data(task, manifest, directory):
    import train_embodiment_camera as marker

    if tuple(manifest["robots"]) != ("free_gripper",) or manifest["arm_conditioning"] != "free_gripper_one_hot_v1":
        raise ValueError("Expected the frozen free-gripper dataset")
    metadata = read(REFERENCE_META)
    if manifest["init_sha256"] != metadata["reference_sha256"]:
        raise ValueError("Marker-ICT architecture metadata mismatch")
    cfg = SimpleNamespace(**metadata["cfg"])
    cfg.batch_size, cfg.epochs, cfg.out_dir = BATCH_SIZE, EPOCHS, str(directory)
    cfg.device, cfg.use_state_noise, cfg.num_workers = "cuda", False, 0
    cfg.lr, cfg.warmup_steps = 2e-4, 100
    trainer.set_seed(cfg.seed)
    stats = marker.training_stats(task_data(task), manifest["splits"]["train"])
    norm = (metadata["dataset_stats"], stats)
    values = marker.load_split(task_data(task), manifest, "train", norm)
    train = marker.Batches({key: value.to(cfg.device) for key, value in values.items()}, cfg, train=True)
    val_values = marker.load_split(task_data(task), manifest, "validation", norm)
    validation = marker.Batches(val_values, cfg, layout=1)
    return marker.TwoHeadMarkerICT(cfg).to(cfg.device), cfg, stats, train, validation


def publish(task, method, phase, cfg, stats, ema, identity, epoch, steps):
    weight = checkpoint(task, method, phase)
    weight.parent.mkdir(parents=True, exist_ok=True)
    state = dict(ema.model.state_dict())
    state.update(ema.shadow)
    write(weight.parent / "config.json", vars(cfg))
    write(weight.parent / "dataset_stats.json", stats)
    record = dict(model=state, cfg=vars(cfg), stats=stats, epoch=epoch, steps=steps, global_step=steps,
                  experiment=identity, variant="two_head_marker_ICT" if method == "ours" else "HumanEgo")
    atomic_torch(weight, record)
    write(weight.parent / "verified.json", dict(epoch=epoch, steps=steps, phase=phase, sha256=sha(weight),
          manifest_sha256=identity["data_manifest_sha256"], epoch_batch=(steps - 1) % identity["steps_per_epoch"] + 1))


class BudgetEMA(trainer.EMAModel):
    def __init__(self, model, cfg, milestone, on_budget):
        super().__init__(model, decay=cfg.ema_decay)
        self.steps = 0
        self.milestone = milestone
        self.on_budget = on_budget

    def update(self):
        super().update()
        self.steps += 1
        if self.steps == self.milestone:
            self.on_budget(self)


def run(task, method, directory):
    manifest_path = task_data(task) / "manifest.json"
    manifest = read(manifest_path)
    expected_sha = fixed_inputs_sha(task)
    if sha(manifest_path) != expected_sha or [len(manifest["splits"][r]) for r in ("train", "validation")] != [49, 1]:
        raise ValueError("Input replay IDs changed from the verified 49/1 run")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    with torch.cuda.device(0):
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Expected an H20 with bfloat16 support")
    method_setup = marker_data if method == "ours" else humanego_data
    model, cfg, stats, train, validation = method_setup(task, manifest, directory)
    updates = len(train)
    windows = sum(manifest["counts"][name] for name in manifest["splits"]["train"])
    if updates != (windows + BATCH_SIZE - 1) // BATCH_SIZE:
        raise ValueError("Matched update count does not agree with the frozen observation windows")
    max_steps = updates * EPOCHS
    milestone = HISTORICAL_STEPS[task]
    identity = dict(task=task, method=method, source="frozen 49/1 free-gripper replays",
                    data_manifest_sha256=expected_sha, initialization="random", seed=cfg.seed, epochs=EPOCHS,
                    batch=BATCH_SIZE, lr=cfg.lr, steps_per_epoch=updates, total_steps=max_steps, aligned_steps=milestone,
                    embodiment_conditioning="free_gripper_one_hot_v1" if method == "ours" else "none",
                    right_rgbd_pose=manifest.get("right_rgbd_pose") if method == "ours" else None,
                    architecture_metadata_sha256=sha(REFERENCE_META) if method == "ours" else None)
    write(directory / "protocol.json", identity)
    uses_fused = {"fused": True} if method == "ours" else {}
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, **uses_fused)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.use_amp)
    ema = BudgetEMA(model, cfg, milestone, lambda e: publish(
        task, method, "aligned", cfg, stats, e, identity, (e.steps - 1) // updates + 1, e.steps))
    resume = directory / "resume.pt"
    first_epoch = 1
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Resume checkpoint is from another protocol")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        ema.shadow = {name: tensor.to(cfg.device) for name, tensor in state["ema"].items()}
        ema.steps = state["steps"]
        first_epoch = state["epoch"] + 1
        torch.set_rng_state(state["torch_cpu"])
        torch.cuda.set_rng_state(state["torch_gpu"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        del state
    print(dict(task=task, method=method, windows=windows, updates_per_epoch=updates,
               historical_updates=milestone, first_epoch=first_epoch, total_steps=max_steps), flush=True)
    for epoch in range(first_epoch, EPOCHS + 1):
        if method == "ours":
            train.epoch = epoch
        losses, steps = trainer.train_one_epoch(model, train, optimizer, scaler, cfg, epoch, ema.steps, max_steps, ema)
        if steps != ema.steps or steps != epoch * updates:
            raise ValueError("Unexpected number of optimizer updates")
        if epoch == first_epoch or epoch % 5 == 0 or epoch == EPOCHS:
            row = dict(state="training", epoch=epoch, steps=steps, total_steps=max_steps, lr=losses["lr"],
                       loss=losses["loss"], position=losses["l_pos"], grasp=losses["l_g"], rotation=losses["l_rot"])
            write(directory / "status.json", row)
            with (directory / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(row, flush=True)
        if epoch % 40 == 0 or epoch == EPOCHS:
            atomic_torch(resume, dict(identity=identity, epoch=epoch, steps=steps, model=model.state_dict(),
                         ema=ema.shadow, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                         torch_cpu=torch.get_rng_state(), torch_gpu=torch.cuda.get_rng_state(),
                         python=random.getstate(), numpy=np.random.get_state()))
    publish(task, method, "final", cfg, stats, ema, identity, EPOCHS, max_steps)
    ema.apply_shadow()
    if method == "humanego":
        validation_scores = trainer.eval_ode_inference(model, validation, cfg=cfg)
    else:
        from train_embodiment_camera import evaluate
        validation_scores, _ = evaluate(model, validation, cfg, stats)
    write(directory / "validation.json", validation_scores)
    write(directory / "status.json", dict(state="complete", epoch=EPOCHS, steps=max_steps, total_steps=max_steps,
                                         sha256=sha(checkpoint(task, method)), manifest_sha256=expected_sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("method", choices=METHODS)
    args = parser.parse_args()
    location = training(args.task, args.method)
    location.mkdir(parents=True, exist_ok=True)
    with (location / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.task, args.method, location)
