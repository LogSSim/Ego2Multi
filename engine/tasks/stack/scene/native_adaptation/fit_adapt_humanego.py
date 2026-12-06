"""Warm-start the original HumanEgo trainer with its previous policy weights."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import reproduce_humanego_lemon as paper
import training.FlowMatchingTrainer as trainer

from transport import digest, json_write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "dataset", "out", "init"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    weights = torch.load(args.init, map_location="cpu", weights_only=False)
    assert weights["epoch"] == 400
    seed = dict(source=str(args.init), source_sha256=digest(args.init),
                dataset_sha256=digest(args.dataset / "dataset.json"), epochs=args.epochs, lr=5e-5)
    args.out.mkdir(parents=True, exist_ok=True)
    note = args.out / "warm_start.json"
    if note.is_file():
        assert json.loads(note.read_text()) == seed
    json_write(note, seed)
    reference, run = trainer.FlowMatchingModel, trainer.main

    class WarmStartModel(reference):
        def __init__(self, *positional, **keyword):
            super().__init__(*positional, **keyword)
            self.load_state_dict(weights["model"], strict=True)

    def train(config):
        config.lr = seed["lr"]
        config.warmup_steps = 150
        config.eval_every = 4
        return run(config)

    trainer.FlowMatchingModel = WarmStartModel
    trainer.main = train
    paper.train(SimpleNamespace(upstream=args.upstream, dataset=args.dataset, out=args.out, normalization=None,
                                epochs=args.epochs, workers=args.workers))


if __name__ == "__main__":
    main()
