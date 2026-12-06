#!/usr/bin/env python3
"""CPU-only full integrity gate for one original HumanEgo head-removal episode."""
from pathlib import Path
import argparse
import json

from audit_1110_head_removal import IMPLEMENTATION_FILES, audit_episode, digest, read_json, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hdf5", type=Path, required=True)
    parser.add_argument("--product", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--episode")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--events", type=Path)
    parser.add_argument("--qa-root", type=Path)
    arguments = parser.parse_args()
    source = arguments.source_hdf5.resolve()
    product = arguments.product.resolve()
    receipt_path = arguments.receipt.resolve()
    episode = arguments.episode or source.parent.name
    expected_hash = arguments.expected_source_sha256.lower()
    if len(expected_hash) != 64 or any(character not in "0123456789abcdef" for character in expected_hash):
        parser.error("--expected-source-sha256 must be a 64-character SHA256 from the trusted source manifest")
    if arguments.expected_frames < 1:
        parser.error("--expected-frames must be positive")
    qa_root = (arguments.qa_root or receipt_path.parent).resolve()
    qa_root.mkdir(parents=True, exist_ok=True)
    actual_hashes = {name: digest(arguments.repo.resolve() / filename) for name, filename in IMPLEMENTATION_FILES.items()}
    row = dict(episode=episode, committed_frames=arguments.expected_frames, bytes=source.stat().st_size)
    checksum = dict(sha256=expected_hash, bytes=source.stat().st_size,
                    files={"episode.hdf5": {"path": str(source)}})
    receipt = audit_episode(qa_root, row, checksum, actual_hashes, source_path=source,
                            product_path=product, event_path=arguments.events)
    receipt["audit_entrypoint"] = str(Path(__file__).resolve())
    receipt["audit_entrypoint_sha256"] = digest(Path(__file__))
    receipt["audit_implementation_sha256"] = digest(Path(__file__).with_name("audit_1110_head_removal.py"))
    receipt["source_sha256_policy"] = "Expected SHA256 supplied by controller from trusted source manifest; full current file hashed before all-frame RGB comparison."
    receipt["outside_mask_policy"] = "No strict outside-mask pixel equality gate; original LaMa includes a 5 x 5 Gaussian mask blend."
    if receipt_path.exists():
        prior = read_json(receipt_path)
        history = receipt_path.parent / (receipt_path.stem + "_history")
        history.mkdir(exist_ok=True)
        stamp = utc_now().replace(":", "-")
        archive = history / (stamp + ".json")
        write_json(archive, prior)
        receipt["previous_receipt"] = str(archive)
        receipt["previous_status"] = prior.get("status")
    write_json(receipt_path, receipt)
    print(json.dumps(dict(episode=episode, status=receipt["status"], expected_frames=arguments.expected_frames,
                          exact_original_rgb_frames=receipt["exact_original_rgb_frames"], issues=receipt["issues"],
                          receipt=str(receipt_path), contact_sheet=receipt.get("contact_sheet")), indent=2))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
