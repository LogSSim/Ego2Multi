"""Build a verified nn_v5 hand-skeleton source bundle without weights or data."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = """
check_grasp_nn_v5_batch check_nn_v5_stereo convert_wilor_to_robot_actions
estimate_hand_pose_sapiens2 estimate_hand_pose_wilor estimate_hand_pose_wilor_official
estimate_stereo_sapiens2 export_grasp_nn_v5_robot_batch export_nn_v1 export_nn_v5_robot
extract_oct22_n_v3_n_v4 extract_oct22_n_v5 fit_nn_v4_depth_kinematics
fit_nn_v5_stereo_kinematics fuse_external_hand_2d_depth fuse_wilor_zed_depth_actions
hand_selection make_continuous_gripper_trajectories package_oct22_n_v3_n_v4_replay
prepare_oct19_robot_trajectories process_grasp_nn_v5 run_nn_v5_stereo
""".split()
VENDORS = {
    "WiLoR": ("wilor", ["README.md", "license.txt", "requirements.txt",
                         "pretrained_models/model_config.yaml", "pretrained_models/dataset_config.yaml",
                         "mano_data/mano_mean_params.npz"]),
    "WiLoR-mini": ("wilor_mini", ["README.md", "requirements.txt", "setup.py"]),
    "sapiens2": ("sapiens", ["README.md", "LICENSE.md", "pyproject.toml"]),
}


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def git_output(directory, *arguments):
    return subprocess.check_output(["git", "-C", str(directory), *arguments], text=True).strip()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def portable_copy(path, payload):
    source = payload.decode("utf-8") if path.endswith(".py") else None
    original_python = None
    if path in ("scripts/process_grasp_nn_v5.py", "scripts/run_nn_v5_stereo.py"):
        prefix = "'fit':" if path.endswith("process_grasp_nn_v5.py") else "default="
        matches = re.findall(re.escape(prefix) + r"Path\('[^']+/bin/python'\)", source)
        if len(matches) != 1:
            raise ValueError("Cannot identify original fitting interpreter in " + path)
        original_python = matches[0]
    replacements = []
    if path == "scripts/process_grasp_nn_v5.py":
        replacements = [
            ("'wilor':ROOT/'preours/.egoforce_env/bin/python'", "'wilor':Path(os.environ.get('HUMANEGO_WILOR_PYTHON', str(ROOT/'preours/.egoforce_env/bin/python')))"),
            ("'sapiens':ROOT/'preours/.sapiens2_runtime/bin/python'", "'sapiens':Path(os.environ.get('HUMANEGO_SAPIENS_PYTHON', str(ROOT/'preours/.sapiens2_runtime/bin/python')))"),
            (original_python, "'fit':Path(os.environ.get('HUMANEGO_FIT_PYTHON', sys.executable))"),
        ]
    elif path == "scripts/run_nn_v5_stereo.py":
        replacements = [(original_python, "default=Path(sys.executable)")]
    elif path == "scripts/estimate_hand_pose_wilor_official.py":
        replacements = [
            ("import time\n", "import time\nfrom bundle_provenance import upstream_commit\n"),
            ('subprocess.check_output(\n            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()', 'upstream_commit("WiLoR")'),
        ]
    elif path == "scripts/estimate_hand_pose_sapiens2.py":
        replacements = [
            ("import time\n", "import time\nfrom bundle_provenance import upstream_commit\n"),
            ("subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'], text=True).strip()", 'upstream_commit("sapiens2")'),
        ]
    if not replacements:
        return payload, []
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"Portable replacement no longer matches exactly once: {path}: {old}")
        source = source.replace(old, new, 1)
    return source.encode("utf-8"), [old + " -> " + new for old, new in replacements]


def collect():
    files, records = {}, []

    def add(relative, destination=None):
        source = ROOT / relative
        target = destination or relative
        payload = source.read_bytes()
        packaged, patches = portable_copy(target, payload)
        if target in files:
            raise ValueError("Duplicate package member: " + target)
        files[target] = packaged
        records.append(dict(path=target, source_path=relative, source_sha256=checksum(payload),
                            sha256=checksum(packaged), bytes=len(packaged), packaging_changes=patches))

    for name in SCRIPTS:
        add(f"scripts/{name}.py")
    for name in ("__init__", "AriaHandsTypes", "WiLoRHands"):
        add(f"preprocess/{name}.py")
    for name in ("README.md", "DEPENDENCIES.md", "run_pipeline.py", "example_config.json"):
        add("packaging/nn_v5_skeleton/" + name, name)
    add("packaging/nn_v5_skeleton/bundle_provenance.py", "scripts/bundle_provenance.py")
    for name in ("README.md", "build_index.py", "serve.py", "start.py", "validate_assets.py", "viewer.html", "watch_assets.py"):
        add("visualize/grasp_nn_v5/" + name)
    add("visualize/nn_v5_stereo/build_index.py")
    add("LICENSE")
    add("our_data/20261023/nn_v5/README.md", "docs/reference/nn_v5_method.md")
    add("our_data/policy_data/README.md", "docs/reference/grasp_batch.md")
    add("preours/hand_benchmark/sapiens2_runtime.json", "docs/reference/sapiens2_runtime.json")
    add("preours/hand_benchmark/environment-lock.txt", "docs/reference/historical_environment.txt")
    add("our_data/20261023/nn_v5/hand_calibration.json", "examples/hand_calibration.original_operator.json")
    add("our_data/robot_act_20261014/conversion_report.json")
    upstreams = {}
    for name, (tree, extras) in VENDORS.items():
        vendor = ROOT / "preours/vendor" / name
        upstreams[name] = dict(commit=git_output(vendor, "rev-parse", "HEAD"),
                               tracked_changes=git_output(vendor, "status", "--porcelain", "--untracked-files=no"),
                               origin=git_output(vendor, "remote", "get-url", "origin"))
        for source in sorted((vendor / tree).rglob("*")):
            if not source.is_file() or "__pycache__" in source.parts:
                continue
            if source.is_symlink() or source.suffix.lower() not in {".py", ".json", ".yaml", ".yml", ".txt", ".md", ".cfg", ".pyi", ".sh"}:
                raise ValueError("Unexpected upstream runtime asset: " + str(source))
            add(source.relative_to(ROOT).as_posix())
        for extra in extras:
            add((vendor / extra).relative_to(ROOT).as_posix())
    provenance = dict(schema_version=1, project_commit=git_output(ROOT, "rev-parse", "HEAD"),
                      source_of_truth="Per-file hashes include current uncommitted local implementations.",
                      upstreams=upstreams, algorithm_changes=False,
                      packaging_changes="Only interpreter selection and archived upstream revision lookup.")
    files["source_provenance.json"] = json_bytes(provenance)
    assets = [
        ("preours/vendor/WiLoR/pretrained_models/wilor_final.ckpt", ["batch"], None),
        ("preours/vendor/WiLoR/pretrained_models/detector.pt", ["batch"], None),
        ("preours/vendor/WiLoR/mano_data/MANO_RIGHT.pkl", ["batch", "cached"], None),
        ("preours/hand_benchmark/models/sapiens2/sapiens2_1b_pose.safetensors", ["batch", "cached"],
         "2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f"),
    ]
    files["external_assets.json"] = json_bytes(dict(files=[dict(path=path, modes=modes, expected_sha256=expected)
                                                            for path, modes, expected in assets],
                                                  included=False, note="Obtain weights/MANO separately; preserve upstream terms."))
    for path in ("source_provenance.json", "external_assets.json"):
        records.append(dict(path=path, sha256=checksum(files[path]), bytes=len(files[path]), generated=True))
    files["package_manifest.json"] = json_bytes(dict(schema_version=1, files=sorted(records, key=lambda row: row["path"]),
                                                    excludes=["raw episodes", "model checkpoints", "MANO_RIGHT.pkl", "virtual environments", "git history", "generated previews", "ACT training", "RGB inpainting"]))
    for path, payload in files.items():
        if path.endswith(".py"):
            ast.parse(payload, filename=path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "exports")
    parser.add_argument("--name", default="humanego_nn_v5_skeleton_code_20261102")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("--name must be a single directory name")
    args.output_root.mkdir(parents=True, exist_ok=True)
    destination = args.output_root / args.name
    archive_path = args.output_root / (args.name + ".zip")
    receipt = archive_path.with_suffix(".zip.sha256")
    if any(path.exists() for path in (destination, archive_path, receipt)):
        raise FileExistsError("Choose a new --name; existing packages are never overwritten.")
    files = collect()
    with tempfile.TemporaryDirectory(prefix=".nn_v5_build_", dir=args.output_root) as temporary:
        staging = Path(temporary) / args.name
        for relative, payload in sorted(files.items()):
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        archive = Path(temporary) / archive_path.name
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
            for relative, payload in sorted(files.items()):
                info = zipfile.ZipInfo(args.name + "/" + relative, date_time=(2026, 11, 2, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                output.writestr(info, payload)
        with zipfile.ZipFile(archive) as check:
            if check.testzip() is not None:
                raise ValueError("ZIP CRC verification failed")
            for relative, payload in files.items():
                if check.read(args.name + "/" + relative) != payload:
                    raise ValueError("ZIP content mismatch: " + relative)
        archive_hash = checksum(archive.read_bytes())
        shutil.move(str(staging), destination)
        shutil.move(str(archive), archive_path)
        receipt.write_text(archive_hash + "  " + archive_path.name + "\n", encoding="utf-8")
    print(json.dumps(dict(directory=str(destination), archive=str(archive_path), files=len(files),
                          zip_bytes=archive_path.stat().st_size, sha256=archive_hash,
                          syntax="passed", archive_crc="passed", content_hashes="passed"), indent=2))


if __name__ == "__main__":
    main()
