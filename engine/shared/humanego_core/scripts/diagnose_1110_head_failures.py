#!/usr/bin/env python3
"""Run a bounded read-only diagnostic for existing failed removal receipts."""
from pathlib import Path
import argparse
import json

from audit_1110_head_removal import cv2, digest, h5py, np, read_json, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, type=Path)
    arguments = parser.parse_args()
    task = arguments.task.resolve()
    aggregate = read_json(task / "head_removal_qa.json")
    results = []
    for receipt in aggregate["receipts"]:
        if receipt["status"] == "passed":
            continue
        source = Path(receipt["source"])
        product = Path(receipt["product"])
        result = dict(episode=receipt["episode"], initial_issues=receipt["issues"],
                      started_utc=utc_now(), policy="Two complete source rehashes and at most three rereads per flagged frame; original receipt remains failed.",
                      source_hashes=[digest(source), digest(source)], manifest_sha256=receipt["manifest_sha256"], frame_diagnostics=[])
        result["source_hashes_match_manifest"] = [value == receipt["manifest_sha256"] for value in result["source_hashes"]]
        if all(result["source_hashes_match_manifest"]):
            for frame_index in sorted({issue["frame"] for issue in receipt["issues"] if "frame" in issue}):
                attempts = []
                for attempt in range(3):
                    frame_path = product / "frames" / f"{frame_index:06d}"
                    original = cv2.imread(str(frame_path / "rgb_original.png"))
                    mask = cv2.imread(str(frame_path / "mask_arm.png"), cv2.IMREAD_GRAYSCALE)
                    dilated = cv2.imread(str(frame_path / "mask_arm_dilated.png"), cv2.IMREAD_GRAYSCALE)
                    with h5py.File(source, "r") as store:
                        source_rgb = np.asarray(store["data/head_left_rgb"][frame_index])
                    mismatch = original[..., ::-1] != source_rgb
                    coordinates = np.argwhere(mismatch)
                    attempts.append(dict(attempt=attempt + 1, different_channel_values=int(mismatch.sum()),
                                         mismatch_coordinates_first20=coordinates[:20].tolist(),
                                         png_sha256=digest(frame_path / "rgb_original.png"),
                                         mask_sha256=digest(frame_path / "mask_arm.png"),
                                         dilated_sha256=digest(frame_path / "mask_arm_dilated.png"),
                                         mask_values=np.unique(mask).tolist(), dilated_values=np.unique(dilated).tolist(),
                                         mask_area=float(np.count_nonzero(mask) / mask.size),
                                         dilated_area=float(np.count_nonzero(dilated) / dilated.size),
                                         dilation_matches=bool(np.array_equal(cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2), dilated))))
                result["frame_diagnostics"].append(dict(frame=frame_index, attempts=attempts))
        result["finished_utc"] = utc_now()
        results.append(result)
        write_json(task / "head_removal_qa_diagnostics.json", dict(results=results, generated_utc=utc_now()))
        print(json.dumps(dict(episode=result["episode"], hash_matches=result["source_hashes_match_manifest"],
                              frames=[dict(frame=entry["frame"], mismatches=[attempt["different_channel_values"] for attempt in entry["attempts"]]) for entry in result["frame_diagnostics"]])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
