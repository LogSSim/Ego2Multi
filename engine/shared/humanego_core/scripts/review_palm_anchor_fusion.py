#!/usr/bin/env python3
"""Save manual RGB/depth observations and provenance for reviewed examples.

Observations were read from the saved identical RGB/depth crops, not generated
by an automatic surface classifier. Re-running preserves that manual scope.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "new_data/palm_anchor_fusion"
NOTES = {
    (1, 47): "Wrist/index MCP candidates are on visible hand skin. Middle MCP is at the upper hand contour with missing depth. Ring/pinky patches are near the contour. Finite skin samples imply inconsistent model-relative translations; only two candidates survive and output stays missing.",
    (1, 49): "Index/middle/ring/pinky MCP candidates are on the visible hand. Middle MCP is next to a depth-hole boundary with 28/49 valid pixels. Wrist/thumb skin samples are rejected for incompatible model-relative translations. Surface identity alone does not explain the rejection.",
    (1, 91): "All six patches are on visible dorsal hand/wrist skin. Wrist/index/middle/ring survive; thumb/pinky skin samples fail translation consistency. Depth sampling avoids the table in the open inter-finger gap in this example.",
    (2, 71): "Index/middle/ring MCP candidates are on visible skin. Middle MCP is beside the upper hand contour with 28/49 finite pixels; retained finite support is in the hand-colored depth region. Wrist/thumb/pinky skin samples fail model-relative translation consistency.",
    (2, 78): "Index/middle/ring MCPs lie on visible hand skin near the dorsal contour/depth-hole boundary. The depth silhouette is incomplete. Wrist/thumb/pinky skin samples fail translation consistency. This three-anchor result has limited support.",
    (2, 93): "Index/middle/ring retained points are on the dorsal hand. Wrist/thumb/pinky patches are on skin too. The large baseline difference reflects different retained model-relative translations; it does not establish either midpoint as a true TCP.",
    (2, 117): "All six patches lie on visible dorsal hand/wrist skin. Wrist/index/middle/ring survive; thumb/pinky skin samples fail model-relative translation consistency. This open-hand example avoids sampling the grasp-gap background.",
    (3, 76): "The sole surviving index MCP is on visible hand skin. Middle MCP is at the upper contour with missing depth. Other hand/wrist depth samples are finite but imply inconsistent rigid translations. The output correctly remains NaN; sensor depth loss alone does not explain this failure.",
    (3, 81): "The surviving index MCP lies on visible hand skin. Middle MCP at the upper contour has only 8/49 finite depth pixels. Finite wrist/thumb/ring/pinky hand samples fail global translation consistency. One candidate cannot produce a result.",
    (3, 82): "Index/middle/ring candidates lie on visible hand skin. Middle MCP is next to a depth-hole boundary with 31/49 finite pixels. Wrist/thumb/pinky skin samples fail translation consistency. Position resumes after the invalid block, but no true TCP depth is available.",
    (3, 133): "All six patches lie inside visible dorsal hand/wrist skin. Wrist/index/middle/ring survive; thumb/pinky skin samples fail translation consistency. The open inter-finger plate/table background is not sampled in this example.",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    cases = json.loads((ROOT / "preview/cases.json").read_text())
    reports, blocks = [], []
    for case in cases:
        key = (case["episode_number"], case["frame_index"])
        if key not in NOTES:
            continue  # Never manufacture an observation for an unseen image.
        path = ROOT / case["episode"] / "palm_anchor_fusion.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        i = case["row_index"]
        image = ROOT / "preview" / case["depth_detail"]
        reports.append(dict(episode=case["episode"], episode_number=key[0], frame_index=key[1],
            selection=case["selection"], source_output_sha256=sha(path),
            image=f"preview/{case['depth_detail']}", image_sha256=sha(image), has_3d_ground_truth=False,
            review_scope="Visible surface identity inspected at six patches; no anatomical depth/contact annotation",
            observation=NOTES[key], common_background_inliers_observed=False,
            entire_episode_surface_identity_certified=False,
            position_valid=bool(data["multi_valid"][i]), status=str(data["multi_status"][i]),
            baseline_xyz_m=data["baseline_xyz_m"][i], multi_xyz_m=data["multi_xyz_m"][i],
            raw_difference_from_baseline_mm=np.linalg.norm(data["multi_xyz_m"][i] - data["baseline_xyz_m"][i]) * 1000,
            z_signed_difference_from_baseline_mm=(data["multi_xyz_m"][i, 2] - data["baseline_xyz_m"][i, 2]) * 1000,
            local_depth_valid_count=int(data["anchor_depth_valid"][i].sum()), inlier_count=int(data["anchor_inlier"][i].sum()),
            fit_support_score=data["quality_confidence"][i],
            anchors=[dict(name=str(data["anchor_names"][j]), uv_px=data["anchor_uv_px"][i, j],
                depth_m=data["anchor_depth_m"][i, j], local_valid=bool(data["anchor_depth_valid"][i, j]),
                patch_count=int(data["anchor_count"][i, j]), inlier=bool(data["anchor_inlier"][i, j]),
                residual_mm=data["anchor_residual_m"][i, j] * 1000, status=str(data["anchor_status"][i, j])) for j in range(6)]))
    assert len(reports) == len(NOTES) == 11
    for path in sorted(ROOT.glob("episode_*/palm_anchor_fusion.npz")):
        with np.load(path, allow_pickle=False) as data:
            bad = ~data["multi_valid"]
            ids = np.flatnonzero(bad)
            if not len(ids):
                continue
            for group in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
                before, after = int(group[0]) - 1, int(group[-1]) + 1
                blocks.append(dict(episode=path.parent.name, start_frame=int(data["frame_index"][group[0]]),
                    end_frame=int(data["frame_index"][group[-1]]), frames=len(group),
                    start_time_s=float(data["time_s"][group[0]]), end_time_s=float(data["time_s"][group[-1]]),
                    invalid_timestamp_span_s=float(data["time_s"][group[-1]] - data["time_s"][group[0]]),
                    interval_between_surrounding_valid_frames_s=float(data["time_s"][after] - data["time_s"][before]) if before >= 0 and after < len(bad) else None,
                    statuses={str(s): int(np.sum(data["multi_status"][group] == s)) for s in np.unique(data["multi_status"][group])},
                    minimum_local_depth_valid_count=int(data["anchor_depth_valid"][group].sum(1).min()),
                    maximum_local_depth_valid_count=int(data["anchor_depth_valid"][group].sum(1).max()),
                    interpretation="Grasp/closed-hand phase by reviewed RGB examples, not measured contact. Locally finite hand depth can be incompatible with a translation-only WiLoR skeleton; gaps stay missing."))
    report = dict(schema_version=1, experiment="six-palm-anchor robust translation of WiLoR geometry",
        has_3d_ground_truth=False, reviewed_frames=len(reports),
        review_method="Manual review of identical RGB/depth crops with six anchor patches and sampling/inlier status. Cases cover validity, outliers, maximal method disagreement, open/closed RGB representatives.",
        conclusion="Selected open-hand examples sample visible hand/wrist and avoid the inter-finger background. No coherent background inlier group is evident among the 11 reviewed frames. This limited review does not certify all 362 frames or establish anatomical joint/TCP accuracy.",
        remaining_limitations=["WiLoR internal joint centers and ZED visible surfaces differ by hand thickness; no compensation.",
            "WiLoR scale, articulation and relative shape stay unchanged; translation cannot repair these errors.",
            "No segmentation, calibrated confidence, contact annotation, robot base/TCP calibration or 3D ground truth.",
            "Coverage depends on the consistency threshold: 2 cm accepts 83/362, 3 cm 350/362, 4 cm 362/362. This is diagnostic, not accuracy evidence.",
            "Grasp-phase invalid intervals stay missing; XYZ smoothing does not fill them or create a complete replay sequence."],
        invalid_blocks=blocks, frames=reports)
    (ROOT / "depth_surface_review.json").write_text(json.dumps(plain(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(plain(dict(reviewed_frames=len(reports), invalid_blocks=blocks)), indent=2))


if __name__ == "__main__":
    main()
