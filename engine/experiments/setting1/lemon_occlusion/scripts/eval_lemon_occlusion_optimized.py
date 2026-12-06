"""Lemon Setting 1 with shared RGB-D ring tracking and native execution refinements."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path("/opt/ego2multi/workspace/others/humanego/lemon_occlusion_optimized_20261203")
ALIGNED = ROOT.parent / "setting1_aligned_20261203/lemon"
sys.path.append(str(ALIGNED / "scripts"))

import eval_lemon_setting1_aligned as aligned


def behind_patch(pose, radii, camera, intrinsics, patch_xyxy):
    import numpy as np

    axes = np.vstack([np.eye(3), -np.eye(3)]) * radii
    ellipsoid = axes @ pose[:3, :3].T + pose[:3, 3]
    camera_points = (ellipsoid - camera[:3, 3]) @ camera[:3, :3]
    if np.min(camera_points[:, 2]) <= .05:
        return False
    uv = camera_points @ intrinsics.T
    uv = uv[:, :2] / uv[:, 2, None]
    low, high = uv.min(axis=0), uv.max(axis=0)
    x0, y0, x1, y1 = patch_xyxy
    cover = np.maximum(0., np.minimum(high, [x1, y1]) - np.maximum(low, [x0, y0]))
    area = np.prod(high - low)
    return area > 1. and np.prod(cover) / area >= .15


def optimized_observer(original, detector, view_estimate, pick_estimates, radius, front_bias):
    import numpy as np
    from camera_rig import screen_patch
    from replay_dataset import SIZE
    import priority_sensors

    def observe(env, trial, mean, std, offset, use_right):
        camera_priors = getattr(trial, "lemon_ring_view_priors", {})
        views = []
        ring_debug = []
        fruit_source_changed = False
        cached_ring_used = False

        def view(rgb, depth, cam, intrinsic, radii, prior=None):
            index = len(views)
            views.append((cam, intrinsic))
            legacy, fruit = view_estimate(rgb, depth, cam, intrinsic, radii, prior)
            detected_ring = detector(rgb, depth, cam, intrinsic, radius, prior_xy=camera_priors.get(index))
            origin = "partial_arc" if detected_ring is not None else "missing"
            if detected_ring is None and legacy is not None:
                previous = camera_priors.get(index)
                if previous is not None and np.linalg.norm(legacy[:2, 3] - previous) <= .025:
                    detected_ring, origin = legacy, "cached_fit_confirmed"
            if detected_ring is not None:
                candidate = detected_ring[:2, 3]
                previous = camera_priors.get(index)
                if previous is None or np.linalg.norm(candidate - previous) <= .040:
                    camera_priors[index] = candidate.copy()
                else:
                    detected_ring = None
                    origin = "rejected_center_shift"
            ring_debug.append(origin)
            return detected_ring, fruit

        def pick(front, side):
            nonlocal fruit_source_changed, cached_ring_used
            chosen, valid, source, seen = pick_estimates(front, side)
            chosen = list(chosen)
            if (use_right and front_bias and env.screen and front[1] is not None and side[1] is not None):
                cam, intrinsic = views[0]
                box, _ = screen_patch(env.screen, cam, intrinsic, SIZE[::-1])
                if behind_patch(front[1], env.radii, cam, intrinsic, box):
                    chosen[1], source[1] = side[1], 1
                    fruit_source_changed = True

            previous = getattr(trial, "lemon_ring_anchor", None)
            ring_for_execution = None
            ring_source = None
            if valid[0]:
                ring = chosen[0]
                if previous is None or np.linalg.norm(previous[:2, 3] - ring[:2, 3]) <= .045:
                    anchor = ring.copy() if previous is None else previous.copy()
                    anchor[:2, 3] = ring[:2, 3] if previous is None else .75 * previous[:2, 3] + .25 * ring[:2, 3]
                    trial.lemon_ring_anchor = anchor
                    chosen[0], ring_for_execution = anchor, anchor
                    ring_source = "front" if source[0] == 0 else "right"
                else:
                    chosen[0], source[0] = previous, 2
                    cached_ring_used = True
            elif previous is not None:
                chosen[0], source[0], valid[0] = previous, 2, True
                cached_ring_used = True
            if hasattr(trial, "observe_placement"):
                trial.observe_placement(env, ring_for_execution, chosen[1] if valid[1] else None,
                                        ring_source=ring_source,
                                        fruit_source=int(source[1]) if valid[1] else None)
            return chosen, valid, source, seen

        with patch.multiple(priority_sensors, lemon_view=view, pick=pick):
            result = original(env, trial, mean, std, offset, use_right)
        trial.lemon_ring_view_priors = camera_priors
        trial.obs_log[-1].update(ring_detector=ring_debug, cached_ring_used=cached_ring_used,
                                 selected_right_for_mask_overlap=fruit_source_changed)
        return result

    return observe


def run(args):
    import numpy as np
    import eval_lemon_canonical_transfer as adapter
    import priority_sensors

    from lemon_ring_robust import estimate_ring
    from lemon_approach_robust_v2 import robust_approach_trial
    from lemon_place_robust_v2 import robust_placement_trial

    original_factory = adapter.native_early_trial
    fixture = aligned.paired.BENCHMARK / "scene" / "reconstruction.json"
    template = np.asarray(aligned.paired.read_json(fixture)["ring"]["centerline_m"])[:, :2]
    # Nominal radius is computed from the centered shape and carries no target location.
    radius = float(np.median(np.linalg.norm(template - template.mean(axis=0), axis=1)))

    def build_trial(profile, wait_release):
        base = original_factory(profile, wait_release)
        if not args.no_approach:
            base = robust_approach_trial(base)
        if not args.no_place:
            base = robust_placement_trial(base, allow_side=args.view == "dual")
        return base

    observer = optimized_observer(aligned.observe_aligned, estimate_ring,
                                  priority_sensors.lemon_view, priority_sensors.pick,
                                  radius, not args.no_overlap_switch)
    job_root = ROOT / args.label if args.label else ROOT
    with patch.multiple(aligned, ROOT=job_root, observe_aligned=observer):
        with patch.object(adapter, "native_early_trial", build_trial):
            aligned.run(args)

    path = job_root / ("smoke" if args.smoke else "raw") / args.robot / args.condition / args.view / f"{args.first:03}-{args.stop:03}"
    receipt_file = path / "receipt.json"
    receipt = aligned.paired.read_json(receipt_file)
    rows = aligned.paired.read_json(path / "trials.json")
    observations = [o for row in rows for o in row["observations"]]
    if args.view == "single":
        if any(len(o["ring_detector"]) != 1 or 1 in o["source_ids"] for o in observations):
            raise ValueError("Single view accessed side data")
    files = [Path(__file__), *[Path(sys.modules[n].__file__) for n in
                              ("lemon_ring_robust", "lemon_approach_robust_v2",
                               "lemon_place_robust", "lemon_place_robust_v2")]]
    receipt.update(execution="native_ring_track_release", component_sha256={p.name:aligned.paired.sha256(p) for p in files},
                   sensor_update="observed_partial_ring_arc_and_static_track",
                   enables=dict(approach=not args.no_approach, placement=not args.no_place,
                                overlap_switch=not args.no_overlap_switch),
                   ring_radius_prior_m=radius,
                   ring_with_cache=sum(o["cached_ring_used"] for o in observations),
                   ring_partial_arc_observations=sum("partial_arc" in o["ring_detector"] for o in observations),
                   right_fruit_selected_for_mask_overlap=sum(o["selected_right_for_mask_overlap"] for o in observations))
    aligned.paired.write_json(receipt_file, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", required=True, choices=aligned.ARMS)
    parser.add_argument("--view", required=True, choices=aligned.CAMERAS)
    parser.add_argument("--condition", required=True, choices=aligned.CONDITIONS)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-approach", action="store_true")
    parser.add_argument("--no-place", action="store_true")
    parser.add_argument("--no-overlap-switch", action="store_true")
    parser.add_argument("--label")
    args = parser.parse_args()
    if args.label is not None and Path(args.label).name != args.label:
        parser.error("Expected a directory label")
    run(args)
