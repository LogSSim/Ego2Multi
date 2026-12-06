"""Use the verified Lemon sensor and execution refinements with the new policy."""

from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path("/opt/ego2multi/workspace/others/humanego/lemon_occlusion_optimized_20261203")
sys.path.append(str(ROOT / "scripts"))

import setting2_lemon_aligned as aligned
from eval_lemon_occlusion_optimized import optimized_observer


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
        base = robust_approach_trial(original_factory(profile, wait_release))
        return robust_placement_trial(base, allow_side=args.view == "dual")

    observer = optimized_observer(aligned.observe_aligned, estimate_ring,
                                  priority_sensors.lemon_view, priority_sensors.pick,
                                  radius, True)
    with patch.object(aligned, "observe_aligned", observer):
        with patch.object(adapter, "native_early_trial", build_trial):
            aligned.run(args)

    path = args.out
    receipt_file = path / "receipt.json"
    receipt = aligned.paired.read_json(receipt_file)
    rows = aligned.paired.read_json(path / "trials.json")
    observations = [o for row in rows for o in row["observations"]]
    if args.view == "single":
        if any(len(o["ring_detector"]) != 1 or 1 in o["source_ids"] for o in observations):
            raise ValueError("Single view accessed side data")
    files = [Path(__file__), Path(sys.modules["eval_lemon_occlusion_optimized"].__file__), *[Path(sys.modules[n].__file__) for n in
                              ("lemon_ring_robust", "lemon_approach_robust_v2",
                               "lemon_place_robust", "lemon_place_robust_v2")]]
    receipt.update(execution="native_ring_track_release", component_sha256={p.name:aligned.paired.sha256(p) for p in files},
                   sensor_update="observed_partial_ring_arc_and_static_track",
                   enables=dict(approach=True, placement=True, overlap_switch=True),
                   ring_radius_prior_m=radius,
                   ring_with_cache=sum(o["cached_ring_used"] for o in observations),
                   ring_partial_arc_observations=sum("partial_arc" in o["ring_detector"] for o in observations),
                   right_fruit_selected_for_mask_overlap=sum(o["selected_right_for_mask_overlap"] for o in observations))
    aligned.paired.write_json(receipt_file, receipt)
