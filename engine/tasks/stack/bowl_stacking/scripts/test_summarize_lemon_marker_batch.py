"""Partial and pending capture reports retain their unknown values."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import summarize_lemon_marker_batch as summary


class SummaryTests(unittest.TestCase):
    def test_partial_and_missing_episode(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            processed = root / 'processed'
            source = root / 'source.json'
            source.write_text(json.dumps(dict(episodes={'episode_done': {}, 'episode_pending': {}})))
            ready = root / 'ready.json'
            ready.write_text(json.dumps(dict(episodes={'episode_done': dict(status='passed')})))
            episode = processed / 'episodes/episode_done'
            for path, value in {
                'baseline/report.json': dict(verification=dict(frames=3, valid_actions=2, position_repairs=0, rotation_repairs=1),
                                            metadata=dict(phase_selection=dict(close_frame_index=10, reopen_frame_index=20)),
                                            review_frames=[9], unresolved_pose_frames=[9]),
                'target_variants/early_reference/optimized/optimization_report.json': dict(status='partial_with_infeasible_or_rejected_blocks', max_position_change_mm=2.,
                            blocks=[dict(accepted=False, phase='approach', status='infeasible_bounds_or_fixed_endpoints')]),
                'receipts/comparison_early_reference.json': dict(status='passed'),
                'receipts/optimized_early_reference.json': dict(status='passed'),
                'receipts/hand.json': dict(status='passed'),
                'receipts/baseline.json': dict(status='passed'),
            }.items():
                destination = episode / path
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(json.dumps(value))
            fit = episode / 'hand/nn_v5/episodes/episode_done/nn_v5_stereo_fit.npz'
            fit.parent.mkdir(parents=True)
            support = np.zeros((3, 21), dtype=bool)
            support[1, 8] = True
            np.savez(fit, frame_index=[9, 10, 20], stereo_measurement_valid=support)
            report = summary.summarize(processed, source, ready, 'early_reference')
            self.assertEqual(report['counts']['optimization_partial'], 1)
            done, pending = report['episodes']
            self.assertEqual(done['position_repairs'], 0)
            self.assertFalse(done['stereo']['thumb_tip']['first_close_supported'])
            self.assertTrue(done['stereo']['index_tip']['first_close_supported'])
            self.assertIsNone(pending['valid_actions'])
            self.assertIsNone(pending['review_frames'])
            self.assertIsNone(pending['rejected_blocks'])
            summary.save_report(report, root / 'report')
            self.assertTrue((root / 'report/summary.csv').is_file())
            self.assertEqual(json.loads((root / 'report/summary.json').read_text())['counts']['total'], 2)


if __name__ == '__main__':
    unittest.main()
