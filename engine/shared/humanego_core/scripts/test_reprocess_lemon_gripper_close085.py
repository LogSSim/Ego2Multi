import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

import reprocess_lemon_gripper_close085 as variant
from reprocess_lemon_gripper_close085 import comparison_review, threshold_states


class ThresholdStatesTests(unittest.TestCase):
    def test_review_exclusions_are_visible_and_cannot_override_completed_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'source', root / 'output'
            source.mkdir()
            (output / 'episodes/episode_good').mkdir(parents=True)
            variant.write(source / 'index.json', dict(episodes=[dict(episode='episode_good'), dict(episode='episode_bad')]))
            variant.write(output / 'review_exclusions.json', dict(episodes={
                'episode_good': dict(status='needs_phase_review', reason='stale issue'),
                'episode_bad': dict(status='source_version_mismatch', reason='source identity changed')}))
            variant.write(output / 'episodes/episode_good/episode.json', dict(threshold_comparison=dict(
                close_delay_s=None, close_delay_frames=None, old_edges=[],
                new_edges=[dict(row=4, state=1), dict(row=12, state=0)])))
            with patch.object(variant, 'SOURCE_VIEWER', source):
                variant.publish_index(output, [dict(episode='episode_good', status='complete',
                    viewer='episodes/episode_good/viewer.html')])
            result = json.loads((output / 'index.json').read_text())
            self.assertEqual(result['ready'], 1)
            self.assertEqual(result['episodes'][0]['status'], 'complete')
            self.assertEqual(result['episodes'][1]['status'], 'source_version_mismatch')
            self.assertEqual(result['episodes'][1]['error'], 'source identity changed')

    def test_recovered_cycle_has_no_invented_old_event_delay(self):
        review = comparison_review(dict(close_delay_s=None, close_delay_frames=None,
            old_edges=[], new_edges=[dict(row=44, state=1), dict(row=103, state=0)]))
        self.assertEqual(review['severity'], 'review')
        self.assertEqual(review['frames'], [44, 103])
        self.assertIn('没有可比的完整周期', review['notes'][0])

    def test_existing_comparable_cycle_keeps_measured_delay(self):
        review = comparison_review(dict(close_delay_s=.267, close_delay_frames=4,
            old_edges=[dict(row=35, state=1)], new_edges=[dict(row=39, state=1)]))
        self.assertEqual(review['frames'], [35, 39])
        self.assertEqual(review['severity'], 'info')
        self.assertIn('0.267秒', review['notes'][0])

    def test_hysteresis_rejects_shallow_pinch_and_keeps_closed_in_band(self):
        ratio = np.r_[np.full(10,1.1),np.full(10,.9),np.full(10,.8),np.full(10,.9),np.full(10,1.1)]
        result = threshold_states(ratio, ratio*.08, np.full(50,.08), np.ones(50,bool))
        np.testing.assert_array_equal(result["grasp_state_raw"], np.r_[np.zeros(20),np.ones(20),np.zeros(10)])
        np.testing.assert_array_equal(result["grasp_state"], result["grasp_state_raw"])

    def test_090_closes_earlier_while_reopen_stays_at_one(self):
        ratio = np.repeat([1.1, .9, .89, .84, .95, 1.0], 10)
        args = (ratio, ratio*.08, np.full(60, .08), np.ones(60, bool))
        old, new = threshold_states(*args), threshold_states(*args, close=.90)
        np.testing.assert_array_equal(new['grasp_state'], np.r_[np.zeros(20), np.ones(30), np.zeros(10)])
        self.assertEqual(np.flatnonzero(old['grasp_state'] == 1)[0], 30)
        review = comparison_review(dict(close_delay_s=-.667, close_delay_frames=-10,
            old_threshold=.85, close_threshold=.90,
            old_edges=[dict(row=30,state=1)], new_edges=[dict(row=20,state=1)]))
        self.assertIn('提前10帧', review['notes'][0])
        self.assertEqual(review['severity'], 'review')

    def test_invalid_gap_breaks_state_and_never_becomes_valid(self):
        ratio = np.r_[np.full(10,.8),np.nan,np.full(10,.9)]
        valid = np.ones(21,bool)
        valid[10] = False
        result = threshold_states(ratio,ratio*.08,np.full(21,.08),valid)
        self.assertEqual(result["grasp_state"][10],-1)
        np.testing.assert_array_equal(result["grasp_state_raw"][11:],0)
        self.assertFalse(result["grasp_valid"][10])

    def test_small_palm_uses_scaled_physical_fallback(self):
        distance = np.r_[np.full(10,.1),np.full(10,.08),np.full(10,.1),np.full(10,.11)]
        result = threshold_states(np.full(40,np.nan),distance,np.zeros(40),np.ones(40,bool))
        np.testing.assert_array_equal(result["grasp_state_raw"],np.r_[np.zeros(10),np.ones(20),np.zeros(10)])


if __name__ == "__main__":
    unittest.main()
