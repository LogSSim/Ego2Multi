import json
import unittest

import numpy as np

from process_pickplace_optimization import phase_metrics


class PickPlacePhaseMetricsTests(unittest.TestCase):
    def metrics(self, values, times=None, **kwargs):
        position = np.c_[values, np.zeros((len(values), 2))]
        clock = np.arange(len(values)) / 15 if times is None else times
        return phase_metrics(position, clock, np.zeros(3), np.ones(len(values), bool), **kwargs)

    def test_single_frame_has_no_derivatives(self):
        report = self.metrics([.2])
        self.assertEqual(report['start_distance_mm'], 200.)
        self.assertEqual(report['end_distance_mm'], 200.)
        self.assertEqual(report['compared_pairs'], 0)
        self.assertEqual(report['increasing_pairs'], 0)
        self.assertIsNone(report['max_step_mm'])
        self.assertIsNone(report['acceleration_rms_m_s2'])
        json.dumps(report, allow_nan=False)

    def test_missing_and_invalid_positions_are_not_bridged(self):
        report = self.metrics([.4, .3, np.nan, .9, .1, .05],
                              pose_valid=np.array([1, 1, 1, 0, 1, 1], bool))
        self.assertEqual(report['valid_frames'], 4)
        self.assertEqual(report['excluded_selected_frames'], 2)
        self.assertEqual(report['continuous_blocks'], 2)
        self.assertEqual(report['compared_pairs'], 2)
        self.assertEqual(report['increasing_pairs'], 0)
        self.assertAlmostEqual(report['max_step_mm'], 100.)
        self.assertIsNone(report['acceleration_rms_m_s2'])
        json.dumps(report, allow_nan=False)

    def test_time_and_frame_gaps_are_not_bridged(self):
        for kwargs in [dict(times=[0, .05, .6, .65]), dict(frame_index=np.array([0, 1, 4, 5]))]:
            with self.subTest(kwargs=kwargs):
                report = self.metrics([.3, .2, .8, .7], **kwargs)
                self.assertEqual(report['continuous_blocks'], 2)
                self.assertEqual(report['compared_pairs'], 2)
                self.assertEqual(report['increasing_pairs'], 0)
                self.assertIsNone(report['acceleration_rms_m_s2'])

    def test_acceleration_uses_only_continuous_triplets(self):
        report = self.metrics([.4, .3, .2, .9, .8, .7], times=[0, .05, .1, .6, .65, .7])
        self.assertEqual(report['acceleration_samples'], 2)
        self.assertEqual(report['compared_pairs'], 4)
        self.assertAlmostEqual(report['acceleration_rms_m_s2'], 0., places=10)

    def test_empty_phase_produces_json_safe_unavailable_metrics(self):
        report = phase_metrics(np.zeros((2, 3)), np.arange(2) / 15, np.zeros(3), np.zeros(2, bool))
        self.assertEqual(report['valid_frames'], 0)
        self.assertEqual(report['continuous_blocks'], 0)
        self.assertIsNone(report['start_distance_mm'])
        self.assertIsNone(report['end_distance_mm'])
        self.assertIsNone(report['max_step_mm'])
        self.assertIsNone(report['acceleration_rms_m_s2'])
        json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
