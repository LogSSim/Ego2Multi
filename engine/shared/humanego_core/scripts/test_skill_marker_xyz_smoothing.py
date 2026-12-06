import unittest
import numpy as np
from test_skill_marker_gripper_review import fixture
from skill_marker_xyz_smoothing import smooth_xyz,valid_blocks


class SmoothingTests(unittest.TestCase):
    def test_reduces_lateral_jitter_with_bounded_displacement(self):
        d=fixture();n=len(d['time_s']);d['grasp_state'][:]=0;d['action'][:,-1]=0
        d['position_marker_m'][:]=np.c_[np.arange(n)*.002,(-1.)**np.arange(n)*.018,np.ones(n)*.1]
        d['action'][:,:3]=d['position_marker_m'];d['T_marker_grasp'][:,:3,3]=d['position_marker_m']
        a,ra=smooth_xyz(d,.01);b,rb=smooth_xyz(d,.02)
        for out,bound in [(a,.01),(b,.02)]:
            self.assertLessEqual(np.linalg.norm(out['position_marker_m']-d['position_marker_m'],axis=1).max(),bound+1e-12)
            np.testing.assert_array_equal(out['action'][:,3:],d['action'][:,3:])
        self.assertGreater(ra['capped_frames'],0)
        self.assertLess(rb['motion_after']['acceleration_m_s2']['p95'],ra['motion_after']['acceleration_m_s2']['p95'])

    def test_gaps_and_event_boundaries_are_anchors_and_do_not_leak(self):
        d=fixture();d['action_valid'][5]=False;d['time_s'][20:]+=.3
        a,report=smooth_xyz(d,.02)
        anchors=report['endpoint_anchor_rows']
        np.testing.assert_array_equal(a['position_marker_m'][anchors],d['position_marker_m'][anchors])
        np.testing.assert_array_equal(a['action'][5],d['action'][5])
        altered={k:v.copy() for k,v in d.items()};altered['position_marker_m'][12:]+=[2,0,0]
        b,_=smooth_xyz(altered,.02)
        np.testing.assert_array_equal(a['position_marker_m'][:12],b['position_marker_m'][:12])
        for field in ['time_s','frame_index','action_valid','pose_valid','grasp_valid','grasp_state']:
            np.testing.assert_array_equal(a[field],d[field])

    def test_timestamp_and_frame_id_breaks_cannot_be_smoothed_across(self):
        d=fixture();d['frame_index'][7:]+=2
        blocks=valid_blocks(d)
        self.assertFalse(any(6 in b and 7 in b for b in blocks))
        d['time_s'][8]=d['time_s'][7]
        with self.assertRaises(ValueError):smooth_xyz(d,.01)


if __name__=='__main__':unittest.main()
