"""Behavioral tests for the new pick-only / closure-window candidates."""
import unittest
import numpy as np

from skill_marker_gripper_review import pick_only, stabilize_close


def fixture():
    n=30; t=np.arange(n)/15.; c=12
    xyz=np.c_[np.linspace(.4,.1,n),np.linspace(.1,.2,n),np.full(n,.05)]
    xyz[3:7,0]=[.33,.31,.35,.29]
    state=np.r_[np.zeros(c),np.ones(14),np.zeros(4)].astype(np.int8)
    pose=np.repeat(np.eye(4)[None],n,axis=0); pose[:,:3,3]=xyz
    return dict(T_marker_grasp=pose,position_marker_m=xyz.copy(),
        action=np.c_[xyz,pose[:,:3,:2].reshape(n,6),state],time_s=t,
        frame_index=np.arange(n),grasp_state=state,grasp_valid=np.ones(n,bool),
        pose_valid=np.ones(n,bool),action_valid=np.ones(n,bool),metadata_json=np.asarray('{}'))


class ReviewTests(unittest.TestCase):
    def test_pick_only_cannot_touch_closed_transport_or_grasp_rotation(self):
        d=fixture(); target={'pick':dict(position_marker_m=[0,0,0],scatter_max_m=.001)}
        x,r=pick_only(d,target,.005)
        self.assertGreater(r['changed_frames'],0)
        np.testing.assert_array_equal(x['action'][12:],d['action'][12:])
        np.testing.assert_array_equal(x['action'][:,3:],d['action'][:,3:])
        np.testing.assert_array_equal(x['time_s'],d['time_s'])

    def test_larger_tolerance_keeps_small_backtrack(self):
        d=fixture(); d['position_marker_m'][:12]=np.c_[np.array([.4,.38,.36,.34,.342,.32,.3,.28,.26,.24,.22,.2]),np.zeros((12,2))]
        d['T_marker_grasp'][:,:3,3]=d['position_marker_m'];d['action'][:,:3]=d['position_marker_m']
        target={'pick':dict(position_marker_m=[0,0,0],scatter_max_m=.001)}
        x,r=pick_only(d,target,.005)
        self.assertEqual(r['changed_frames'],0)
        np.testing.assert_array_equal(x['position_marker_m'],d['position_marker_m'])

    def test_hold_eliminates_close_step_and_returns_to_moving_trajectory(self):
        d=fixture();x,r=stabilize_close(d,max_change_m=.1)
        self.assertEqual(r['status'],'passed')
        np.testing.assert_array_equal(x['position_marker_m'][12],d['position_marker_m'][11])
        np.testing.assert_array_equal(x['action'][r['rejoin_row']:],d['action'][r['rejoin_row']:])
        np.testing.assert_array_equal(x['action'][:,3:],d['action'][:,3:])
        self.assertGreater(np.linalg.norm(x['position_marker_m'][24]-x['position_marker_m'][12]),.01)

    def test_invalid_and_short_closed_window_are_not_filled(self):
        for cause in ('invalid','gap','reopen'):
            d=fixture()
            if cause=='invalid': d['action_valid'][14]=False
            if cause=='gap': d['time_s'][14:]+=.3
            if cause=='reopen': d['grasp_state'][15:]=0
            x,r=stabilize_close(d,max_change_m=.1)
            self.assertEqual(r['status'],'skipped')
            np.testing.assert_array_equal(x['action'],d['action'])


if __name__=='__main__': unittest.main()
