"""Coordinate, trajectory and complete-intake invariants for skill-marker."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from skill_marker_geometry import consensus, primary_from_backup
from skill_marker_repair import optimize, repair_span_xyz
from run_skill_marker import verified_intake


def transform(rotation, translation):
    t=np.eye(4)
    t[:3,:3]=Rotation.from_euler('xyz',rotation).as_matrix()
    t[:3,3]=translation
    return t


class GeometryTests(unittest.TestCase):
    def test_backup_keeps_primary_origin_with_rotated_tags(self):
        primary_backup=transform([.2,-.3,1.1],[.4,-.1,.03])
        camera_primary=transform([2.6,.1,-.5],[.1,.2,1.2])
        camera_backup=camera_primary@primary_backup
        actual=primary_from_backup(camera_backup,primary_backup)
        np.testing.assert_allclose(actual,camera_primary,atol=1e-12)
        points=np.array([[.1,.2,.3,1],[0,0,0,1]])
        np.testing.assert_allclose(points@actual.T,points@camera_primary.T,atol=1e-12)

    def test_rigid_consensus_excludes_displaced_observation(self):
        expected=transform([.1,.2,.3],[.2,.3,1.])
        values=np.repeat(expected[None],10,axis=0)
        values[-1,:3,3]+=[.3,-.2,.1]
        actual,report=consensus(values,minimum=5)
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        self.assertEqual(report['inliers'],9)


class SpanTests(unittest.TestCase):
    def test_valley_and_spike_are_replaced_as_xyz_span(self):
        xyz=np.c_[np.array([30,29,27,32,26,25])*.01,np.zeros((6,2))]
        result,changed,bad,bridges=repair_span_xyz(xyz,np.arange(6)/15,np.zeros(3),np.ones(6,bool))
        np.testing.assert_allclose(result[:,0],[.30,.29,.28,.27,.26,.25])
        np.testing.assert_array_equal(np.flatnonzero(changed),[2,3])
        self.assertFalse(bad.any())
        self.assertEqual([(b['left'],b['right']) for b in bridges],[(1,4)])

    def test_endpoint_without_anchor_stays_observed_and_is_excluded(self):
        xyz=np.c_[np.array([30,29,27,32])*.01,np.zeros((4,2))]
        result,changed,bad,_=repair_span_xyz(xyz,np.arange(4)/15,np.zeros(3),np.ones(4,bool))
        np.testing.assert_array_equal(result,xyz)
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(np.flatnonzero(bad),[2,3])

    def test_invalid_frame_cannot_be_bridged(self):
        xyz=np.c_[np.array([30,29,27,32,26])*.01,np.zeros((5,2))]
        result,changed,_,bridges=repair_span_xyz(xyz,np.arange(5)/15,np.zeros(3),np.array([1,1,0,1,1],bool))
        np.testing.assert_array_equal(result,xyz)
        self.assertFalse(changed.any())
        self.assertEqual(bridges,[])

    def test_straight_xyz_bridge_must_also_be_radially_monotonic(self):
        # The only possible bridge crosses the target, then moves away again.
        xyz=np.array([[.3,0,0],[.1,0,0],[.32,0,0],[-.2,0,0]])
        result,changed,bad,_=repair_span_xyz(xyz,np.arange(4)/15,np.zeros(3),np.ones(4,bool),max_change_m=1.)
        np.testing.assert_array_equal(result,xyz)
        self.assertFalse(changed.any())
        self.assertTrue(bad.any())

    def test_optimization_preserves_rotations_grasp_time_and_release(self):
        n=10
        poses=np.repeat(np.eye(4)[None],n,axis=0)
        poses[:,:3,:3]=Rotation.from_rotvec(np.c_[np.zeros((n,2)),np.arange(n)*.03]).as_matrix()
        poses[:,0,3]=np.array([30,29,27,32,26,25,24,23,22,35])*.01
        states=np.array([0]*5+[1]*4+[0],np.int8)
        data=dict(T_marker_grasp=poses,position_marker_m=poses[:,:3,3],
                  action=np.c_[poses[:,:3,3],poses[:,:3,:2].reshape(n,6),states],
                  time_s=np.arange(n)/15,frame_index=np.arange(n),grasp_state=states,
                  grasp_valid=np.ones(n,bool),pose_valid=np.ones(n,bool),action_valid=np.ones(n,bool),
                  metadata_json=np.asarray('{}'))
        targets={k:dict(position_marker_m=[0,0,0],scatter_max_m=.001) for k in ('pick','place')}
        result,report=optimize(data,targets)
        self.assertEqual(report['changed_frames'],2)
        np.testing.assert_array_equal(result['T_marker_grasp'][:,:3,:3],poses[:,:3,:3])
        np.testing.assert_array_equal(result['T_marker_grasp'][9:],poses[9:])
        for key in ('time_s','frame_index','grasp_state','grasp_valid'):
            np.testing.assert_array_equal(result[key],data[key])


class IntakeTests(unittest.TestCase):
    def test_size_alone_never_opens_processing_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw=Path(tmp);(raw/'_transfer').mkdir()
            (raw/'_transfer/source_inventory.json').write_text(json.dumps(dict(files=[dict(path='episode_a/episode.hdf5',bytes=4)])))
            (raw/'episode_a').mkdir();(raw/'episode_a/episode.hdf5').write_bytes(b'data')
            with self.assertRaises(FileNotFoundError):verified_intake(raw,['episode_a'])
            (raw/'_transfer/processing_gate.json').write_text(json.dumps(dict(status='ready',verified_episodes=1,verified_files=1)))
            (raw/'_transfer/ready_manifest.json').write_text(json.dumps(dict(status='all_transfers_verified',episodes={})))
            with self.assertRaises(RuntimeError):verified_intake(raw,['episode_a'])


if __name__=='__main__':unittest.main()
