"""Sweep the finger position ramp on identical fixed-lower HEAD replays."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_stack_bowls_contact_params import ContactAuditRig, try_scene
from fixed_lower_replay import DESTINATION
from new_skill_1118_remote_runtime import plain, read, sha, write
from replay import replay_one


DURATIONS_MS = (0, 80, 120, 160, 240)
WINDOW_S = .400
STABLE_CONTACT_S = .040
CMD_LIFT_M = .015
OUT = DESTINATION/'slow_close_sweep'
TRACE_FIELDS = ('initial_objects', 'frame_index', 'source_head_image_timestamp_ns',
                'source_T_marker_grasp', 'source_grasp_state', 'commands')


class SlowCloseRig(ContactAuditRig):
    def __init__(self, scene, settings):
        super().__init__(scene, settings)
        sides = ('left', 'right')
        self.slide_indices = [self.model.joint(f'{side}_slide').qposadr[0] for side in sides]
        jaws = [self.model.body(f'{side}_jaw').pos[0] for side in sides]
        self.open_gap = jaws[1]-jaws[0]-sum(self.model.geom(i).size[0] for i in self.pad_ids)

    def reset_fruit(self, data, xy, initial_pose):
        self.close_samples = []
        self.close_start_z = None
        return super().reset_fruit(data, xy, initial_pose)

    def begin_hand_motion(self, data, goal, quaternion, closed):
        if self.close_time is None and closed:
            self.close_start_z = float(data.mocap_pos[0,2])
        return super().begin_hand_motion(data, goal, quaternion, closed)

    def contact(self, data):
        upper, table = super().contact(data)
        if self.close_time is None:
            return upper, table
        elapsed = data.time-self.close_time
        if elapsed <= WINDOW_S+1e-8 and (not self.close_samples or elapsed>self.close_samples[-1][0]):
            _,x,y,_ = data.qpos[self.upper_adr+3:self.upper_adr+7]
            self.close_samples.append((elapsed, self.jaws <= upper, 1.-2.*(x*x+y*y),
                self.open_gap+data.qpos[self.slide_indices].sum(), float(data.mocap_pos[0,2])-self.close_start_z,
                bool(np.allclose(data.ctrl, self.closed_positions, rtol=0., atol=1e-9))))
        return upper, table

    def extended_metrics(self):
        early = self.metrics()
        t, both, normal_z, gap, target_z, target_closed = np.asarray(self.close_samples).T
        consecutive = np.convolve(both, np.ones(round(STABLE_CONTACT_S/self.dt)), mode='valid')
        first_hold = np.flatnonzero(consecutive>=round(STABLE_CONTACT_S/self.dt))
        first_lift = np.flatnonzero(target_z>=CMD_LIFT_M)
        first_both = np.flatnonzero(both)
        first_completed = np.flatnonzero(target_closed)

        def time_ms(indices):
            return None if not len(indices) else round(float(t[indices[0]]*1000), 6)

        early.update(peak_tilt_first_400ms_deg=float(np.degrees(np.arccos(np.clip(normal_z,-1,1))).max()),
                     actual_gap_200ms_mm=float(gap[np.searchsorted(t, .2-1e-8)]*1000),
                     target_fully_closed_ms=time_ms(first_completed),
                     first_bilateral_400ms_ms=time_ms(first_both),
                     first_40ms_bilateral_contact_start_ms=time_ms(first_hold),
                     first_15mm_tcp_lift_ms=time_ms(first_lift),
                     first_40ms_bilateral_contact_confirmed_before_15mm_tcp_lift=(None if not len(first_lift)
                         else bool(len(first_hold) and t[first_hold[0]]+STABLE_CONTACT_S<=t[first_lift[0]]+1e-8)))
        return early


def run(ms):
    source = DESTINATION/'comparison.json'
    original = json.loads(source.read_text())
    assert original['episodes']==50
    directory = OUT/f'close_{ms:03d}ms'
    assert directory.resolve()==directory
    directory.mkdir(parents=True,exist_ok=False)
    for name in ('actions','object_tracks'):
        target = (DESTINATION/name).resolve(strict=True)
        assert target.is_relative_to(Path('/opt/ego2multi/workspace/others/humanego'))
        (directory/name).symlink_to(target,target_is_directory=True)
    settings = dict(close_ramp_s=ms/1000.)
    scene = try_scene(directory,settings)
    scene_sha = sha(scene/'scene.xml')
    assert scene_sha==original['fixed_scene_sha256']
    known_run = DESTINATION if ms==0 else DESTINATION/'contact_parameter_audit/full/close_ramp_80ms' if ms==80 else None
    sim = SlowCloseRig(scene,settings)
    rows = []
    try:
        for row in original['rows']:
            name, expected = row['episode'], row['fixed']
            current, _ = replay_one(sim,directory,name,expected['trial'],scene_sha)
            filename = f'{name}.npz'
            trace = read(directory/'physical_replay'/filename)
            old = read(DESTINATION/'physical_replay'/filename)
            for field in TRACE_FIELDS:
                np.testing.assert_array_equal(trace[field],old[field])
            for field in ('trial','source_actions_sha256','object_track_sha256','distractors','scene_xml_sha256',
                          'complete_grasp_cycle','included_frame_count','source_frame_count'):
                assert plain(current[field])==expected[field], (name,field)
            if known_run:
                known = old if ms==0 else read(known_run/'physical_replay'/filename)
                known_report = json.loads((known_run/'physical_replay'/f'{name}.json').read_text())
                np.testing.assert_array_equal(trace['executed_qpos'],known['executed_qpos'])
                assert plain(current)==known_report, name
            metrics = sim.extended_metrics()
            assert metrics['target_fully_closed_ms']==max(round(ms/2)*2,2), (name, metrics)
            rows.append(dict(episode=name,result=current,closure=metrics))
            print(json.dumps(dict(episode=name.split('_')[2],lifted=current['lifted'],success=current['success'],
                                  peak_bowl_tilt_400ms_deg=round(metrics['peak_tilt_first_400ms_deg'],2))),flush=True)
    finally:
        sim.close()
    assert len(rows)==50
    summary = dict(episodes=len(rows),close_ramp_ms=ms,dt_s=sim.dt,source_comparison_sha256=sha(source),
                   scene_sha256=scene_sha,source_waypoints_and_timestamps_match=True,
                   known_trace_reproduced=known_run is not None,
                   lifted=sum(r['result']['lifted'] for r in rows),success=sum(r['result']['success'] for r in rows),
                   median_peak_tilt_200ms_deg=float(np.median([r['closure']['peak_tilt_first_200ms_deg'] for r in rows])),
                   median_peak_tilt_400ms_deg=float(np.median([r['closure']['peak_tilt_first_400ms_deg'] for r in rows])),
                   rows=rows)
    write(directory/'summary.json',summary)
    print(json.dumps({key:val for key,val in summary.items() if key!='rows'}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--close-ms',type=int,choices=DURATIONS_MS,required=True)
    run(parser.parse_args().close_ms)
