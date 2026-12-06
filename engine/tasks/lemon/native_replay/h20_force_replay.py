"""Retrospective millisecond force and timing analysis of recorded lemon commands."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import sys

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from eval_embodiment import Trial, make_env

STAGE = Path(os.environ["sim_stage"])
MENAGERIE = Path(os.environ["sim_menagerie"])
OFFSET = np.array((-.002073, .000832, .012970))
VERSION, OUTPUT, *ROBOTS = sys.argv[1:]
REPORT = Path(os.environ["sim_input_root"]) / (
    "lemon_cross_embodiment_sr100_20261130" if VERSION == "legacy"
    else "lemon_contact_corrected_v2_sr100_20261130")


def threshold_intervals(seconds, signal, dt, required_s):
    edges = np.diff(np.r_[False, signal, False].astype(int))
    begins, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    lengths = ends-begins
    reached = begins[lengths * dt >= required_s - 1e-8]
    first = float(seconds[reached[0]] + required_s - dt) if len(reached) else None
    longest = float(lengths.max() * dt) if len(lengths) else 0.
    return first, longest


class ForceAudit:
    def __init__(self, env):
        self.env = env
        self.contact = env.contact
        self.sides = {jaw: i for i, jaw in enumerate(dict.fromkeys(env.jaw_map.values()))}
        self.force = np.zeros(6)
        self.series = []
        self.trial = None
        self.start = None
        self.last_t = 0.
        self.finished = False

    def observe(self, data):
        contacts, table = self.contact(data)
        if self.start is None or self.finished or data.time <= self.last_t + 1e-8:
            return contacts, table
        self.last_t = data.time
        normals = [0., 0.]
        for i, con in enumerate(data.contact):
            if con.efc_address < 0:
                continue
            a,b = map(int, con.geom)
            if self.env.soft is None:
                other = b if a == self.env.fruit else a if b == self.env.fruit else -1
            else:
                other = b if con.flex[0] == self.env.soft.id else a if con.flex[1] == self.env.soft.id else -1
            side = self.sides.get(self.env.jaw_map.get(other))
            if side is not None:
                mujoco.mj_contactForce(self.env.model, data, i, self.force)
                normals[side] += max(0., float(self.force[0]))
        self.series.append((float(data.time-self.start), *normals, float(self.env.hand_pose(data)[2,3]),
                            float(self.trial.fruit.qpos[2]-self.trial.settled[2]),
                            self.env.support in contacts, bool(table)))
        return contacts, table


def jaw_clearance(env, data):
    return min(mujoco.mj_geomDistance(env.model, data, env.support, int(geom), .2, None)
               for geom in env.jaw_map)


def close_measurement(env, trial, command, rotation):
    hand = env.hand_pose(trial.data)
    center = np.copy(trial.fruit.qpos[:3])
    offset = np.array((0.,0.,.013)) if VERSION == "legacy" else OFFSET
    actual = hand[:3,3]
    pinch_residual = center - actual - hand[:3,:3] @ offset
    planned_residual = center - command[:3] - rotation @ offset
    pad_distance = jaw_clearance(env, trial.data)
    result = dict(
        close_frame=trial.frames,
        actual_tcp_mm=(1000*actual).tolist(),
        target_tcp_mm=(1000*command[:3]).tolist(),
        center_mm=(1000*center).tolist(),
        raw_tcp_minus_center_mm=(1000*(actual-center)).tolist(),
        pinch_error_world_mm=(1000*pinch_residual).tolist(),
        pinch_error_tool_mm=(1000*hand[:3,:3].T@pinch_residual).tolist(),
        measured_pinch_error_xy_mm=float(1000*np.linalg.norm(pinch_residual[:2])),
        planned_pinch_error_xy_mm=float(1000*np.linalg.norm(planned_residual[:2])),
        tracking_xy_mm=float(1000*np.linalg.norm(actual[:2]-command[:2])),
        signed_tracking_z_mm=float(1000*(actual[2]-command[2])),
        first_close_pad_clearance_mm=float(1000*pad_distance),
        open_pad_tcp_floor_with_3mm_margin_mm=float(1000*(actual[2]-pad_distance+.003)),
    )
    controller=env.controller
    if hasattr(controller, "jaw_presets"):
        scratch=controller.ik_data
        scratch.qpos[:]=trial.data.qpos
        scratch.qpos[controller.jaw_qpos]=controller.jaw_presets[1]
        mujoco.mj_kinematics(env.model,scratch)
        near_closed=jaw_clearance(env,scratch)
        result["nominal_pinch_tcp_floor_with_3mm_margin_mm"]=float(1000*(actual[2]-near_closed+.003))
    return result


def summarize_force(series, dt):
    if not series:
        return {}
    sec,left,right,tcp,fruit,support,table = np.asarray(series).T
    both = np.minimum(left,right)
    start, longest = threshold_intervals(sec, both>=1.,dt,.120)
    _, loaded = threshold_intervals(sec, both>=.1,dt,dt)
    during = sec <= .2 + 1e-8
    actual_raise = tcp - np.minimum.accumulate(tcp) >= .005
    airs = (fruit >= .005) & (support == 0) & (both >= 1.)
    def first_time(mask):
        i = np.flatnonzero(mask)
        return float(sec[i[0]]) if len(i) else None
    up = first_time(actual_raise)
    return dict(
        left_peak_first_200ms_n=float(left[during].max()),
        right_peak_first_200ms_n=float(right[during].max()),
        stronger_by_impulse_side="left" if left[during].sum()>right[during].sum() else "right",
        weaker_force_peak_first_200ms_n=float(both[during].max()),
        normal_force_impulse_first_200ms_ns=[float(left[during].sum()*dt),float(right[during].sum()*dt)],
        weak_normal_median_when_bilateral_n=float(np.median(both[both>=.1])) if (both>=.1).any() else None,
        time_to_opposing_1n_s=first_time(both>=1.),
        time_to_stable_1n_120ms_s=start,
        longest_stable_1n_s=longest,
        longest_bilateral_01n_s=loaded,
        actual_tcp_up_5mm_s=up,
        fruit_up_5mm_with_loaded_fingers_s=first_time(airs),
        weak_force_at_tcp_up_n=float(both[np.flatnonzero(actual_raise)[0]]) if up is not None else None,
        stable_before_actual_tcp_up=bool(start is not None and up is not None and start <= up),
        peak_fruit_height_first_grip_mm=float(1000*np.max(fruit)),
    )


def simulate(key):
    robot, material, mode = key
    base = REPORT / robot / material / mode
    records = json.loads((base/"trials.json").read_text())
    with h5py.File(os.environ["sim_reset"]) as file:
        reference = file["T_marker_grasp"][:]
    env = make_env(Path(os.environ["sim_scene"]), Path(os.environ["sim_calibration"]), MENAGERIE,
                   robot, 350000 if material == "soft" else None, mode)
    env.controller.reference = reference[8::8]
    root = REPORT / robot / material / mode
    rows = []
    try:
        for trace in (root / f"trace_{i:02}.npz" for i in range(0, 100, 5)):
            index = int(trace.stem.split("_")[-1])
            archived = records[index]
            trial = Trial(env, index, archived["initial_xy_m"], reference[0], 251125)
            force = ForceAudit(env)
            force.trial = trial
            env.contact = force.observe
            with np.load(trace) as npz:
                commands,expected = npz["commands"],npz["qpos"]
            close = {}
            command_lift_s = None
            for command in commands:
                rotation = Rotation.from_quat(command[3:7]).as_matrix()
                grasp = bool(command[7])
                if not force.finished:
                    if grasp and force.start is None:
                        close = close_measurement(env, trial, command, rotation)
                        force.start = trial.data.time
                    if force.start is not None:
                        if not grasp:
                            force.finished = True
                        elif command_lift_s is None and 1000*command[2]>=close["target_tcp_mm"][2]+5:
                            command_lift_s = float(trial.data.time-force.start)
                trial.advance(env, command[:3], rotation, grasp)
                # Kinematics at first close compare against the archived state before divergence.
                if force.finished:
                    break
            env.contact = force.contact
            cut = close.get("close_frame",len(trial.pose_trace)-1)
            observed = np.asarray(trial.pose_trace)
            replay_delta=float(np.abs(observed[:cut+1]-expected[:cut+1]).max())
            rows.append(dict(robot=robot, material=material, method=mode, trial=index, archived_success=archived["success"],
                archived_lift=archived["lifted"], preclosure_max_qpos_mismatch=replay_delta,
                archived_tcp_minus_lemon_at_first_close_mm=archived["tcp_minus_lemon_at_first_close_mm"],
                predicted_tcp_up_5mm_s=command_lift_s, **close, **summarize_force(force.series,env.dt)))
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    cells = list(product(ROBOTS, ("rigid","soft"), ("single_axis","dual_axis")))
    with ProcessPoolExecutor(max_workers=min(8,len(cells))) as pool:
        chunks = list(pool.map(simulate, cells))
    rows = [row for block in chunks for row in block]
    assert len(rows)==20*len(cells)
    (STAGE/OUTPUT).write_text(json.dumps(rows,indent=2)+"\n")
    for key,block in zip(cells,chunks,strict=True):
        def med(k):
            values = [r[k] for r in block if r.get(k) is not None]
            return round(float(np.median(values)),3) if values else None
        print(*key,"pinch XY, target XY, tracking XY",med("measured_pinch_error_xy_mm"),
              med("planned_pinch_error_xy_mm"),med("tracking_xy_mm"),
              "pad clearance",med("first_close_pad_clearance_mm"),
              "normal L/R and simultaneous weaker peak",med("left_peak_first_200ms_n"),med("right_peak_first_200ms_n"),med("weaker_force_peak_first_200ms_n"),
              "longest loaded",med("longest_stable_1n_s"), "stable before lift",sum(r.get("stable_before_actual_tcp_up",0) for r in block),
              "command lift, TCP lift",med("predicted_tcp_up_5mm_s"),med("actual_tcp_up_5mm_s"),
              "replay mismatch",med("preclosure_max_qpos_mismatch"),flush=True)
