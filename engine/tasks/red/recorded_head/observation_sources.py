"""Align the HEAD marker pose and same-frame demo state with verified 1118 actions."""
import json
from pathlib import Path

import numpy as np

from new_skill_1118_remote_runtime import read, sha
from reprocess_lemon_gripper_close085 import threshold_states


def baseline(base, episode, targets, action_sha):
    root=base/"baseline/episodes"/episode/"head"
    geometry=read(root/"geometry.npz")
    raw=read(root/"normal/actions_marker_raw.npz")
    measurement=base/"nn_v5_stage"/episode/"work_v6/episodes"/episode/"sapiens2_depth_fused_actions.npz"
    times=targets["head_image_timestamp_ns"]
    indexes=targets["frame_index"]
    for values,key in ((geometry,"head_image_timestamp_ns"),(raw,"head_image_timestamp_ns")):
        np.testing.assert_array_equal(values["frame_index"],indexes)
        np.testing.assert_array_equal(values[key],times)
    state=raw["action"].astype(np.float32)
    valid=np.asarray(raw["action_valid"] & geometry["head_marker_valid"],bool)
    valid &= np.isfinite(state).all(axis=1)
    values=dict(frame_index=indexes,head_image_timestamp_ns=times,t_head_marker=geometry["T_head_marker"],
                K=geometry["K_head"],state_action10=state,state_valid=valid,source_action_sha=np.asarray(action_sha),
                time_s=targets["time_s"],grasp_measurement_ready=np.array(False),
                metadata_json=np.asarray(json.dumps(dict(raw_action_sha=sha(root/"normal/actions_marker_raw.npz"),
                    geometry_sha=sha(root/"geometry.npz")))))
    if measurement.is_file():
        use_grasp_measurement(values,targets,measurement,recomputed=False)
    return values


def use_grasp_measurement(values,targets,measurement,recomputed):
    inputs=read(measurement)
    np.testing.assert_array_equal(inputs["frame_index"],values["frame_index"])
    np.testing.assert_array_equal(inputs["zed_image_timestamp_ns"],values["head_image_timestamp_ns"])
    labels=threshold_states(inputs["pinch_ratio"],inputs["pinch_distance_m"],inputs["palm_length_m"],
                            inputs["grasp_valid"],close=.90,reopen=1.)
    values["state_valid"] &= labels["grasp_valid"]
    values["state_action10"][:,9]=labels["grasp_state_raw"]
    expected_valid=values["state_valid"] & targets["action_valid"]
    disagreements=np.flatnonzero(expected_valid & (labels["grasp_state"]!=targets["grasp_state"]))
    if len(disagreements) and not recomputed:
        raise ValueError(f"Original filtered grasp states differ from the targets: {measurement}")
    provenance=json.loads(str(values["metadata_json"]))
    provenance.update(grasp_input_sha=sha(measurement),grasp_recomputed_from_source=recomputed,
                      filtered_grasp_disagreement_rows=disagreements.tolist())
    values["metadata_json"]=np.asarray(json.dumps(provenance))
    values["grasp_measurement_ready"]=np.array(True)


def action_sources(output, previous, episode, old_trials):
    if episode in old_trials:
        expected=old_trials[episode]["source_actions_sha256"]
        paths=[previous/"actions"/episode/"actions_marker_ours.npz",
               previous/"local_results/actions"/episode/"actions_marker_ours.npz"]
        for path in paths:
            if path.is_file() and sha(path)==expected:
                actions=read(path)
                if path==paths[0]:
                    values=baseline(previous,episode,actions,expected)
                else:
                    values=read(output/"old_inputs"/f"{episode}.npz")
                break
        else:
            raise FileNotFoundError(f"Replay-verified HEAD actions unavailable: {episode}")
    else:
        path=output/"actions"/episode/"actions_marker_ours.npz"
        receipt=json.loads((path.parent/"receipt.json").read_text())
        expected=receipt["actions_sha256"]
        if sha(path)!=expected:
            raise ValueError(f"Action receipt does not match {episode}")
        actions=read(path)
        values=baseline(output,episode,actions,expected)
    if str(values["source_action_sha"])!=expected:
        raise ValueError(f"State provenance does not match the unchanged 1118 actions: {episode}")
    if not values["grasp_measurement_ready"]:
        if episode not in old_trials:
            raise FileNotFoundError(f"WiLoR grasp measurements missing: {episode}")
        measurement=output/"recomputed_grasp"/f"{episode}.npz"
        use_grasp_measurement(values,actions,measurement,recomputed=True)
    np.testing.assert_array_equal(actions["frame_index"],values["frame_index"])
    np.testing.assert_array_equal(actions["head_image_timestamp_ns"],values["head_image_timestamp_ns"])
    return actions,values,expected
