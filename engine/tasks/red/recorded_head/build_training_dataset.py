"""Build the frozen 51-episode Lemon-compatible HEAD RGB-D ACT split."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time
import traceback

import h5py
import numpy as np

from train_our_data_act_rgb_standard import read_rgb_episode
from new_skill_1118_remote_runtime import sha, write
from observation_sources import action_sources

TARGET="lemon_close090_marker"
SIZE=[180,320]


def camera_encoding(raw, valid):
    matrix=np.full_like(raw,np.nan,dtype=np.float64)
    matrix[valid]=np.linalg.inv(raw[valid])
    expected=np.repeat(np.eye(4)[None],int(valid.sum()),axis=0)
    np.testing.assert_allclose(matrix[valid]@raw[valid],expected,atol=1e-10,rtol=0)
    return np.concatenate([matrix[:,:3,3],matrix[:,:3,:2].reshape(-1,6)],axis=1).astype(np.float32),matrix


def package(out, previous, ep, entry, old_trials):
    visual=out/"visual"/f"{ep}.h5"
    visual_receipt=json.loads(visual.with_suffix(".json").read_text())
    if sha(visual)!=visual_receipt["sha256"]:
        raise ValueError(f"Visual input checksum mismatch: {ep}")
    actions,state,action_sha=action_sources(out,previous,ep,old_trials)
    destination=out/"dataset/episodes"/f"{ep}.npz"
    receipt=out/"dataset/receipts"/f"{ep}.json"
    if destination.exists() and receipt.exists():
        old=json.loads(receipt.read_text())
        if sha(destination)==old["prepared_npz_sha256"] and old["source_action_sha256"]==action_sha:
            return old
        raise ValueError(f"Prepared episode provenance changed: {ep}")
    n=entry["frames"]
    T=state["t_head_marker"]
    visible=np.isfinite(T).all(axis=(1,2))
    camera,marker_camera=camera_encoding(T,visible)
    valid=np.asarray(state["state_valid"] & actions["action_valid"] & visible,bool)
    labels=np.asarray(actions["action"],np.float32)
    times=state["head_image_timestamp_ns"]
    assert n==len(times)
    actual=(times-times[0])*1e-9
    np.testing.assert_allclose(actual,actions["time_s"],atol=1e-8,rtol=0)
    with h5py.File(visual,"r") as image:
        np.testing.assert_array_equal(image["frame_index"][:],state["frame_index"])
        np.testing.assert_array_equal(image["head_image_timestamp_ns"][:],times)
        rgb,depth,mask=(image[key][:] for key in ("rgb","depth","arm_removal_mask"))
        assert image.attrs["source_hdf5_sha256"]==visual_receipt["source_hdf5_sha256"]
    assert not np.any(depth[mask>0])
    provenance=json.loads(str(state["metadata_json"]))
    metadata=dict(target_version=TARGET,target_variant="ours_hawor_pinch_v1",close_threshold=.90,reopen_threshold=1.,
                  coordinate_frame="desk_marker",controlled_frame="grasp_center_not_flange",
                  action_encoding="absolute_marker_grasp",position_units="metres",
                  current_state_causal=False,observation_timing="same_frame",state_uses_future_frames=True,
                  offline_observation_reason="Stereo nn_v5 fitting estimates the current demonstration pose offline.",
                  current_grasp="same-frame unfiltered WiLoR hysteresis, 0 open and 1 closed",
                  camera_state_definition="T_marker_head=inverse(T_head_marker), metres XYZ plus row-major rot6",
                  visual_input="same-frame HEAD left cleaned RGB and measured depth with identical arm mask",
                  source_capture_sha256=visual_receipt["source_hdf5_sha256"],
                  source_visual_sha256=visual_receipt["sha256"],source_target_sha256=action_sha,
                  state_provenance=provenance)
    partial=destination.with_suffix(".partial.npz")
    np.savez_compressed(partial,rgb=rgb,depth=depth,arm_removal_mask=mask,state_action10=state["state_action10"],
        target_action10=labels,camera_state9=camera,T_marker_head=marker_camera,K_head=state["K"],
        frame_index=state["frame_index"],time_s=actual,head_image_timestamp_ns=times,valid=valid,
        metadata_json=np.asarray(json.dumps(metadata,allow_nan=False)))
    checked=read_rgb_episode(partial,SIZE,TARGET,True,allow_offline_observations=True)
    assert checked["valid"].sum()==valid.sum() and checked["camera_count"]==1
    value=dict(status="passed",episode=ep,frames=n,valid_frames=int(valid.sum()),
               invalid_rows=np.flatnonzero(~valid),prepared_path=str(destination),prepared_npz_sha256=sha(partial),
               source_hdf5_sha256=metadata["source_capture_sha256"],source_action_sha256=action_sha,
               state_provenance=provenance)
    partial.replace(destination)
    write(receipt,value)
    return value


def eligible(out,previous,ep,old_trials):
    image=out/"visual"/f"{ep}.json"
    if not image.is_file():
        return False
    if ep not in old_trials:
        return (out/"actions"/ep/"receipt.json").is_file()
    if (out/"recomputed_grasp"/f"{ep}.npz").is_file():
        return True
    local=out/"old_inputs"/f"{ep}.npz"
    if local.is_file():
        with np.load(local,allow_pickle=False) as f:
            return bool(f["grasp_measurement_ready"])
    return (previous/"nn_v5_stage"/ep/"work_v6/episodes"/ep/"sapiens2_depth_fused_actions.npz").is_file()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("out","previous"):
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    inventory=json.loads((a.out/"transfer/inventory51.json").read_text())["episodes"]
    old_trials={row["episode"]:row for row in json.loads((a.previous/"replay/summary.json").read_text())["results"]}
    dataset=a.out/"dataset"
    roles=json.loads((dataset/"split.json").read_text())
    assert set(roles)=={"train","validation","test"} and list(map(len,roles.values()))==[41,5,5]
    assert set(sum(roles.values(),[]))==set(inventory)
    for directory in ("episodes","receipts"):
        (dataset/directory).mkdir(exist_ok=True)
    deadline=time.monotonic()+42000
    reports,errors={},{}
    with (dataset/"build.lock").open("w") as lock, ThreadPoolExecutor(max_workers=3) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.monotonic()<deadline:
            ready=[ep for ep in inventory if ep not in reports and ep not in errors
                   and eligible(a.out,a.previous,ep,old_trials)]
            jobs={pool.submit(package,a.out,a.previous,ep,inventory[ep],old_trials):ep for ep in ready}
            for future in as_completed(jobs):
                ep=jobs[future]
                try:
                    reports[ep]=future.result()
                    print(ep,reports[ep]["valid_frames"],len(reports),flush=True)
                except Exception as error:
                    traceback.print_exc()
                    errors[ep]=repr(error)
                write(dataset/"status.json",dict(prepared=len(reports),total=len(inventory),errors=errors,
                    timestamp=datetime.now(timezone.utc).isoformat()))
            if len(reports)+len(errors)==len(inventory):
                if errors:
                    raise RuntimeError(f"Unprepared episodes: {errors}")
                break
            time.sleep(10)
        else:
            raise TimeoutError("Some episodes still lack verified actions or visual observations")
        visual_contract=json.loads((a.out/"visual/contract.json").read_text())
        result=dict(status="passed",task="put red block in bowl",target_version=TARGET,
                    target_recipe="ours_hawor_pinch_v1",episode_count=len(reports),
                    camera_names=["head_left"],image_size=SIZE,coordinate_frame="desk_marker",
                    visual_preprocessing_id=visual_contract["id"],visual_preprocessing_contract=visual_contract,
                    split_counts={key:len(value) for key,value in roles.items()},
                    total_frames=sum(row["frames"] for row in reports.values()),
                    valid_frames=sum(row["valid_frames"] for row in reports.values()),
                    source_inventory_sha256=sha(a.out/"transfer/inventory51.json"),
                    split_sha256=sha(dataset/"split.json"),episodes={key:reports[key] for key in inventory})
        assert result["total_frames"]==8725
        write(dataset/"preparation_report.json",result)
        print(json.dumps({key:value for key,value in result.items() if key!="episodes"}),flush=True)


if __name__=="__main__":
    main()
