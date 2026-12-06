"""Evaluate the paired benchmark on one articulated arm with the Lemon controllers."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from embodiment_tokens import RIGHT_RGBD_POSE
from arx_r5_asset import R5_NAME
from setting2000 import EPOCHS, RED_CODE
from replay_native import OUT as RETEST_OUT


ROOT = RED_CODE
OURS_EPOCH = EPOCHS
SR100 = ROOT/"sr100_20261201"
CONDITIONS = ("fixed","moved","fixed_screen","fixed_black")


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","manifest","calibration","reference-scene","checkpoint","out","geometry","menagerie","models"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--robot",choices=(R5_NAME,),required=True)
    p.add_argument("--method",choices=("marker_single","ours","humanego"),required=True)
    p.add_argument("--condition",choices=CONDITIONS,required=True)
    p.add_argument("--placements",type=Path,required=True)
    p.add_argument("--trial-start",default=0,type=int)
    p.add_argument("--trial-stop",type=int)
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    a.disable_right_depth=False
    a.layout="fix_right" if a.method=="ours" else "fix"
    return a


def run(args):
    # Use the previously verified red evaluators with one native reset/control adapter.
    if args.method=="humanego":
        import preprocess
        preprocess.__path__.append("/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess")
    from native_red import HOME, NativeRedRig
    sys.path.insert(0,str(SR100))
    if args.method=="humanego":
        import evaluate_red_humanego as human
    import evaluate_red_flow as flow
    from eval_camera_mix import FixedBatchVelocity, SOLVER_BATCH
    from red_observations import FREE_GRIPPER, RedRig, camera_setup
    from replay_block import BlockTrial, FPS
    from camera_rig import REPLAN, moved_board
    from two_view_policy import TwoHeadMarkerICT
    geometry=json.loads(args.geometry.read_text())
    joints=json.loads((args.geometry.parent/(args.robot+".json")).read_text())["reset_joints"]
    data=json.loads((args.models/"resets.json").read_text())
    if data["placements_sha256"]!=flow.sha(args.placements) or data["geometry_sha256"]!=flow.sha(args.geometry):
        raise ValueError("Native reset cache does not match this benchmark")
    arm_resets=data["robots"][args.robot]
    aligned_path=RETEST_OUT/"red_mount_setup"/(args.robot+".json")
    aligned=json.loads(aligned_path.read_text())
    if aligned["placements_sha256"]!=flow.sha(args.placements):
        raise ValueError("Adjusted joint resets differ from the original placement bank")

    class SharedGripperR5Rig(NativeRedRig):
        tokens = RedRig.tokens

    def setup_native(directory,setup,index,condition,placement):
        measured=arm_resets[placement["id"]]
        if flow.sha(directory/"scene.xml")!=measured["scene_sha256"]:
            raise ValueError("Source scene changed after certifying the native reset")
        source=aligned["sources"][placement["source_episode"]]
        model_path=Path(source["model"])
        if flow.sha(model_path)!=source["model_sha256"]:
            raise ValueError("Adjusted R5 model changed")
        env=SharedGripperR5Rig(directory,args.robot,args.menagerie,geometry["offset_m"],setup,
                         model_path=model_path,reset_q=np.asarray(joints))
        try:
            env.set_scene(placement["red_spawn_xy_m"],placement["bowl_spawn_xy_m"])
            if source["initial_source_scene_sha256"] != measured["scene_sha256"]:
                raise ValueError("Adjusted joints were solved for another source")
            env.controller.reset_q=np.asarray(source["reset_q"],dtype=float)
            trial=BlockTrial(env,index,np.asarray(source["initial"],dtype=float))
            trial.rng=np.random.default_rng(flow.POLICY_SEED+90000+index)
            env.data=trial.data
            actual=moved_board(flow.BOARD_SEED,index) if condition=="moved" else np.eye(4)
            env.set_board(actual)
            estimate,ids=env.calibrate()
            trial.board_to_world=estimate
            trial.world_to_board=None if estimate is None else np.linalg.inv(estimate)
            trial.patch=env.patch(condition) if condition in ("fixed_screen","fixed_black") else None
            red,bowl=trial.settled.tolist(),trial.data.body("bowl_body").xpos.tolist()
            np.testing.assert_allclose(red,measured["red"],atol=1e-9,rtol=0)
            np.testing.assert_allclose(bowl,measured["bowl"],atol=1e-9,rtol=0)
            trial.reset=dict(start_pose_fraction=source["matched_fraction"], actual_tcp_at_reset=env.hand_pose(trial.data).tolist(), board_true=actual.tolist(),board_est=None if estimate is None else estimate.tolist(),
                             tag_ids=ids,red_initial_xyz_m=red,bowl_initial_xyz_m=bowl,
                             planned_red_xy_m=placement["red_spawn_xy_m"],planned_bowl_xy_m=placement["bowl_spawn_xy_m"],
                             source_episode=placement["source_episode"],
                             occluder=None if trial.patch is None else dict(box=trial.patch[0],rgb=trial.patch[1]))
            return env,trial
        except Exception:
            env.close()
            raise

    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=True)
    flow.setup_trial=setup_native
    if args.method=="humanego":
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        def measured(gripper):
            controller=gripper.env.controller
            data=gripper.trial.data
            open_jaws,closed_jaws=controller.jaw_presets
            actual=data.qpos[controller.jaw_qpos]
            direction=closed_jaws-open_jaws
            span=max(float(np.linalg.norm(direction)),1e-6)
            fraction=(actual-open_jaws)@direction/span**2
            stable=gripper.previous_jaws is not None and np.linalg.norm(actual-gripper.previous_jaws)<.02*span
            gripper.previous_jaws=actual.copy()
            stalled=gripper.close_time is not None and data.time>=gripper.close_time and stable
            return float(gripper.closed and (fraction>.5 or stalled))
        human.setup_trial=setup_native
        human.Gripper.measured_grasp=measured
        policy=human.ICTPolicy({"ckpt":str(args.checkpoint),"num_inference_steps":20},device="cuda")
        if policy.sides!=["left"] or policy.frame_mode!="camera_frame" or policy.use_done_in_flow:
            raise ValueError("Unexpected HumanEgo camera-frame checkpoint")
        human.run(args,policy)
        return

    torch.set_float32_matmul_precision("high")
    manifest=json.loads(args.manifest.read_text())
    setup=camera_setup(args.calibration,args.reference_scene,manifest["preparation"]["retargeted"])
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    cfg=SimpleNamespace(**saved["cfg"])
    proof=saved["experiment"]
    if ((proof["embodiment_conditioning"],proof["right_rgbd_pose"],saved["epoch"])
            !=(FREE_GRIPPER,RIGHT_RGBD_POSE,OURS_EPOCH)
            or proof["data_manifest_sha256"]!=flow.sha(args.manifest)):
        raise ValueError("Expected the verified shared virtual-gripper checkpoint")
    policy=TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(saved["model"],strict=True)
    policy=FixedBatchVelocity(policy).eval()
    plan=flow.trial_plan(args,manifest)
    results=[]
    for start in range(0,len(plan),SOLVER_BATCH):
        results.extend(flow.rollouts(args,saved,policy,cfg,setup,plan[start:start+SOLVER_BATCH]))
        flow.write(args.out/"progress.json",dict(completed=len(results),total=len(plan),
                                                successes=sum(r["success"] for r in results)))
    observed=[item for row in results for item in row["observations"]]
    successes=sum(t["success"] for t in results)
    summary=dict(robot=args.robot,reset_adapter_sha256=flow.sha(aligned_path),condition=args.condition,layout=args.layout,right_depth=args.layout=="fix_right",
                 arm_conditioning=FREE_GRIPPER,
                 checkpoint_sha256=flow.sha(args.checkpoint),held_out=manifest["held_out"],trials=len(results),
                 successes=successes,success_rate=successes/len(results),lifted=sum(t["lifted"] for t in results),
                 stable_placement=sum(t["placed_stable"] for t in results),calibrated=sum(t["calibrated"] for t in results),
                 num_observations=len(observed),right_depth_observations=sum(t["right_depth_valid"] for t in observed),
                 policy_hz=FPS,replan_frames=REPLAN,maximum_seconds=14,solver_steps=cfg.num_inference_steps,
                 placements_sha256=flow.sha(args.placements),trial_start=plan[0][0],trial_stop=plan[-1][0]+1)
    flow.write(args.out/"trials.json",results)
    flow.write(args.out/"summary.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    run(arguments())
