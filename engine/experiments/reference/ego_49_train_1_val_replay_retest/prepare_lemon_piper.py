"""Find the feasible PiPER Lemon start closest to the shared free-gripper start."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from prepare_red_reset import target_pose
from replay_native import OUT, lemon_cases, options_for
from select49 import write


def main():
    options_for("lemon", "piper")
    from eval_camera_mix import LEMON_SEED
    from eval_rollout import Trial
    from native_lemon49 import evaluation_reference

    env, cases = lemon_cases("piper")
    try:
        case = cases(0)
        baseline = case.reset()
        start = env.hand_pose(baseline.data)
        poses = evaluation_reference()
        target = poses[0]
        arm = env.controller
        arm.reference = poses[8::8]
        initial_q = arm.reset_q.copy()
        tested = []
        candidates = ((1., 1.), (.9, .9), (.8, .8), (.7, .7), (.6, .6),
                      (.8, .25), (.7, 0.), (.5, .25), (.5, 0.), (.3, 0.))
        for translation, rotation in candidates:
            goal = target_pose(start, target[:3, 3], target[:3, :3], translation, rotation)
            mujoco.mj_resetData(env.model, arm.ik_data)
            arm.ik_data.qpos[arm.robot_qpos_start:] = arm.home.qpos[arm.robot_qpos_start:]
            try:
                arm.prepare_reset(goal)
            except ValueError:
                _, candidate, distance, angle = arm.solve(initial_q, goal[:3, 3], goal[:3, :3], iterations=160)
                arm.ik_data.qpos[arm.qpos] = candidate
                mujoco.mj_forward(env.model, arm.ik_data)
                if distance > .008 or angle > np.deg2rad(5) or any(c.dist < -.003 for c in arm.ik_data.contact):
                    tested.append([translation, rotation, "unreachable or in collision"])
                    continue
                arm.reset_q = candidate
            trial = Trial(env, 0, case.layout, goal, LEMON_SEED)
            initial = env.hand_pose(trial.data)
            if np.linalg.norm(initial[:3, 3] - goal[:3, 3]) > .015 or trial.data.warning.number.any():
                tested.append([translation, rotation, "physical reset did not reach the target"])
                continue
            np.testing.assert_allclose(trial.settled, baseline.settled, atol=1e-9, rtol=0)
            change = dict(reset_q=arm.reset_q.tolist(), initial=goal.tolist(), measured=initial.tolist(),
                          translation_fraction=translation, rotation_fraction=rotation,
                          actual_error_to_free_mm=float(1000 * np.linalg.norm(initial[:3, 3] - target[:3, 3])),
                          actual_error_to_free_deg=float(np.degrees(Rotation.from_matrix(
                              initial[:3, :3].T @ target[:3, :3]).magnitude())), tried=tested)
            write(OUT / "lemon_piper_reset.json", change)
            print(change, flush=True)
            return
        raise RuntimeError(f"PiPER cannot reach an adjusted Lemon pose with the existing mount: {tested}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
