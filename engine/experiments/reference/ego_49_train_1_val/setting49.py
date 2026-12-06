"""Fixed inputs for the H20 49/1 free-gripper transfer benchmark."""
from pathlib import Path

CODE = Path("/opt/ego2multi/workspace/code/HumanEgo/ego_49_1_20261202")
OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_20261202")
REPO = CODE.parent
DEMOS = Path("/opt/ego2multi/workspace/data/humanego")
RUNS = Path("/opt/ego2multi/workspace/others/humanego")
LEMON_PARENT = REPO / "lemon_right_rgbd_benchmark_20261130"
LEMON_CODE = LEMON_PARENT / "preours/two_head_marker_ict"
LEMON_SIM = LEMON_CODE.parent / "ego_scene_v1"
RED_CODE = REPO / "red_block_bowl_flowmatching_20261130"
RED_NATIVE = RED_CODE / "native_four_20261201"
RED_OUT = RUNS / RED_CODE.name
RED_DATA = DEMOS / RED_CODE.name
RED_OLD = RUNS / "red_block_bowl_20261130/replay"
RED_NEW = RED_OUT / "recorded_new"
RED_BANK = RED_DATA / "sr100_20261201/placements.json"
STACK_CODE = REPO / "stack_blocks_20261201"
STACK_NATIVE = STACK_CODE / "native_sr100"
STACK_SOURCE = RUNS / STACK_CODE.name / "policy_trial_20261201"
STACK_BANK = RUNS / STACK_CODE.name / "native_sr100_20261201"
PAPER = REPO / "humanego_paper_repro_20261130"
UPSTREAM = PAPER / "upstream"
PAPER_RUNTIME = RUNS / "humanego_paper_repro_20261130/runtime"
MENAGERIE = DEMOS / "menagerie_79a68d4"
PIPER_XML = Path("/opt/ego2multi/workspace/code/HumanEgo/ego_fourbody_20261202_1132") / "agilex_piper/piper.xml"
CALIBRATION = RUNS / "two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json"
LEMON_SCENE = RUNS / "camera_marker_rgb_20261126/realsense_1057/scene"
LEMON_PARTITION = DEMOS / "camera_marker_rgb_20261126/realsense_1057/manifest.json"
LEMON_REPLAY = RUNS / "two_head_marker_ICT_20261125/fixed_waypoints_replay_20261125"
LEMON_SOURCE = DEMOS / "two_head_marker_ICT_20261125"
LEMON_CALIBRATED_R5 = REPO / "lemon_arx_r5_20261201"
REFERENCE_META = LEMON_PARENT / "reference_metadata.json"
ROBOTS = ("piper", "xarm7", "arx_r5", "panda")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
ARCHIVES = {
    "stack": STACK_SOURCE / "ours_input",
    "red": RED_DATA / "replays_scale_matched",
}
REPO_PATHS = (
    CODE, LEMON_CODE, LEMON_SIM, STACK_NATIVE, STACK_CODE, RED_CODE,
    REPO / "red_block_bowl_20261130", REPO / "stack_bowls_20261130/preours/stack_bowls",
    REPO / "stack_bowls_20261130/scripts", REPO / "stack_bowls_20261130",
    REPO / "repo", RUNS.parent / "HumanEgo/runtime_matching",
)
PAPER_PATHS = (UPSTREAM / "simulation", UPSTREAM / "inference", UPSTREAM, PAPER)

def task_data(task):
    return OUT / "data" / task


def checkpoint(task, method):
    filename = "policy.pt" if method == "ours" else "latest.pt"
    return OUT / "fit" / task / method / filename
