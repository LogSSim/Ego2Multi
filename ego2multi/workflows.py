"""Ordered source entry points and prerequisites for each task."""

from dataclasses import dataclass
from typing import Mapping


TASKS = ('lemon', 'red', 'stack')
TASK_NAMES = {'lemon': 'Lemon into ring', 'red': 'Red block into bowl', 'stack': 'Stack blocks'}
SHARED = 'engine/shared/humanego_core'
PAIRED = 'engine/experiments/paired_settings'
SETTING2 = 'engine/experiments/setting2'
LEMON_SCENE = 'engine/tasks/lemon/right_rgbd_benchmark/preours/ego_scene_v1'
LEMON_SMOOTHING = 'engine/experiments/setting1/lemon_target_smoothing'
RED_SCENE = 'engine/tasks/red/scene'
RED_CAPTURE = 'engine/tasks/red/recorded_head'
STACK_SCENE = 'engine/tasks/stack/scene'
LEMON_HYBRID = f'{SHARED}/preours/two_head_marker_ict'
RED_HYBRID = 'engine/tasks/red/flow_matching/hybrid_2000'


@dataclass(frozen=True)
class Source:
    role: str
    path: str


@dataclass(frozen=True)
class Workflow:
    title: str
    context: str
    tasks: tuple[str, ...]
    sources: tuple[Source, ...]
    task_sources: Mapping[str, tuple[Source, ...]]
    runtimes: tuple[str, ...]
    data_kind: str


WORKFLOWS = {
    'preprocess': Workflow(
        'Recorded demonstration processing',
        'Extract marker-frame grasp actions and prepare recorded camera observations.',
        TASKS,
        (Source('Demonstration processing pipeline', f'{SHARED}/scripts/run_new_skill_1118_remote.py'),
         Source('Hand removal and virtual gripper', f'{SHARED}/preprocess/EmbodimentCleanRGB.py')),
        {'lemon': (Source('Lemon multiview preparation', f'{SHARED}/scripts/prepare_lemon_multiview.py'),),
         'red': (Source('Red recorded HEAD preparation', f'{RED_CAPTURE}/prepare_block.py'),
                 Source('Red clean RGB and depth', f'{RED_CAPTURE}/clean_observations.py')),
         'stack': (Source('Stack recorded action preparation', f'{STACK_SCENE}/prepare_stack.py'),)},
        ('train',), 'recorded',
    ),
    'trajectory': Workflow(
        'Grasp and placement trajectory optimization',
        'Review marker-frame trajectory fitting, smoothing, and task-specific placement tuning.',
        TASKS,
        (Source('Marker XYZ smoothing', f'{SHARED}/scripts/skill_marker_xyz_smoothing.py'),
         Source('Pick-and-place trajectory pipeline', f'{SHARED}/scripts/process_pickplace_optimization.py'),
         Source('Target-distance trajectory objective', f'{SHARED}/scripts/pickplace_trajectory_optimization.py')),
        {'lemon': (Source('Near-target Lemon replay bank',
                          f'{LEMON_SMOOTHING}/lemon_setting1_smooth_bank.py'),),
         'stack': (Source('Stack placement optimization',
                          f'{STACK_SCENE}/placement_optimization/optimize_stack_placement.py'),)},
        ('sim',), 'recorded',
    ),
    'scene': Workflow(
        'MuJoCo scene reconstruction and physical replay',
        'Reconstruct the camera geometry, task objects, and tabletop from the recorded references.',
        TASKS, (),
        {'lemon': (Source('Reconstruct Lemon geometry', f'{LEMON_SCENE}/reconstruct.py'),
                   Source('Render the Lemon scene', f'{LEMON_SCENE}/render.py')),
         'red': (Source('Fit Red and bowl geometry', f'{RED_SCENE}/scene_fit.py'),
                 Source('Replay Red trajectories', f'{RED_SCENE}/replay_block.py')),
         'stack': (Source('Fit Stack geometry', f'{STACK_SCENE}/stack_geometry.py'),
                   Source('Replay Stack trajectories', f'{STACK_SCENE}/replay_stack.py'))},
        ('sim',), 'recorded',
    ),
    'sim-data': Workflow(
        'Simulation training data preparation',
        'Build training observations from physical replays and prepare the ARX R5 Setting 2 data.',
        TASKS, (),
        {'lemon': (Source('Lemon physical replay and observations', f'{PAIRED}/lemon_data.py'),
                   Source('Prepare Lemon ARX R5 Setting 2 replays', f'{SETTING2}/lemon/scripts/prepare_lemon_setting2_arx.py')),
         'red': (Source('Red physical replay observations', f'{PAIRED}/red_data.py'),
                 Source('Prepare Red ARX R5 Setting 2 replays', f'{SETTING2}/red/scripts/prepare_red_arx_setting2.py')),
         'stack': (Source('Stack physical replay observations', f'{PAIRED}/stack_data.py'),
                   Source('Prepare Stack ARX R5 Setting 2 replays', f'{SETTING2}/stack/scripts-v1/prepare_stack_setting2_arx.py'))},
        ('sim',), 'recorded',
    ),
    'sim-train': Workflow(
        'Simulation policy training',
        'Train Setting 2 policies on packed observations rendered from simulation replays.',
        TASKS,
        (Source('Paired training stage', f'{PAIRED}/train_stage.py'),
         Source('Setting 2 training entry', f'{SETTING2}/scripts/train_setting2_arx.py')),
        {}, ('train',), 'sim-manifest',
    ),
    'sim-eval': Workflow(
        'Cross-embodiment simulation evaluation',
        'Evaluate frozen policies with the selected arm, test bank, and camera condition.',
        TASKS,
        (Source('Setting 2 campaign orchestration', f'{SETTING2}/scripts/run_setting2_arx_campaign.py'),),
        {'lemon': (Source('Lemon evaluation shard', f'{SETTING2}/lemon/scripts/eval_setting2_lemon.py'),),
         'red': (Source('Red evaluation shard', f'{SETTING2}/red/scripts/eval_setting2_red.py'),),
         'stack': (Source('Stack evaluation shard', f'{SETTING2}/stack/scripts-v1/eval_setting2_stack.py'),)},
        ('sim',), 'evaluation',
    ),
    'hybrid-train': Workflow(
        'Recorded HEAD with simulated RIGHT training',
        'Pair recorded HEAD images with the time-aligned MuJoCo RIGHT view. The archived hybrid runs cover Lemon and Red.',
        ('lemon', 'red'), (),
        {'lemon': (Source('Pair original HEAD and rendered RIGHT', f'{LEMON_HYBRID}/prepare_hybrid.py'),
                   Source('Finish paired observations', f'{LEMON_HYBRID}/finish_hybrid_views.py'),
                   Source('Train the RGB or RGB-D hybrid policy', f'{LEMON_HYBRID}/train_hybrid.py')),
         'red': (Source('Pair measured HEAD and rendered RIGHT', f'{RED_HYBRID}/prepare_red_hybrid.py'),
                 Source('Finish paired observations', f'{RED_HYBRID}/finish_red_hybrid.py'),
                 Source('Train the RGB-D hybrid policy', f'{RED_HYBRID}/train_red_hybrid.py'))},
        ('sim', 'train'), 'recorded',
    ),
}
