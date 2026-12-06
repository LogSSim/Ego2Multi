"""Run one H20 stage with its recorded experiment dependencies and bounded CPU pools."""
import json
import os
from pathlib import Path
import sys

mode, gpu, *command = sys.argv[1:]
here = Path(__file__).resolve().parent
code = here.parent
arch = Path('/opt/ego2multi/workspace/others/humanego/stack_drawer_new_demos_20261202')
stack = code/'stack_blocks_20261201'
red = code/'red_block_bowl_flowmatching_20261130'
base = json.loads((arch/'stack_blocks/experiment.json').read_text())
prior = code/arch.name/'front_priority_conditions'
tasks = mode.split('_')
human = 'paper' in tasks or ('drawer' in tasks and 'train' not in tasks)
paths = [here]
if 'drawer' in tasks:
    paths += [prior/'drawer',code/arch.name/'drawer',code/'drawer_20261201',code/'repo/preprocess']
if 'stack' in tasks:
    paths += [prior/'stack_blocks/native',prior/'stack_blocks',stack/'native_adaptation']
if 'red' in tasks:
    paths += [red/'native_four_20261201', red/'sr100_20261201', red]
paths += [code/'ego_100_1_replay_20261202',code/'ego_49_1_20261202',code/'ego_49_1_2000ep_20261202',code/'ego_49_1_replay_retest_20261202',code/'ego_49_1_front_20261202',code/'matched_humanego_replay_20261202']
other = base['paper_path' if human else 'prep_path'].split(':')
if human:
    paths = [here, prior/'stack_blocks/native'] + [p for p in other if 'upstream' in p] + paths
environment = dict(os.environ, HUMANEGO_PAIRED_RUNTIME='1', PYTHONPATH=':'.join(dict.fromkeys(str(x) for x in [*paths,*other])), MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                      MUJOCO_EGL_DEVICE_ID='0', CUDA_VISIBLE_DEVICES=str(gpu),
                      LP_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                      PYTHONUNBUFFERED='1', WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false')
# Keep CPU physics and EGL on the sim environment, training uses its known torch environment.
runtime = base['train' if 'train' in tasks else 'sim']
os.execve(runtime, [runtime,'-u',*command],environment)
