"""HumanEgo camera bindings for the revised native four-arm training data."""

from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

PAIR = Path("/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202")
LEGACY_RED = Path("/opt/ego2multi/workspace/data/humanego/red_block_bowl_flowmatching_20261130/native_four_20261201/training_views")


@lru_cache(maxsize=None)
def _module(path, name):
    path = Path(path).resolve(strict=True)
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def legacy():
    return _module(str(PAIR / "paired_cameras.py"), "setting2_legacy_paired_cameras")


def camera_from_world(config, name):
    return legacy().camera_from_world(config, name)


def _robot(source):
    name = source.attrs["robot"]
    return name.decode() if isinstance(name, bytes) else str(name)


def open_camera(config, name, source):
    task = config["paired_task"]
    if _robot(source) != "arx_r5":
        original = dict(config, source=str(LEGACY_RED)) if task == "red" else config
        return legacy().open_camera(original, name, source)

    helper = _module(config["r5_paper_helper"], "setting2_r5_" + task)
    if task == "lemon":
        env = helper.r5_rig("arx_r5")
        from eval_humanego_paper import FrontPerception

        assigned = object.__new__(legacy().LemonCamera)
        assigned.env, assigned.model, assigned.data = env, env.model, env.scene.data
        assigned.trial = SimpleNamespace(data=assigned.data, rng=None,
                                         texture=env.table.texture_for(source["board_true"][:]))
        assigned.front = FrontPerception(env, "fixed")
        assigned.camera, assigned.intrinsic, assigned.near = assigned.front.inv_camera, assigned.front.K, .20
        return assigned

    env = helper.open_r5_paper_env(config, name, source)
    if task == "red":
        from evaluate_red_humanego import Front
    elif task == "stack":
        from evaluate_stack_humanego import Front
    else:
        raise ValueError(f"Unsupported task {task}")
    assigned = object.__new__(legacy().BlockCamera)
    assigned.env, assigned.model, assigned.data = env, env.model, env.data
    assigned.trial = SimpleNamespace(data=assigned.data, patch=None, rng=None)
    assigned.front = Front(env, assigned.trial)
    assigned.camera, assigned.intrinsic, assigned.near = assigned.front.camera_from_world, assigned.front.K, .20
    env.set_board(source["board_true"][:])
    return assigned
