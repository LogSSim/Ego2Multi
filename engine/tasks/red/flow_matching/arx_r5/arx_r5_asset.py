"""Native R5 configuration for the existing red-block MuJoCo controller."""
from pathlib import Path

import mujoco
import numpy as np

from embodiment_scene import PREFIX, Robot


R5_NAME = "arx_r5"
R5_XML = Path(__file__).resolve().parent / "arx_model" / "arx_r5_convex_fingers.xml"
R5_JAWS = ("link7", "link8")
R5_SLIDERS = ("gripper_joint", "joint8")
R5_SOURCE = "https://github.com/fiveages-sim/robot-descriptions-arx/tree/b7ae0bea9ab877840dfc9ed238d18b5dcc0469ff/arx5_description"


def register_r5(robots):
    robots[R5_NAME] = Robot(
        str(R5_XML), "base_link", "link6", (1, 0, 0), R5_JAWS,
        tuple(f"joint{i}" for i in range(1, 7)), "gripper_joint", (.044, 0.),
    )


def calibrate_r5_tcp(spec, block_width):
    """Align the policy TCP with the midpoint of the native gripper pads."""
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    opened = data.qpos.copy()
    sliders = [int(model.joint(name).qposadr[0]) for name in R5_SLIDERS]
    data.qpos[sliders] = 0
    mujoco.mj_forward(model, data)
    wrist = data.body("link6")
    pads = np.stack([data.body(name).xpos for name in ("left_pad", "right_pad")])
    pads = (pads - wrist.xpos) @ wrist.xmat.reshape(3, 3)
    forward = np.array([1., 0., 0.])
    lateral = np.array([0., -1., 0.])
    closed_gap = float((pads[1] - pads[0]) @ lateral)
    nominal = (block_width - closed_gap) / 2
    maximum = min(opened[sliders])
    if not 0 < nominal < maximum or abs(closed_gap) > .002:
        raise ValueError("Red-block nominal aperture falls outside the native R5 gripper")
    data.qpos[sliders] = nominal
    mujoco.mj_forward(model, data)
    pads = np.stack([data.body(name).xpos for name in ("left_pad", "right_pad")])
    pads = (pads - wrist.xpos) @ wrist.xmat.reshape(3, 3)
    if not np.isclose((pads[1] - pads[0]) @ lateral, block_width, atol=1e-6, rtol=0):
        raise ValueError("R5 jaw centre spacing does not match the red cube")
    basis = np.column_stack((lateral, forward, np.cross(lateral, forward)))
    return pads.mean(axis=0), basis, opened, data.qpos.copy()


def set_mount(rig, position):
    rig.model.body(PREFIX + rig.robot.base).pos[:] = position
    mujoco.mj_resetData(rig.model, rig.controller.ik_data)
