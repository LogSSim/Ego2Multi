"""Known native-arm identity for the shared marker-frame policy."""
import numpy as np

EMBODIMENT_CONDITIONING = "native_arm_one_hot_v1"
ARM_NAMES = ("xarm7", "aloha2", "panda", "ur5e")
ARM_SLOT = 6
RIGHT_RGBD_POSE = "right_aligned_depth_center_v1"
NATIVE_VIEW_LAYOUTS = ("fix", "fix_right")
RGBD_VIEW_LAYOUTS = (*NATIVE_VIEW_LAYOUTS, "fix_right_masked", "fix_right_front_dropout")
RGBD_DUAL_VIEW_PROBABILITIES = (.60, .25, .15)


def add_arm_token(ict, mask, robot):
    if mask[ARM_SLOT]:
        raise ValueError("Native arm slot is already occupied")
    conditioned, visible = ict.copy(), mask.copy()
    conditioned[ARM_SLOT] = 0.
    conditioned[ARM_SLOT, 0] = 5.
    conditioned[ARM_SLOT, 1 + ARM_NAMES.index(robot)] = 1.
    conditioned[ARM_SLOT, -1] = -1.
    visible[ARM_SLOT] = True
    return conditioned, visible
