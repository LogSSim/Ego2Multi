"""Embodiment encoding shared by Lemon Setting 2 data and evaluation."""

ROBOTS = ("xarm7", "arx_r5", "panda", "ur5e")
CONDITIONING = "native_arm_one_hot_v1"
TOKEN_SLOTS = {robot: slot for slot, robot in enumerate(ROBOTS, start=1)}


def arm_token(state, mask, robot):
    state[6] = 0
    state[6, 0] = 5
    state[6, TOKEN_SLOTS[robot]] = 1
    state[6, 19] = -1
    mask[6] = True
