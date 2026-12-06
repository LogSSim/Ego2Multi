"""Run the unmodified Lemon Flow Matching loop with one gripper identity."""
import inspect

import train_embodiment_camera as lemon


def main():
    if lemon.train_one_epoch.__module__ != "training.FlowMatchingTrainer":
        raise RuntimeError("This run requires the original HumanEgo Flow Matching training step")
    print("Lemon runner", lemon.__file__, flush=True)
    print("HumanEgo objective", inspect.getsourcefile(lemon.train_one_epoch), flush=True)
    lemon.ARM_NAMES = ("free_gripper",)
    lemon.EMBODIMENT_CONDITIONING = "free_gripper_one_hot_v1"
    lemon.main()


if __name__=="__main__":
    main()
