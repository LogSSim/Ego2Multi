"""Run the previous paired native Lemon fixtures with a verified checkpoint."""
import os

import native_lemon49 as legacy
from setting2000 import verified_checkpoint
from virtual2000 import solve_lemon_ours


def weight(task, method):
    return verified_checkpoint(task, method, phase)[0]


def solve(args, env, reference, locations, checkpoint):
    return solve_lemon_ours(args, env, reference, locations, checkpoint, phase)


if __name__ == "__main__":
    phase = os.environ.get("EGO2000_PHASE", "final")
    legacy.checkpoint = weight
    legacy.solve_ours = solve
    legacy.main()
