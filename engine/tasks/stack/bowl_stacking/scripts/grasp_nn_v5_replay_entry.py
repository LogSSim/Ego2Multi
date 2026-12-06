#!/usr/bin/env python3
"""Select the grasp nn_v5 RGB package in the existing remote replay app."""
from __future__ import annotations

from pathlib import Path
import sys


def main(argv=None):
    bundle = Path(__file__).resolve().parent
    policy_root = bundle.parent
    required = [policy_root / 'run_policy_replay.py',
                policy_root / 'humanego_policy/policy_deployment.py']
    if not all(path.is_file() for path in required):
        raise SystemExit('Place this release under /home/operator/Ego/policy beside the existing replay app.')
    sys.path.insert(0, str(policy_root))
    from humanego_policy.policy_deployment import PROFILES
    PROFILES['nn_v5'] = dict(bundle=bundle,
                             calibration=bundle / 'calibration/deployment.json',
                             label='ACT · grasp nn_v5 RGB')
    import run_policy_replay
    arguments = sys.argv[1:] if argv is None else list(argv)
    if '--policy' in arguments or any(arg.startswith('--policy=') for arg in arguments):
        raise SystemExit('This entry selects nn_v5; use run_policy_replay.py for other profiles.')
    return run_policy_replay.main(['--policy', 'nn_v5', *arguments])


if __name__ == '__main__':
    main()
