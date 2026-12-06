"""Refresh the verified report while native rollouts finish."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from settings import CODE, OUT, read, write


def run():
    report = OUT / 'audit'
    last_fits = last_cells = -1
    while True:
        try:
            status = read(OUT / 'campaign_status.json')
            target = status['evaluated_cells']
            fits = sum(1 for p in OUT.glob('*/*/*/status.json') if read(p).get('state') == 'complete')
            if fits != last_fits or target >= last_cells + 8 or target == 336:
                for name in ['audit_training.py','audit_results.py','audit_observations.py','report_zh.py']:
                    subprocess.run([sys.executable, str(CODE/name)], cwd=CODE, check=True)
                summary = read(report / 'results.json')
                write(report / 'report_status.json', dict(state='verified',rollouts=summary['verified_rollouts'],time_utc=time.time()))
                last_cells, last_fits = target, fits
                if summary['complete']:
                    return
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as e:
            write(report / 'report_status.json',dict(state='audit_error',detail=str(e),time_utc=time.time()))
            print(e,flush=True)
        time.sleep(45)


if __name__ == '__main__':
    with (OUT/'audit/report.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()

