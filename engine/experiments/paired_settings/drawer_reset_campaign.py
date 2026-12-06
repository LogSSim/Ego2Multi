"""Repeat completed one-frame Drawer baseline cells with the ten-frame initialization."""
import fcntl
from pathlib import Path
import sys
import time

from campaign import start
from settings import ARMS, CONDITIONS, OUT, read, write


def main():
    live = {}
    failures = {}
    while True:
        done = []
        candidates = []
        for key,(proc,gpu) in list(live.items()):
            status = proc.poll()
            if status is not None:
                del live[key]
                if status:
                    failures[key] = status
        for setting in ('free','four'):
            for arm in ARMS:
                for condition in CONDITIONS:
                    key = '_'.join((setting,arm,condition))
                    path = Path('drawer')/setting/arm/'humanego'/condition/'000-100'
                    original = OUT/'evaluation'/path
                    corrected = OUT/'drawer_reset10'/path
                    if (corrected/'receipt.json').is_file():
                        assert read(corrected/'summary.json')['humanego_init_frames']==10
                        done.append(key)
                    elif (original/'receipt.json').is_file():
                        if read(original/'summary.json').get('humanego_init_frames')==10:
                            done.append(key)
                        elif key not in live and key not in failures:
                            candidates.append((key,setting,arm,condition))
        used = {gpu for proc,gpu in live.values()}
        for (key,setting,arm,condition),gpu in zip(candidates,[i for i in range(4) if i not in used]):
            command=['eval_pair.py','drawer',setting,arm,'humanego',condition,'--repeat-drawer-init']
            live[key]=(start('reset10_'+key,command,gpu,'drawer_paper'),gpu)
        write(OUT/'drawer_reset_status.json',dict(ten_frame_cells=len(done),live={k:p.pid for k,(p,_) in live.items()},failed=failures))
        if len(done)==32 and not live:return
        for key in list(failures):
            retry = OUT/'retry'/('reset10_'+key)
            if retry.exists():retry.unlink();del failures[key]
        time.sleep(10)

if __name__=='__main__':
    with (OUT/'drawer_reset10.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

