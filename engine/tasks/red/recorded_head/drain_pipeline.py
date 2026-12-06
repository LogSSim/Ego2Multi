"""Let the active per-episode work finish before changing GPU concurrency."""
import json
import os
from pathlib import Path
import signal
import sys
import time

out,code=map(Path,sys.argv[1:3])
pid=int((out/"pipeline.pid").read_text())
proc=Path(f"/proc/{pid}")
expected=str(code/"h20_pipeline.py").encode()
argv=(proc/"cmdline").read_bytes().split(b"\0")
assert (expected in argv or b"./h20_pipeline.py" in argv and (proc/"cwd").resolve()==code)
assert os.getpgid(pid)==pid
def status():
    return json.loads((out/"pipeline_status.json").read_text())
def children():
    result=set()
    for task in (proc/"task").glob("[0-9]*"):
        try:
            result.update(map(int,(task/"children").read_text().split()))
        except FileNotFoundError:
            continue
    return result

deadline=time.monotonic()+510
while time.monotonic()<deadline:
    before=status()
    if before["unpacking"]:
        time.sleep(2)
        continue
    os.kill(pid,signal.SIGSTOP)
    active=status()
    if active["unpacking"]:
        os.kill(pid,signal.SIGCONT)
        time.sleep(2)
        continue
    break
else:
    raise TimeoutError("No idle unpack interval")
terminated=False
try:
    old_workers=children()
    print(f"Draining {len(old_workers)} active worker processes for {list(active['preparing'])}",flush=True)
    while time.monotonic()<deadline:
        live=[]
        for child in old_workers:
            p=Path(f"/proc/{child}/stat")
            try:
                flag=p.read_text().rsplit(")",1)[1].split()[0]
            except FileNotFoundError:
                continue
            if flag!="Z":
                live.append(child)
        if not live:
            break
        time.sleep(2)
    else:
        raise TimeoutError("Existing preparation did not finish promptly")
    os.killpg(pid,signal.SIGTERM)
    terminated=True
finally:
    try:
        os.kill(pid,signal.SIGCONT)
    except ProcessLookupError:
        pass
if terminated:
    for _ in range(25):
        try:
            if (proc/"stat").read_text().rsplit(")",1)[1].split()[0]=="Z":
                break
        except FileNotFoundError:
            break
        time.sleep(.2)
    else:
        raise RuntimeError("Original pipeline is still running")
    print("Pipeline drained",flush=True)
