"""Transfer scheduling ownership while all H20 training and evaluation workers continue."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from settings import *
pid=int(sys.argv[1]); original=Path('/proc')/str(pid)
assert 'campaign.py' in (original/'cmdline').read_bytes().decode()
os.kill(pid,signal.SIGSTOP)
adopted={}
try:
    state=read(OUT/'campaign_status.json')
    for file in Path('/proc').glob('[0-9]*/stat'):
        try:
            row=file.read_text().split(') ',1)[1].split()
            if int(row[1])!=pid or row[0]=='Z':continue
            jobpid=int(file.parent.name);name=Path(os.readlink(file.parent/'fd/1')).stem
            gpu=int(dict(v.split('=',1) for v in (file.parent/'environ').read_bytes().decode().strip('\0').split('\0') if '=' in v).get('CUDA_VISIBLE_DEVICES',state['live'].get(name,{}).get('gpu',0)))
            adopted[name]=dict(pid=jobpid,birth=row[19],gpu=gpu)
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
    write(OUT/'adopt.json',adopted)
    write(OUT/'limits.json',dict(eval=8,pilot=1,pack=1,train=2))
    os.kill(pid,signal.SIGTERM)
finally:os.kill(pid,signal.SIGCONT)
for _ in range(100):
    if not original.exists():break
    time.sleep(.05)
with (OUT/'logs/campaign_v2.log').open('a') as log:
    proc=subprocess.Popen([sys.executable,'-u',str(CODE/'campaign_v2.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print('adopted',len(adopted),'scheduler',proc.pid)
