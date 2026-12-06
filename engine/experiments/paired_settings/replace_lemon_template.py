"""Rebuild the native lemon dataset with training-only posture templates; retain superseded runs."""
import os,signal,subprocess,sys,time
from pathlib import Path
from settings import CODE,DATA,OUT,read,write

def migrate(pid):
    proc=Path('/proc');owner=proc/str(pid)
    assert str(CODE/'campaign_v2.py') in (owner/'cmdline').read_bytes().decode()
    os.kill(pid,signal.SIGSTOP)
    acquired=False
    try:
        state=read(OUT/'campaign_status.json')['live']
        candidates={v['pid']:k for k,v in state.items()}
        for f in proc.glob('[0-9]*/stat'):
            try:
                if int(f.read_text().split(') ',1)[1].split()[1])==pid:
                    candidates[int(f.parent.name)]=Path(os.readlink(f.parent/'fd/1')).stem
            except (OSError,ValueError,IndexError):continue
        keep={};retiring=[]
        for number,name in candidates.items():
            f=proc/str(number)
            try:
                if Path(os.readlink(f/'fd/1'))!=OUT/'logs'/(name+'.log'):continue
                stat=(f/'stat').read_text().split(') ',1)[1].split()
                if stat[0]=='Z':continue
                env=dict(x.split('=',1) for x in (f/'environ').read_bytes().decode().strip('\0').split('\0') if '=' in x)
                if name.startswith('lemon_four_'):
                    os.kill(number,signal.SIGTERM);retiring.append(number)
                else:
                    keep[name]=dict(pid=number,birth=stat[19],gpu=int(env.get('CUDA_VISIBLE_DEVICES',state.get(name,{}).get('gpu',0))))
            except (OSError,ValueError):continue
        for _ in range(80):
            if all(not (proc/str(n)/'stat').exists() or (proc/str(n)/'stat').read_text().split(') ',1)[1][0]=='Z' for n in retiring):break
            time.sleep(.05)
        for root,entries in [(DATA,['lemon/four']),(OUT,['lemon/four','pilots/lemon/four','evaluation/lemon/four','audit/lemon/four','audit/training/lemon/four.json'])]:
            for path in entries:
                f=root/path;target=root/'superseded_lemon_template'/path
                assert not target.exists()
                if f.exists():
                    target.parent.mkdir(parents=True,exist_ok=True);f.rename(target)
        write(OUT/'adopt.json',keep)
        os.kill(pid,signal.SIGTERM);acquired=True
    finally:
        try:os.kill(pid,signal.SIGCONT)
        except ProcessLookupError:pass
    if acquired:
        for _ in range(80):
            if not owner.exists() or (owner/'stat').read_text().split(') ',1)[1][0]=='Z':break
            time.sleep(.05)
        with (OUT/'logs/campaign_v2.log').open('a') as out:
            new=subprocess.Popen([sys.executable,'-u',str(CODE/'campaign_v2.py')],stdout=out,stderr=out,stdin=subprocess.DEVNULL,start_new_session=True)
        print('Resumed',len(keep),'unaffected workers; superseded',len(retiring),'old template workers; new scheduler',new.pid)
if __name__=='__main__':migrate(int(sys.argv[1]))

