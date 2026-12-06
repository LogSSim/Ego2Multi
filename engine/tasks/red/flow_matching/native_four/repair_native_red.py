"""Complete missing native replay slots from unused layouts in the same split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import prepare_native_red as original


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","test-bank","geometry","scene","calibration","reference-scene","metadata","menagerie","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--robot",choices=original.ARM_NAMES,required=True)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    inputs=(Path(original.__file__),Path(original.__file__).with_name("native_red.py"),a.source/"receipts.json",
            a.test_bank,a.geometry,a.scene/"scene.xml",a.metadata,a.calibration,a.reference_scene)
    identity=hashlib.sha256("".join(original.sha(x) for x in inputs).encode()).hexdigest()
    rows=original.placements(a)
    assigned={}
    for role in original.COUNTS:
        in_role=[(index,candidates) for phase,index,candidates in rows if phase==role]
        used=set()
        missing=[]
        for index,_ in in_role:
            proof=a.out/"receipts"/f"{a.robot}_{role}_{index:03d}.json"
            if proof.exists():
                row=original.load(proof)
                if row["identity"]!=identity:
                    raise ValueError(f"Existing replay has another identity: {proof}")
                used.add(row["layout"])
            else:
                missing.append(index)
        if not missing:
            continue
        lookup=dict(in_role)
        primary={r["name"] for i in missing for r in lookup[i]}
        reserve=[r for _,group in in_role for r in group if r["name"] not in used|primary]
        for pos,index in enumerate(missing):
            choices=[r for r in lookup[index] if r["name"] not in used]
            choices.extend(reserve[pos::len(missing)])
            assigned[role,index]=choices
    work=[(role,index,choices) for (role,index),choices in assigned.items()]
    if not work:
        print(f"All {a.robot} replays already verified",flush=True)
        return
    with ProcessPoolExecutor(a.workers) as pool:
        tasks=[pool.submit(original.shard,a,a.robot,work[i::a.workers],identity)
               for i in range(a.workers) if i<len(work)]
        for task in tasks:
            task.result()
    print(f"Completed {len(work)} missing {a.robot} replay slots",flush=True)


if __name__=="__main__":
    main()
