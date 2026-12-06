"""Commit a restored original episode after a complete independent checksum pass."""
import argparse
import json
from pathlib import Path

from original_hash_evidence import original_hashes
from transport import validate_originals

p=argparse.ArgumentParser(description=__doc__)
for arg in ("raw","out"):
    p.add_argument("--"+arg,type=Path,required=True)
p.add_argument("--episode",required=True)
a=p.parse_args()
spec=json.loads((a.out/"transfer/inventory.json").read_text())["episodes"][a.episode]
head=json.loads((a.out/"head_input"/a.episode/"head_verified.json").read_text())
head["hashes"]=original_hashes(a.out,a.episode,spec,head["hashes"])
partial=a.raw/".incoming"/a.episode
final=a.raw/a.episode
record=a.out/"transfer"/(a.episode+".verified.json")
if not final.exists():
    validate_originals(partial,head,spec,None)
    partial.rename(final)
    validate_originals(final,head,spec,record,rehash=False)
else:
    validate_originals(final,head,spec,record)
print(a.episode,"all five original file hashes verified",flush=True)
