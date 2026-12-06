"""Link the 21 independently verified originals into the 51-episode dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from transport import json_write


def hash_json(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


p=argparse.ArgumentParser(description=__doc__)
for key in ("old-data","old-out","data","out"):
    p.add_argument("--"+key,type=Path,required=True)
a=p.parse_args()
for path in (a.old_data,a.old_out,a.data,a.out):
    if not path.resolve(strict=True).is_relative_to(Path("/opt/ego2multi/workspace")):
        raise ValueError(f"Unexpected workspace: {path}")
old=json.loads((a.old_out/"transfer/inventory.json").read_text())["episodes"]
new=json.loads((a.out/"transfer/inventory.json").read_text())["episodes"]
full=json.loads((a.out/"transfer/inventory51.json").read_text())["episodes"]
assert len(old)==21 and len(new)==30 and not old.keys() & new.keys()
assert full==dict(old,**new)
verified_path=a.old_out/"verification.json"
verification=json.loads(verified_path.read_text())
assert verification["status"]=="verified" and verification["rehash_verified_files"]==105
inventory={}
for name,spec in old.items():
    source=(a.old_data/name).resolve(strict=True)
    assert source.parent==a.old_data.resolve()
    receipt_path=a.old_out/"transfer"/(name+".verified.json")
    receipt=json.loads(receipt_path.read_text())
    assert receipt["episode"]==name and receipt["frames"]==spec["frames"]
    for label,info in spec["files"].items():
        file=source/label
        assert not file.is_symlink() and file.stat().st_size==receipt["files"][label]["bytes"]==info["bytes"]
    dest=a.data/name
    if not dest.is_symlink() and not dest.exists():
        dest.symlink_to(source,target_is_directory=True)
    if dest.resolve(strict=True)!=source:
        raise ValueError(f"Existing dataset path differs: {dest}")
    inventory[name]=dict(verified_receipt=str(receipt_path),receipt_sha256=hash_json(receipt_path),
                         original_dataset_path=str(source))
json_write(a.out/"transfer/reused_originals.json",dict(episodes=inventory,verification_sha256=hash_json(verified_path)))
print(f"Linked {len(inventory)} verified episode directories",flush=True)
