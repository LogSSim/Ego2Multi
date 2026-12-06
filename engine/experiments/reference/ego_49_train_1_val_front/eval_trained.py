"""Evaluate each trained front-only checkpoint and freeze it for native testing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from itertools import product
import time

from select49 import read, write
from setting2000 import OUT as ORIGINAL, CONDITIONS, ROBOTS, TASKS
from sweep import OUT, run


def save(stored, errors, gates, complete):
    cells = []
    for task, body, cond in product(TASKS, ("free", *ROBOTS), CONDITIONS):
        results = [stored[(task, body, cond, first)] for first in range(0, 100, 20)
                   if (task, body, cond, first) in stored]
        if results:
            hashes = {r["checkpoint_sha256"] for r in results}
            if len(hashes) != 1:
                raise ValueError("Cell contains different trained weights")
            cells.append(dict(task=task, robot=body, condition=cond,
                              trials=sum(r["trials"] for r in results), successes=sum(r["successes"] for r in results),
                              checkpoint_sha256=hashes.pop()))
    write(OUT / "trained_status.json", dict(complete=complete, errors=errors, gates=gates,
          completed_shards=len(stored), cells=cells))
    if cells:
        dest = OUT / "trained_single_rates.csv"
        temp = dest.with_suffix(".partial")
        with temp.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(cells[0]))
            writer.writeheader()
            writer.writerows(cells)
        temp.replace(dest)


def supervisor():
    active, stored, gates, errors = {}, {}, {}, {}
    slots = [gpu for _ in range(9) for gpu in (3, 0, 1, 2)]
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        while True:
            changed = False
            for future, (job, gpu) in list(active.items()):
                if not future.done():
                    continue
                del active[future]
                slots.append(gpu)
                try:
                    stored[job] = future.result()
                except Exception as error:
                    errors["/".join(map(str, job))] = str(error)
                changed = True
            for task in TASKS:
                norm = [(task, "free", "fixed", first) for first in range(0, 100, 20)]
                if task not in gates and all(k in stored for k in norm):
                    old = read(ORIGINAL / f"transfer_gate_{task}.json")
                    count = sum(stored[k]["successes"] for k in norm)
                    gates[task] = dict(single=count, dual=old["counts"]["ours"],
                                       eligible=max(count, old["counts"]["ours"]) >= old["threshold_successes"])
                    changed = True
            ready = [t for t in TASKS if (OUT / "weights" / "final" / t / "verified.json").is_file()]
            for t in set(TASKS) - set(ready):
                exit_path = OUT / (t + "_train.exit")
                if exit_path.is_file():
                    raise RuntimeError(f"{t} training stopped without a verified checkpoint")
            all_free = [(t, "free", c, i) for i in range(0, 100, 20) for c in CONDITIONS for t in ready]
            all_native = [(t, r, c, i) for i, c, r, t in product(range(0, 100, 20), CONDITIONS, ROBOTS, ready)
                          if gates.get(t, {}).get("eligible")
                          and all((t, "free", k, j) in stored for k, j in product(CONDITIONS, range(0, 100, 20)))]
            reserved = {job for job, gpu in active.values()}
            waiting = (k for k in [*all_free, *all_native] if k not in stored and k not in reserved
                       and "/".join(map(str, k)) not in errors)
            for gpu in list(slots):
                job = next(waiting, None)
                if job is None:
                    break
                t, r, c, i = job
                slots.remove(gpu)
                future = pool.submit(run, gpu, (t, "trained_front", c, i), None if r == "free" else r)
                active[future] = (job, gpu)
            if len(ready) == len(TASKS) and not active:
                if errors:
                    save(stored, errors, gates, False)
                    raise RuntimeError(f"{len(errors)} failed shards")
                expected = 60 + sum(v["eligible"] for v in gates.values()) * 80
                if len(gates) != len(TASKS) or len(stored) != expected:
                    raise RuntimeError(f"Incomplete sweep: {len(stored)}/{expected}")
                save(stored, errors, gates, True)
                return
            if changed or not (OUT / "trained_status.json").exists():
                save(stored, errors, gates, False)
            time.sleep(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        with ThreadPoolExecutor(max_workers=12) as pool:
            jobs = [pool.submit(run, k % 4, (t, "front", "fixed", 0), r, 2)
                    for k, (t, r) in enumerate(product(TASKS, ROBOTS))]
            for future in jobs:
                future.result()
    else:
        with (OUT / "trained_evaluation.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervisor()
