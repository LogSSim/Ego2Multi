"""Verify the paired trials and export success rates, lift rates and paired contrasts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from replay_dataset import write_json


def save_csv(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    evaluation=root/"evaluation"
    summary_rows, trial_rows, pairs = [],[],[]
    results={}
    reset_pairing={}
    fruit_init={}
    configs={}
    for arm in ("ego_mixed","ego_static","mixed","static","right","wrist"):
        path=root/"train"/arm
        config=json.loads((path/"config.json").read_text())
        status=json.loads((path/"status.json").read_text())
        digest=hashlib.sha256((path/"policy.pt").read_bytes()).hexdigest()
        assert status["sha256"]==digest and status["state"]=="complete"
        configs[arm]=dict(config=config,status=status)
        lays=[arm] if arm in ("right","wrist") else ["fix","right","wrist","fix_right","fix_wrist"]
        for layout in lays:
            conditions=["fixed","moved"]
            if arm in ("mixed","ego_mixed") and layout in ("fix","fix_right","fix_wrist"):
                conditions.append("fixed_screen")
            for condition in conditions:
                cell=evaluation/arm/layout/condition
                summary=json.loads((cell/"summary.json").read_text())
                trials=json.loads((cell/"trials.json").read_text())
                resets=json.loads((cell/"resets.json").read_text())
                assert len(trials)==len(resets)==summary["trials"]==30 and digest==summary["checkpoint_sha256"]
                assert [t["trial"] for t in trials]==list(range(30))
                assert sum(t["success"] for t in trials)==summary["successes"]
                flags=np.asarray([t["success"] for t in trials],bool)
                key=(arm,layout,condition)
                results[key]=flags
                for t,r in zip(trials,resets):
                    i=t["trial"]
                    assert i==r["trial"] and (not t["success"] or t["lifted"] and t["placed_stable"])
                    np.testing.assert_array_equal(r["initial_xy_m"],t["initial_xy_m"])
                    fid=(t["initial_xy_m"],t["settled_xyz_m"])
                    if i in fruit_init:
                        np.testing.assert_array_equal(fruit_init[i][0],fid[0])
                        np.testing.assert_allclose(fruit_init[i][1],fid[1],atol=1e-10,rtol=0)
                    else:
                        fruit_init[i]=fid
                    match=(condition=="moved",i)
                    calibration=np.array(r["board_est"]) if r["board_est"] is not None else None
                    if match in reset_pairing:
                        truth0,cal0=reset_pairing[match]
                        np.testing.assert_array_equal(r["board_true"],truth0)
                        assert (cal0 is None)==(calibration is None)
                        if calibration is not None:
                            np.testing.assert_allclose(calibration,cal0,atol=1e-8,rtol=0)
                    else:
                        reset_pairing[match]=(r["board_true"],calibration)
                    trial_rows.append(dict(arm=arm,layout=layout,marker=condition,trial=i,
                        lemon_x_m=fid[0][0],lemon_y_m=fid[0][1],marker_x_m=r["board_true"][0][3],
                        marker_y_m=r["board_true"][1][3],marker_yaw_deg=np.rad2deg(np.arctan2(r["board_true"][1][0],r["board_true"][0][0])),
                        calibrated=t["calibrated"],lifted=t["lifted"],placed_stable=t["placed_stable"],success=t["success"],
                        contact=t["two_finger_contact"],max_lift_mm=t["max_lift_mm"],replans=t["replans"]))
                ci=binomtest(int(flags.sum()),len(flags)).proportion_ci(method="wilson")
                summary_rows.append(dict(arm=arm,layout=layout,marker=condition,successes=int(flags.sum()),
                    trials=len(flags),SR=float(flags.mean()),SR_Wilson95_lo=ci.low,SR_Wilson95_hi=ci.high,
                    lifted=summary["lifted"],stable_placements=summary["stable_placements"],calibrated=summary["calibrated"],
                    observations=summary["observation_count"],lemon_valid=summary["lemon_valid"],ring_valid=summary["ring_valid"],
                    median_valid_lemon_error_mm=summary["median_lemon_error_mm"]))
    assert len(summary_rows)==50 and len(trial_rows)==1500
    assert len({(c["status"]["steps"],c["status"]["epoch"],c["config"]["batch"],c["config"]["source_sha256"],
                c["config"]["seed"]) for c in configs.values()})==1
    for arms in (("mixed","static","right","wrist"),("ego_mixed","ego_static")):
        assert len({configs[a]["config"]["data_manifest_sha256"] for a in arms})==1

    def paired(a,b):
        x,y=results[a],results[b]
        gained,lost=int(sum(~x & y)),int(sum(x & ~y))
        pairs.append(dict(reference="/".join(a),comparison="/".join(b),N=len(x),SR_change_pp=100*(y.mean()-x.mean()),
            gained=gained,lost=lost,both_success=int(sum(x&y)),both_failed=int(sum(~x&~y)),
            mcnemar_exact_two_sided=binomtest(gained,gained+lost,.5).pvalue if gained+lost else 1.))
    for mixed in ("ego_mixed","mixed"):
        for condition in ("fixed","moved","fixed_screen"):
            for addition in ("fix_right","fix_wrist"):
                paired((mixed,"fix",condition),(mixed,addition,condition))
            paired((mixed,"fix_wrist",condition),(mixed,"fix_right",condition))
    for layout in ("fix","right","wrist","fix_right","fix_wrist"):
        for condition in ("fixed","moved"):
            paired(("static",layout,condition),("mixed",layout,condition))
            paired(("ego_static",layout,condition),("ego_mixed",layout,condition))
            paired(("ego_mixed",layout,condition),("mixed",layout,condition))
        for arm in ("static","mixed","ego_static","ego_mixed"):
            paired((arm,layout,"fixed"),(arm,layout,"moved"))
    for layout in ("right","wrist"):
        for condition in ("fixed","moved"):
            paired((layout,layout,condition),("mixed",layout,condition))
            paired((layout,layout,condition),("ego_mixed",layout,condition))
    for layout in ("fix","fix_right","fix_wrist"):
        paired(("mixed",layout,"fixed"),("mixed",layout,"fixed_screen"))
        paired(("ego_mixed",layout,"fixed"),("ego_mixed",layout,"fixed_screen"))
    save_csv(root/"success_rates.csv",summary_rows)
    save_csv(root/"paired_trials.csv",trial_rows)
    save_csv(root/"paired_comparisons.csv",pairs)
    write_json(root/"results.json",dict(conditions=summary_rows,pairs=pairs,training=configs,
        protocols=dict(physics_trials=len(trial_rows),distinct_lemon_resets=30,conditions=len(summary_rows)),
        audit=json.loads((root/"audit/audit.json").read_text())))
    return [(r["arm"],r["layout"],r["marker"],r["successes"],r["lifted"]) for r in summary_rows]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    print(summarize(p.parse_args().root))
