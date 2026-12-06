from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import launch_grasp_control as benchmark

benchmark.out=Path("/opt/ego2multi/workspace/others/humanego/lemon_grasp_control_retry_rigid_20261130")
if __name__=="__main__":
    gate=benchmark.qualify()
    benchmark.out.mkdir()
    benchmark.out.joinpath("logs").mkdir()
    benchmark.write(benchmark.out/"qualification.json",gate)
    keys=[("xarm7","rigid",view) for view in benchmark.variants]
    with ThreadPoolExecutor(max_workers=2) as pool:
        records=list(pool.map(benchmark.evaluate,keys))
    benchmark.write(benchmark.out/"execution.json",records)
    sys.exit(any(r["returncode"]!=0 for r in records))
