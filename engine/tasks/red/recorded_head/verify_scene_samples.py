import json,sys
from pathlib import Path
from evaluate_act_sim import scene_template
from replay_block import BlockScene, build_scene, scripted
from new_skill_1118_remote_runtime import write

root,previous=map(Path,sys.argv[1:])
fixture=root/"fixture"
dimensions=scene_template(previous,fixture)
results={}
for p in sorted(root.glob("episode_*.json")):
    episode=p.stem
    dest=root/episode
    build_scene(fixture,dest,json.loads(p.read_text()),dimensions)
    env=BlockScene(dest)
    try:
        run=scripted(env,len(results))
        results[episode]=run.report(env)
    finally:
        env.close()
    r=results[episode]
    print(episode,r["success"],round(r["max_lift_mm"],1),r["placed_stable"],flush=True)
write(root/"simulation_preflight.json",results)
