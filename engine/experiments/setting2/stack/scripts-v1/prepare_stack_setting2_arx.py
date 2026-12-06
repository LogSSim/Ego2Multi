"""Replace only the original ALOHA stack replay allocations with physical ARX R5 runs."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


OLD = Path('/opt/ego2multi/workspace/data/humanego/paired_settings_20261202/stack/four')
DATA = Path('/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203/stack/four_arx_r5')
ARMS = ('xarm7', 'arx_r5', 'panda', 'ur5e')
R5 = 'arx_r5'
ASSETS = Path('/opt/ego2multi/workspace/code/HumanEgo/arx_r5_assets_20261201')
EVAL_FIXTURE = Path('/opt/ego2multi/workspace/others/humanego/free_setting1_red_stack_retest_20261203/stack/arx_region_bank/placements.json')
MOUNT_M = (-.65, .46, .14)
SOURCE = None
ENGINE = None


def make_rig(episode, robot, sensors=False):
    import mujoco
    import numpy as np
    from arx_r5 import register

    if robot != R5:
        raise ValueError(f'Unexpected rebuild of existing native records: {robot}')
    register(ASSETS)
    scene = SOURCE / 'replay' / episode
    path = DATA / 'models' / R5 / f'{episode}.mjb'
    if path.is_file():
        model = mujoco.MjModel.from_binary_path(str(path))
    else:
        model = ENGINE.native_model(scene, robot, ASSETS, ENGINE.OFFSET, np.asarray(MOUNT_M))
        temporary = path.with_suffix('.partial')
        mujoco.mj_saveModel(model, str(temporary), None)
        temporary.replace(path)
    if model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
        raise ValueError(f'Compiled ARX model has contacts disabled: {episode}')
    setup = ENGINE.scene_cameras(scene, ENGINE.CAL, ENGINE.SCENE / 'reconstruction.json') if sensors else None
    return ENGINE.NativeStackRig(scene, robot, model, setup)


def open_r5_paper_env(config, name, source):
    """Open the exact training-capture native R5 model used by a Marker H5 replay."""
    global ENGINE, SOURCE
    import numpy as np
    import stack_data as engine

    ENGINE, SOURCE = engine, engine.RUN
    if source.attrs['robot'] != R5:
        raise ValueError(f'Expected R5 paper replay, got {name}')
    episode = source.attrs['source_episode']
    model = DATA / 'models' / R5 / f'{episode}.mjb'
    if not model.is_file():
        raise FileNotFoundError(model)
    env = make_rig(episode, R5, sensors=True)
    if env.model.nq != source['qpos'].shape[1]:
        env.close()
        raise ValueError(f'R5 HumanEgo qpos does not fit the physical training model: {name}')

    def set_board(board):
        env.set_texture(env.tabletop.texture_for(np.asarray(board)))

    env.set_board = set_board
    return env


def arm_token(ict, mask, robot):
    if robot != R5:
        raise ValueError('Only the R5 replay data should be newly tokenized')
    ict[6] = 0.
    ict[6, 0] = 5.
    ict[6, 1 + ARMS.index(robot)] = 1.
    ict[6, -1] = -1.
    mask[6] = True


def initialize():
    global ENGINE, SOURCE
    import numpy as np
    import stack_data as engine

    ENGINE, SOURCE = engine, engine.RUN
    if not DATA.is_relative_to('/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203'):
        raise ValueError('ARX training root must be isolated from the frozen historical dataset')
    original = engine.read(OLD / 'replays.json')
    replacement = [row for row in original if row['robot'] == 'aloha2']
    retained = [row for row in original if row['robot'] != 'aloha2']
    slots = Counter((row['robot'], row['role']) for row in original)
    if len(original) != 384 or len(replacement) != 96 or len(retained) != 288 or not all(row['success'] for row in original):
        raise ValueError('Unexpected official native replay allocations')
    if any(slots[robot, role] != n for robot in ('xarm7', 'aloha2', 'panda', 'ur5e')
           for role, n in (('train', 80), ('validation', 16))):
        raise ValueError('Previous four-arm training allocation was not balanced')
    held_out = engine.read(EVAL_FIXTURE)
    mounts = held_out['native_models'][R5].values()
    if any(tuple(row['mount_xyz_m']) != MOUNT_M or
           not np.array_equal(np.asarray(row['source_offset_tcp_m']), engine.OFFSET) for row in mounts):
        raise ValueError('Stack ARX training mount/offset differs from the certified native evaluation fixture')
    sources = {r['source_episode'] for r in replacement}
    if len(sources) != 46 or sources & set(held_out['source_captures']):
        raise ValueError('ARX training or validation replays overlap a held-out capture')
    for episode in sources:
        if not (SOURCE / 'actions' / episode / 'actions_marker_ours.npz').is_file():
            raise ValueError(f'Stack source actions missing for {episode}')
        if not (SOURCE / 'replay' / episode / 'scene.xml').is_file():
            raise ValueError(f'Stack source scene missing for {episode}')
    engine.ROOT = DATA
    engine.make_rig = make_rig
    engine.arm_token = arm_token
    for directory in ('physics', 'marker', 'models/arx_r5'):
        (DATA / directory).mkdir(parents=True, exist_ok=True)
    return original, replacement, retained


def original_records_by_id(replacement):
    records = ENGINE.read(ENGINE.INPUT / 'receipts.json')
    for row in replacement:
        record = records[row['id']]
        if (record['source_episode'] != row['source_episode'] or
                record['initial_red_xyz_m'][:2] != row['red_spawn_xy_m'] or
                record['initial_green_xyz_m'][:2] != row['green_spawn_xy_m']):
            raise ValueError(f"Original source trace layout mismatch: {row['id']}")
    return records


def physics(replacement, workers):
    source_records = original_records_by_id(replacement)
    jobs = defaultdict(list)
    for row in replacement:
        name = row['id']
        jobs[row['source_episode']].append((row['index'], name, row['role'], source_records[name]))
    result = {}
    with ProcessPoolExecutor(workers) as pool:
        todo = {pool.submit(ENGINE.group_physics, (R5, ep, rows)): ep for ep, rows in jobs.items()}
        for completed in as_completed(todo):
            batch = completed.result()
            result.update({r['id']: r for r in batch})
            print('R5 Stack replay', todo[completed], len(result), 'of', len(replacement),
                  sum(r['success'] for r in result.values()), 'passed', flush=True)
    ENGINE.write(DATA / 'replays_arx_r5.json', list(result.values()))
    failures = [row['id'] for row in result.values() if not row['success']]
    if len(result) != 96 or failures:
        print('R5 requires replay repair', failures, flush=True)
        return
    for prior in replacement:
        new = result[prior['id']]
        for field in ('role', 'index', 'source_episode', 'red_spawn_xy_m', 'green_spawn_xy_m'):
            if new[field] != prior[field]:
                raise ValueError(f'ARX replay altered original allocation field {field}: {new["id"]}')
        trace = DATA / 'physics' / f'{new["id"]}.npz'
        if ENGINE.sha(trace) != new['trace_sha256']:
            raise ValueError(f'ARX physical trace changed: {trace}')
    print('R5 Stack physical bank complete; all 80 train +16 validation passed', flush=True)


def ensure_link(target, source):
    if not source.exists():
        raise FileNotFoundError(source)
    try:
        target.symlink_to(source, target_is_directory=source.is_dir())
    except FileExistsError:
        if not target.is_symlink():
            raise ValueError(f'Retained archive path is not a link: {target}') from None
        if target.resolve() != source.resolve():
            raise ValueError(f'Unexpected inherited archive link: {target}') from None


def repair_one(row, seed_rows):
    import numpy as np

    episode, name = row['source_episode'], row['id']
    rig = make_rig(episode, R5)
    folder = SOURCE / 'replay' / episode
    initial = ENGINE.initial_pose(folder)
    actions = ENGINE.source_actions(SOURCE / 'actions' / episode / 'actions_marker_ours.npz')
    course = ENGINE.source_course(actions)
    case = {key: row[key] for key in ('index', 'red_spawn_xy_m', 'green_spawn_xy_m')}
    postures = []
    for seed in seed_rows:
        with np.load(DATA / 'physics' / f"{seed['id']}.npz") as trace:
            state = trace['qpos'][0]
        rig.set_qpos(state)
        postures.append((seed['id'], state[rig.controller.qpos].copy(), rig.hand_pose(rig.data).copy()))
    trials = []
    for i in range(14):
        seed, joints, pose = postures[i % len(postures)]
        yaw = (0., 0., 0., .12, -.12, .25, -.25)[i % 7]
        trials.append(('retarget_short', seed, joints, initial if i < len(postures) else pose, yaw))
    # A square cube supports either face pair. Preserve the measured object
    # pose and use its equivalent approach axes only inside the planner.
    for yaw in (0., -np.pi / 2, np.pi / 2, np.pi):
        for seed, joints, pose in postures:
            trials.append(('known_pose_alternate_face', seed, joints, pose, yaw))
    try:
        old_yaw = rig.meta['yaw_rad']['red']
        for i, (mode, seed, joints, start, yaw) in enumerate(trials):
            rig.controller.reset_q = joints.copy()
            try:
                if mode == 'retarget_short':
                    trial = ENGINE.retarget(rig, case, start, ENGINE.OFFSET, course, yaw_delta=yaw,
                                           dwell=12, short_course=True)
                else:
                    rig.meta['yaw_rad']['red'] = old_yaw + yaw
                    try:
                        trial = ENGINE.known_pose_trial(rig, case, start, ENGINE.OFFSET)
                    finally:
                        rig.meta['yaw_rad']['red'] = old_yaw
                score = ENGINE.row_from_trial(rig, trial)
            except (RuntimeError, ValueError):
                continue
            if not score['success'] or trial.data.warning.number.any():
                continue
            path = DATA / 'physics' / f'{name}.npz'
            temporary = path.with_suffix('.repair.npz')
            np.savez_compressed(temporary, qpos=trial.pose_trace, commands=trial.actions)
            temporary.replace(path)
            row.update(success=True, trace_sha256=ENGINE.sha(path), lift_mm=score['max_lift_mm'],
                       stable_release_s=score['stable_release_s'],
                       training_repair=dict(method=mode, attempt=i, yaw_delta_rad=yaw,
                                            seed_training_replay=seed, initial_tcp=start.tolist()))
            ENGINE.write(DATA / 'physics' / f'{name}.json', row)
            return row
        return row
    finally:
        rig.close()


def repair(replacement, workers):
    archive = dict((r['id'], r) for r in ENGINE.read(DATA / 'replays_arx_r5.json'))
    rows = [ENGINE.read(DATA / 'physics' / f"{row['id']}.json") for row in replacement]
    approved = sorted((r for r in rows if r['role'] == 'train' and r['success']), key=lambda r: r['id'])
    seeds = approved[::max(1, len(approved) // 4)][:4]
    missing = [r for r in rows if not r['success']]
    with ProcessPoolExecutor(workers) as pool:
        todo = [pool.submit(repair_one, row, seeds) for row in missing]
        for result in as_completed(todo):
            row = result.result()
            print('R5 same-layout repair', row['id'], row['success'], row.get('training_repair'), flush=True)
    merged = [ENGINE.read(DATA / 'physics' / f"{row['id']}.json") for row in replacement]
    if set(archive) != {row['id'] for row in merged}:
        raise ValueError('ARX repair changed the recorded replacement allocations')
    ENGINE.write(DATA / 'replays_arx_r5.json', merged)
    print('R5 repaired total', sum(r['success'] for r in merged), '/', len(merged), flush=True)


def render_r5_shards(here, workers, per_task=None):
    import h5py

    jobs = defaultdict(list)
    counts = {}
    for row in here:
        trace = DATA / 'physics' / f"{row['id']}.npz"
        if ENGINE.sha(trace) != row['trace_sha256']:
            raise ValueError(f'Mutated verified R5 replay {trace}')
        path = DATA / 'marker' / f"{row['id']}.h5"
        if path.is_file():
            with h5py.File(path) as h5:
                if h5.attrs['robot'] != R5 or h5.attrs['trace_sha256'] != row['trace_sha256']:
                    raise ValueError(f'Existing R5 render belongs to a different physical trace: {path}')
                counts[row['id']] = len(h5['frames'])
        else:
            jobs[row['source_episode']].append(row)
    slices = []
    for episode, records in jobs.items():
        chunk = per_task or len(records)
        slices.extend((episode, records[i:i + chunk]) for i in range(0, len(records), chunk))
    if not slices:
        return counts
    with ProcessPoolExecutor(workers) as pool:
        todo = {pool.submit(ENGINE.group_render, (R5, ep, rows)): ep for ep, rows in slices}
        for completed in as_completed(todo):
            counts.update(completed.result())
            print('R5 Stack RGB-D render', todo[completed], len(counts), 'of', len(here), flush=True)
    return counts


def render(original, replacement, retained, workers):
    import h5py
    import numpy as np

    here = ENGINE.read(DATA / 'replays_arx_r5.json')
    by_id = {r['id']: r for r in here}
    if set(by_id) != {row['id'] for row in replacement} or any(not r['success'] for r in here):
        raise ValueError('Cannot build the four-arm dataset until every original ARX allocation is physically valid')
    counts = render_r5_shards(here, workers)
    if set(counts) != set(by_id):
        raise ValueError('ARX render missed an original allocation')
    matrices = {}
    for row in here:
        name = row['id']
        path = DATA / 'marker' / f'{name}.h5'
        with h5py.File(path) as h5:
            if h5.attrs['robot'] != R5 or h5.attrs['trace_sha256'] != row['trace_sha256']:
                raise ValueError(f'R5 renderer provenance mismatch for {name}')
            ict, mask = h5['ict'][:, :, 6], h5['mask'][:, :, 6]
            expected = np.zeros(ict.shape[-1], dtype=ict.dtype)
            expected[[0, 2, -1]] = [5., 1., -1.]
            if not np.all(ict == expected) or not mask.all() or len(h5['frames']) != counts[name]:
                raise ValueError(f'R5 token or window assignment changed for {name}')
        matrices[name] = ENGINE.sha(path)
    manifest_path = OLD / 'marker' / 'manifest.json'
    manifest = ENGINE.read(manifest_path)
    for row in retained:
        name = row['id']
        for relative in (f'physics/{name}.json', f'physics/{name}.npz', f'marker/{name}.h5'):
            ensure_link(DATA / relative, OLD / relative)
    for arm in ARMS:
        if arm != R5:
            ensure_link(DATA / 'models' / arm, OLD / 'models' / arm)
    retained_ids = {row['id'] for row in retained}
    merged = [row if row['id'] in retained_ids else by_id[row['id']] for row in original]
    if Counter((r['robot'], r['role']) for r in merged) != Counter(
        {(arm, role): n for arm in ARMS for role, n in (('train', 80), ('validation', 16))}
    ):
        raise ValueError('Rebuilt Stack dataset is not 80 train / 16 validation per native body')
    model_files = {row['source_episode']: str(DATA / 'models' / R5 / f"{row['source_episode']}.mjb") for row in here}
    ENGINE.write(DATA / 'arx_models.json', {
        ep: dict(path=file, sha256=ENGINE.sha(file), source_scene_sha256=ENGINE.sha(SOURCE / 'replay' / ep / 'scene.xml'))
        for ep, file in model_files.items()
    })
    ENGINE.write(DATA / 'replays.json', merged)
    ENGINE.write(DATA / 'replacement_proof.json', dict(
        source_replays_sha256=ENGINE.sha(OLD / 'replays.json'), source_manifest_sha256=ENGINE.sha(manifest_path),
        retained_count=len(retained), replacement_count=len(here), heldout_capture_overlap=[],
        arx_rendered_h5_sha256=matrices, arx_model_index=str(DATA / 'arx_models.json'),
    ))
    manifest.update(robots=list(ARMS), arm_identity_vocab=list(ARMS),
                    counts=dict(manifest['counts'], **counts),
                    merged_from_native_manifest_sha256=ENGINE.sha(manifest_path),
                    replacement_proof_sha256=ENGINE.sha(DATA / 'replacement_proof.json'))
    ENGINE.write(DATA / 'marker' / 'manifest.json', manifest)
    print('Stack Setting 2 R5 dataset complete', DATA / 'marker' / 'manifest.json', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('physics', 'repair', 'render_partial', 'render_repaired', 'render'))
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('Worker count must be positive')
    original, replacement, retained = initialize()
    if args.stage == 'physics':
        physics(replacement, args.workers)
    elif args.stage == 'repair':
        repair(replacement, args.workers)
    elif args.stage == 'render_partial':
        here = [ENGINE.read(p) for row in replacement
                if (p := DATA / 'physics' / f"{row['id']}.json").is_file()]
        render_r5_shards([r for r in here if r['success']], args.workers)
    elif args.stage == 'render_repaired':
        here = ENGINE.read(DATA / 'replays_arx_r5.json')
        render_r5_shards([r for r in here if 'training_repair' in r], args.workers, per_task=2)
    else:
        render(original, replacement, retained, args.workers)


if __name__ == '__main__':
    main()
