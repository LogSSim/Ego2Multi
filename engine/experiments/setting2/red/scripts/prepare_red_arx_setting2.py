"""Build true native ARX Red training trajectories on the existing capture split."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import eval_lemon_transfer_h20 as paired
from eval_red_setting1_retest_v6 import ARX, arx_robot


CORPUS = Path('/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203/red/four_arx_r5')
CALIBRATION_SCRIPTS = Path('/opt/ego2multi/workspace/others/humanego/red_arx_calibration_20261203/scripts')
ARM_ORDER = ('xarm7', 'arx_r5', 'panda', 'ur5e')
COUNTS = {'train': 80, 'validation': 16}
EXPECTED_WINDOWS = 43


@lru_cache(maxsize=1)
def authority():
    import eval_training_region_red as official
    from settings import META

    sys.path.append(str(CALIBRATION_SCRIPTS))
    import eval_red_arx_calibrated_reference as reference
    import red_arx_calibrated_motion as motion
    from prepare_native_red import placements
    from setting49 import RED_BANK

    native = arx_robot(official)
    if native.NativeRedRig.configure_hand is not official.native_red.NativeRedRig.configure_hand:
        raise ValueError('ARX training must use the official Red native controller')
    old = official.base('red', 'four') / 'marker'
    production = paired.read_json(old / 'manifest.json')
    scene = Path(production['prep']['scene'])
    geometry = official.RED_OUT / 'arx_r5_20261201/control/geometry.json'
    raw_geometry = paired.read_json(geometry)
    joints = np.asarray(paired.read_json(geometry.with_name(ARX + '.json'))['reset_joints'])
    source = official.RED_DATA / 'replays_scale_matched'
    raw_split = paired.read_json(official.RED_DATA / 'replays/manifest.json')
    latest = official.OUT / 'lemon_stack_diagnosis_20261203/training_region/red/red100.json'
    evaluation_captures = set(paired.read_json(latest)['source_captures'])
    if evaluation_captures != set(raw_split['held_out']) or scene.name not in raw_split['splits']['train']:
        raise ValueError('Existing Red source split or physical training scene differs from the evaluation exclusions')
    stats = tuple(np.asarray(paired.read_json(META)['dataset_stats']['pos'][key], 'f4') for key in ('mean', 'std'))
    tasks = placements(SimpleNamespace(source=source, test_bank=RED_BANK))
    # Preserve the recorded role and use the production candidate buckets. The current
    # held-out layouts are used only as an exclusion check for revised coordinates.
    latest_xy = np.asarray([r['red_spawn_xy_m'] for r in paired.read_json(latest)['placements']])
    eligible = []
    for role, index, candidates in tasks:
        split_captures = set(raw_split['splits'][role]) - evaluation_captures
        picked = [r for r in candidates if r['episode'] in split_captures and r['role'] == role
                  and np.min(np.linalg.norm(latest_xy - np.asarray(r['initial_red_xyz_m'][:2]), axis=1)) >= .004]
        if not picked:
            raise ValueError(f'No authorized Red train candidate for {role} {index}')
        eligible.append((role, index, picked))
    if len(eligible) != sum(COUNTS.values()):
        raise ValueError('Wrong Red training/validation bucket counts')
    return SimpleNamespace(official=official, native=native, reference=reference, motion=motion, old=old,
                           production=production, scene=scene, geometry=geometry, geo=raw_geometry, joints=joints,
                           source=source, raw_split=raw_split, latest=latest, stats=stats, tasks=eligible)


def model_path(root):
    return root / 'physical/models/arx_r5_training.mjb'


def prepare_model(root):
    import mujoco

    a = authority()
    dest = model_path(root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    proof = dest.with_suffix('.json')
    if dest.exists() or proof.exists():
        raise FileExistsError(f'Training model already exists: {dest}')
    rig = a.native.NativeRedRig(a.scene, ARX, a.official.MENAGERIE, a.geo['offset_m'], reset_q=a.joints)
    try:
        from arx_r5_asset import R5_XML, set_mount

        if paired.sha256(R5_XML) != a.geo['r5_asset_sha256'] or any(
            paired.sha256(R5_XML.parent / 'meshes' / name) != sha for name, sha in a.geo['r5_mesh_sha256'].items()
        ):
            raise ValueError('ARX training visual/collision assets differ from the calibrated source')
        set_mount(rig, a.geo['r5_mount_xyz_m'])
        base = rig.model.body(a.official.embodiment_scene.PREFIX + rig.robot.base)
        np.testing.assert_allclose(base.pos, a.geo['r5_mount_xyz_m'], atol=1e-10, rtol=0)
        if rig.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
            raise ValueError('ARX native physical contacts must remain enabled')
        tmp = dest.with_suffix('.pending.mjb')
        mujoco.mj_saveModel(rig.model, str(tmp), None)
        tmp.replace(dest)
    finally:
        rig.close()
    certificate = dict(robot=ARX, mujoco=mujoco.__version__, model=str(dest), model_sha256=paired.sha256(dest),
                       scene=str(a.scene), scene_sha256=paired.sha256(a.scene / 'scene.xml'),
                       geometry=str(a.geometry), geometry_sha256=paired.sha256(a.geometry),
                       reset=str(a.geometry.with_name(ARX + '.json')),
                       reset_sha256=paired.sha256(a.geometry.with_name(ARX + '.json')),
                       original_training_manifest_sha256=paired.sha256(a.old / 'manifest.json'),
                       source_manifest_sha256=paired.sha256(a.source / 'manifest.json'),
                       excluded_eval_bank_sha256=paired.sha256(a.latest), contact_enabled=True,
                       approach_source_sha256=paired.sha256(Path(a.motion.__file__)),
                       native_motion_source_sha256=paired.sha256(Path(a.reference.__file__)))
    paired.write_json(proof, certificate)
    print(certificate, flush=True)


def open_training_rig(root, *, sensors):
    import mujoco

    a = authority()
    from red_observations import camera_setup

    model = model_path(root)
    receipt = paired.read_json(model.with_suffix('.json'))
    if (receipt['model_sha256'] != paired.sha256(model) or receipt['mujoco'] != mujoco.__version__
            or receipt['scene_sha256'] != paired.sha256(a.scene / 'scene.xml')
            or receipt['geometry_sha256'] != paired.sha256(a.geometry)
            or receipt['reset_sha256'] != paired.sha256(a.geometry.with_name(ARX + '.json'))):
        raise ValueError('ARX training model, scene, geometry or reset changed')
    setup = camera_setup(a.official.CAL, a.official.SCENE / 'reconstruction.json') if sensors else None
    return a.native.NativeRedRig(a.scene, ARX, a.official.MENAGERIE, a.geo['offset_m'], setup,
                                 model_path=model, reset_q=a.joints)


def open_r5_paper_env(config, name, source):
    """Reconstruct the exact native model and front camera used by an ARX training H5."""
    if source.attrs['robot'] != ARX or source.attrs['episode'] != name:
        raise ValueError('The requested HumanEgo camera does not match an ARX H5')
    root = Path(config['source']).resolve().parent
    authority = root / 'physical/receipts' / (name + '.json')
    receipt = paired.read_json(authority)
    if receipt['native_model_sha256'] != source.attrs['native_model_sha256']:
        raise ValueError(f'ARX camera corpus identity differs for {name}')
    env = open_training_rig(root, sensors=True)
    if env.model.nq != source['qpos'].shape[1]:
        env.close()
        raise ValueError(f'ARX qpos width differs from the training model for {name}')
    env.set_scene(receipt['red_spawns_m'], receipt['bowl_spawns_m'])
    return env


def native_tokens(env):
    from embodiment_tokens import ARM_SLOT

    base = env.tokens

    def tokens(*args):
        values, mask, uv = base(*args)
        if mask[ARM_SLOT] or values[ARM_SLOT].any():
            raise ValueError('Expected the native ARX empty slot before installing the new training identity')
        values[ARM_SLOT, [0, 2, 19]] = [5., 1., -1.]
        mask[ARM_SLOT] = True
        return values, mask, uv

    return tokens


def _physical_trial(rig, split, index, source):
    a = authority()
    rig.set_scene(source['initial_red_xyz_m'][:2], source['initial_bowl_xyz_m'][:2])
    tid = index if split == 'train' else 1000 + index
    try:
        trial = a.native.BlockTrial(rig, tid, a.native.HOME)
    except ValueError as error:
        if not str(error).startswith('Unstable spawn'):
            raise
        return None, {'failure': 'unstable_native_spawn', 'detail': str(error)}
    motion_frame = a.reference.Motion.frame
    first_success = None

    def track(frame, *args, **kwargs):
        nonlocal first_success
        result = motion_frame(frame, *args, **kwargs)
        if trial.success and first_success is None:
            first_success = trial.frames
        return result

    with patch.object(a.reference.Motion, 'frame', track):
        try:
            calibration, _ = a.reference.calibrated_rollout(rig, trial, a.native, a.motion)
        except a.reference.FrameBudgetReached:
            return None, {'failure': 'frame_budget'}
    physical = trial.report(rig)
    if not calibration.get('released') or not trial.success or trial.data.warning.number.any():
        return None, {'failure': calibration.get('status'), 'lift_mm': physical['max_lift_mm']}
    return trial, dict(calibration=calibration, first_success=first_success, rollout=physical)


def training_window_prefix(rig, trial, earliest):
    from prepare_red_replays import replay_windows
    from scipy.spatial.transform import Rotation

    a = authority()
    last = trial.actions[-1]

    for _ in range(40):
        commands = np.asarray(trial.actions)
        for stop in range(earliest, len(commands) + 1):
            rows, _, _ = replay_windows(commands[:stop], np.eye(4), a.stats)
            if len(rows) == EXPECTED_WINDOWS:
                if stop < len(commands) and commands[stop - 1:, -1].any():
                    continue
                return np.asarray(trial.pose_trace[:stop + 1]), commands[:stop]
        if len(rows) > EXPECTED_WINDOWS:
            break
        if trial.frames >= 14 * a.native.FPS:
            break
        trial.advance(rig, last[:3], Rotation.from_quat(last[3:7]).as_matrix(), False)
    return None


def replace_paired_poses(rig, fields, commands, rows, inv, stats, patch_box):
    from priority_sensors import depth_image, pick, red_view
    from red_observations import new_poses, paint_patch

    count = len(rows)
    source_ids = np.full((count, 4, 2), -1, 'i1')
    seen = np.zeros((count, 4, 2, 2), bool)
    for j, ix in enumerate(rows):
        rig.set_qpos(fields['qpos'][ix])
        hand = rig.hand_pose(rig.data)
        grasp = int(commands[ix - 1, -1]) if ix else 0
        rig.front.update_scene(rig.data, camera='head')
        rgb0, z0 = rig.front.render().copy(), depth_image(rig.front)
        rig.right.update_scene(rig.data, camera='side')
        rgb1, z1 = rig.right.render().copy(), depth_image(rig.right)
        side = red_view(rgb1, z1, rig.cameras[1], rig.native_k[1], rig.edge, rig.height)
        options = ((rgb0, z0), (paint_patch(rgb0, patch_box, (0, 0, 0)), paint_patch(z0, patch_box, np.nan)),
                   (None, None))
        for layout, (rgb, z) in enumerate(options, 1):
            front = red_view(rgb, z, rig.cameras[0], rig.k[0], rig.edge, rig.height)
            centers, valid, ids, observed = pick(front, side)
            objects, _ = new_poses(*centers)
            state, mask, anchor = rig.tokens(hand, grasp, objects, valid, inv, stats, (0, 1))
            if layout == 3:
                anchor[0] = np.nan
            fields['ict'][j, layout], fields['mask'][j, layout], fields['uv'][j, layout] = state, mask, anchor
            fields['visibility'][j, layout], fields['object_valid'][j, layout] = observed[:, 1], valid
            source_ids[j, layout], seen[j, layout] = ids, observed
    fields.update(pose_source=source_ids, view_valid=seen)


def generate(root, first, stop, *, reserve=False):
    import cv2
    import h5py

    a = authority()
    from expand_physical_red_replays import marker_for
    from prepare_native_red import SEEDS
    from prepare_red_replays import randomized_patch, record_windows, replay_windows

    cv2.setNumThreads(1)
    rig = open_training_rig(root, sensors=True)
    rig.tokens = native_tokens(rig)
    marker = root / 'marker'
    receipts = root / 'physical/receipts'
    marker.mkdir(exist_ok=True, parents=True)
    receipts.mkdir(exist_ok=True, parents=True)
    native_model = model_path(root)
    model_sha = paired.sha256(native_model)
    completed = [paired.read_json(path) for path in receipts.glob('*.json')] if reserve else []
    used = {row['layout'] for row in completed}
    donor_slots = {(row['role'], row['index']) for row in completed}
    try:
        for role, index, candidates in a.tasks[first:stop]:
            name = f'{ARX}_{role}_{index:03}'
            output, proof = marker / (name + '.h5'), receipts / (name + '.json')
            if proof.exists():
                if paired.read_json(proof)['h5_sha256'] != paired.sha256(output):
                    raise ValueError(f'Existing ARX example does not match receipt: {name}')
                continue
            if output.exists():
                raise FileExistsError(f'Unsealed ARX example already exists: {name}')
            original_names = {source['name'] for source in candidates}
            if reserve:
                spare = [source for rank, slot, pool in a.tasks if rank == role and (rank, slot) in donor_slots for source in pool
                         if source['name'] not in original_names and source['name'] not in used]
                candidates = [source for source in candidates if source['name'] not in used] + spare
            rejected = []
            for source in candidates:
                trial, qualified = _physical_trial(rig, role, index, source)
                if trial is None:
                    rejected.append(dict(layout=source['name'], **qualified))
                    continue
                prefix = training_window_prefix(rig, trial, qualified['first_success'])
                if prefix is None or not trial.success:
                    rejected.append(dict(layout=source['name'], failure='window_budget_or_settle'))
                    continue
                qpos, commands = prefix
                tid = index if role == 'train' else 1000 + index
                board, estimated, tags = marker_for(rig, qpos, SEEDS[role] + 1, tid)
                if estimated is None:
                    rejected.append(dict(layout=source['name'], failure='marker_detection'))
                    continue
                inv = np.linalg.inv(estimated)
                rows, targets, done = replay_windows(commands, inv, a.stats)
                if len(rows) != EXPECTED_WINDOWS or len(commands) + 1 != len(qpos):
                    raise ValueError('ARX sample disagrees with Red native window or rollout schema')
                patch_box = randomized_patch(rig, np.random.default_rng([SEEDS[role], index]))
                obs, errors = record_windows(rig, qpos, commands, rows, inv, a.stats, patch_box)
                obs.update(y_action=targets, y_done=done, frames=rows, commands=commands, qpos=qpos,
                           board_true=board, board_est=estimated)
                replace_paired_poses(rig, obs, commands, rows, inv, a.stats, patch_box)
                pending = output.with_suffix('.partial')
                with h5py.File(pending, 'w') as h5:
                    for key, value in obs.items():
                        h5.create_dataset(key, data=value, compression='lzf' if key == 'rgb' else None)
                    h5.attrs.update(episode=name, robot=ARX, source_episode=source['episode'],
                                    right_rgbd_pose='right_aligned_depth_center_v1',
                                    pose_source_rule='per_object_front_rgbd_else_side_rgbd_v1',
                                    native_model_sha256=model_sha)
                pending.replace(output)
                physical = qualified['rollout']
                data = dict(name=name, robot=ARX, role=role, index=index, layout=source['name'], source_capture=source['episode'],
                            h5_sha256=paired.sha256(output), windows=len(rows), depth_windows=len(errors), tags=tags,
                            native_model=str(native_model), native_model_sha256=model_sha, training_scene=str(a.scene),
                            red_spawns_m=source['initial_red_xyz_m'][:2], bowl_spawns_m=source['initial_bowl_xyz_m'][:2],
                            lift_s=physical['lift_with_two_fingers_s'], stable_release_s=physical['stable_release_s'],
                            successful_frame=qualified['first_success'], trajectory_frames=len(commands),
                            chosen_calibration=qualified['calibration'], tried_and_rejected=rejected,
                            used_same_role_reserve=source['name'] not in original_names)
                paired.write_json(proof, data)
                used.add(source['name'])
                donor_slots.add((role, index))
                print(f'{name} {len(rows)} windows {len(commands)} frames {source["name"]}', flush=True)
                break
            else:
                raise RuntimeError(f'No qualified R5 physical replay for {name}: {rejected}')
    finally:
        rig.close()


def collect(root):
    import h5py

    a = authority()
    marker = root / 'marker'
    production = a.production
    splits, counts, hashes = {}, {}, {}
    layouts, lookup = set(), {}
    reserve_replays = []
    receipts = root / 'physical/receipts'
    expected_token = np.zeros(20, dtype=np.float32)
    expected_token[[0, 2, 19]] = [5., 1., -1.]
    for role, n in COUNTS.items():
        names = []
        for arm in ARM_ORDER:
            part = [f'{arm}_{role}_{i:03}' for i in range(n)]
            for name in part:
                target = marker / (name + '.h5')
                if arm != ARX:
                    previous = a.old / (name + '.h5')
                    if not target.exists():
                        target.symlink_to(previous)
                    if target.resolve() != previous.resolve():
                        raise ValueError(f'Red original native example is aliased incorrectly: {name}')
                    counts[name] = production['counts'][name]
                    continue
                r = paired.read_json(receipts / (name + '.json'))
                if r['role'] != role or r['source_capture'] not in a.raw_split['splits'][role] or r['layout'] in layouts:
                    raise ValueError(f'ARX training split crosses capture roles or repeats a layout: {name}')
                if r['h5_sha256'] != paired.sha256(target) or r['lift_s'] < .1 - 1e-8 or r['stable_release_s'] < .5 - 1e-8:
                    raise ValueError(f'ARX physical receipt fails native lift or release grading: {name}')
                with h5py.File(target) as source:
                    if (source['y_action'].shape != (EXPECTED_WINDOWS, 50, 10)
                            or not np.array_equal(source['ict'][:, :, 6], np.broadcast_to(expected_token, (EXPECTED_WINDOWS, 4, 20)))
                            or not source['mask'][:, :, 6].all()
                            or source.attrs['native_model_sha256'] != r['native_model_sha256']):
                        raise ValueError(f'ARX sample token or native action structure changed: {name}')
                if r.get('used_same_role_reserve'):
                    reserve_replays.append(name)
                counts[name] = r['windows']
                hashes[name] = r['h5_sha256']
                layouts.add(r['layout'])
                lookup[name] = {k: r[k] for k in ('training_scene', 'native_model', 'native_model_sha256', 'source_capture')}
            names.extend(part)
        splits[role] = names
    manifest = dict(production)
    manifest.update(splits=splits, counts=counts, robots=list(ARM_ORDER), arm_token_order=list(ARM_ORDER),
                    training_setting='four', training_cohort='native_r5_four',
                    inherited_marker_manifest_sha256=paired.sha256(a.old / 'manifest.json'),
                    r5_physical_provenance_sha256=paired.sha256(model_path(root).with_suffix('.json')),
                    r5_episode_sha256=hashes, r5_same_role_reserve_replays=reserve_replays,
                    excluded_eval_bank_sha256=paired.sha256(a.latest),
                    experiment_origin='Three certified native arms reused and ARX R5 physically replayed on production training roles')
    manifest['identity'] = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    paired.write_json(root / 'physical/model_lookup.json', lookup)
    paired.write_json(marker / 'manifest.json', manifest)
    print({role: len(names) for role, names in splits.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare-model', 'generate', 'collect'))
    p.add_argument('--root', type=Path, default=CORPUS)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--stop', type=int, default=96)
    p.add_argument('--reserve', action='store_true', help='Fill remaining slots sequentially with unused same-role layouts')
    args = p.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(CORPUS):
        p.error('Corpus outputs must remain in the isolated Red Setting 2 data root')
    if args.stage == 'prepare-model':
        prepare_model(root)
    elif args.stage == 'collect':
        collect(root)
    elif not 0 <= args.first < args.stop <= 96:
        p.error('Invalid training/validation window')
    else:
        generate(root, args.first, args.stop, reserve=args.reserve)
