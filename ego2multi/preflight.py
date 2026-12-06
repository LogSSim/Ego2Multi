"""Resolve user-configured paths and inspect workflow prerequisites."""

from dataclasses import dataclass
import json
import os
from pathlib import Path

from .workflows import TASK_NAMES


# External artifacts keep the directory names used by the experiment scripts.
CAPTURE_DIRS = {
    'lemon': '1112_50',
    'red': 'red_block_bowl_51_20261130',
    'stack': 'stack_blocks_20261201',
}
SETTING2_ARTIFACTS = 'setting2_arx_20261203'
CHECK_SCOPE = ('Strict status reflects source and artifact presence. The workflow verifies package dependencies, '
               'artifact contents and hashes, and historical compiled native scenes for Red and Stack.')


@dataclass(frozen=True)
class Locations:
    root: Path
    data: Path | None
    output: Path | None
    sim_python: Path | None
    train_python: Path | None


def configured_path(value, env, key):
    candidate = value if value is not None else env.get(key)
    return Path(candidate).expanduser().resolve() if candidate else None


def checkout_root(args, environ):
    override = configured_path(getattr(args, 'root', None), environ, 'EGO2MULTI_ROOT')
    return override if override is not None else Path(__file__).resolve().parents[1]


def locations(args, environ):
    runtime = configured_path(getattr(args, 'runtime_root', None), environ, 'EGO2MULTI_RUNTIME_ROOT')

    def python(name):
        explicit = configured_path(getattr(args, f'{name}_python', None), environ, f'EGO2MULTI_{name.upper()}_PYTHON')
        return explicit if explicit is not None or runtime is None else runtime / name / 'bin/python'

    return Locations(checkout_root(args, environ),
                     configured_path(getattr(args, 'data_root', None), environ, 'EGO2MULTI_DATA_ROOT'),
                     configured_path(getattr(args, 'output_root', None), environ, 'EGO2MULTI_OUTPUT_ROOT'),
                     python('sim'), python('train'))


def source_info(root, source):
    return {'role': source.role, 'path': source.path, 'present': (root / source.path).is_file()}


def check_path(label, path, available, expectation):
    if path is None:
        state = 'not-configured'
    elif not path.exists():
        state = 'missing'
    else:
        state = 'available' if available(path) else 'unusable'
    return dict(label=label, path=str(path) if path is not None else None, state=state, expectation=expectation)


def readable_directory(path):
    return path.is_dir() and os.access(path, os.R_OK | os.X_OK)


def readable_file(path):
    try:
        return path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK)
    except OSError:
        return False


def packed_shards_check(label, manifest_path):
    folder = manifest_path.parent if manifest_path is not None else None
    result = check_path(label, folder, readable_directory, 'Non-empty HDF5 files from the train and validation splits')
    if result['state'] != 'available':
        return result
    if not readable_file(manifest_path):
        return dict(result, state='missing', detail=f'Manifest unavailable: {manifest_path.name}')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        groups = [manifest['splits'][name] for name in ('train', 'validation')]
        if any(not isinstance(group, list) or not group for group in groups):
            raise ValueError('Expected non-empty train and validation splits')
        names = groups[0] + groups[1]
        if any(not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..') for name in names):
            raise ValueError('Expected episode names as single path components')
        if len(set(names)) != len(names):
            raise ValueError('Expected disjoint episode IDs')
    except (OSError, UnicodeError, ValueError, TypeError, KeyError) as error:
        return dict(result, state='unusable', detail=f'{manifest_path.name}: {error}')
    missing = [name for name in names if not readable_file(folder / f'{name}.h5')]
    detail = f'{len(names) - len(missing)}/{len(names)} manifest-listed HDF5 files found'
    if missing:
        detail += f"; first missing: {', '.join(missing[:3])}"
    return dict(result, state='missing' if missing else 'available', detail=detail,
                files_expected=len(names), files_present=len(names) - len(missing))


def output_check(path):
    result = check_path('Output directory', path, lambda p: p.is_dir() and os.access(p, os.W_OK | os.X_OK),
                        'Writable or creatable output directory')
    if result['state'] == 'missing':
        parent = next((p for p in path.parents if p.exists()), None)
        if parent is not None and parent.is_dir() and os.access(parent, os.W_OK | os.X_OK):
            result['state'] = 'creatable'
    return result


def workflow_plan(name, workflow, tasks, paths):
    return dict(workflow=name, title=workflow.title, context=workflow.context, package_root=str(paths.root),
                sources=[source_info(paths.root, source) for source in workflow.sources],
                tasks=[dict(task=t, name=TASK_NAMES[t], sources=[source_info(paths.root, step)
                      for step in workflow.task_sources.get(t, ())]) for t in tasks],
                external=external_checks([(workflow, tasks)], paths), scope=CHECK_SCOPE)


def external_checks(selected, paths):
    checks = {'data': check_path('HumanEgo data directory', paths.data, readable_directory, 'Readable data directory'),
              'output': output_check(paths.output)}
    for workflow, tasks in selected:
        for runtime in workflow.runtimes:
            executable = getattr(paths, f'{runtime}_python')
            checks[runtime] = check_path(f'{runtime.title()} Python', executable,
                                         lambda p: p.is_file() and os.access(p, os.X_OK), 'Executable Python file')
        for task in tasks:
            if workflow.data_kind == 'recorded':
                rel = CAPTURE_DIRS[task]
                checks['recorded', task] = check_path(f'{task} recording directory', paths.data / rel if paths.data else None,
                                                       readable_directory, f'Directory below data root: {rel}')
                continue
            data_dir = f'{SETTING2_ARTIFACTS}/{task}/four_arx_r5'
            marker_dir = 'marker_pinch' if task == 'lemon' and workflow.data_kind == 'evaluation' else 'marker'
            for method, file in (('Marker', f'{marker_dir}/manifest.json'), ('Paper', 'paper/dataset.json')):
                rel = f'{data_dir}/{file}'
                manifest = paths.data / rel if paths.data is not None else None
                checks['dataset', task, file] = check_path(f'{task} {method} data manifest', manifest,
                                                           readable_file, f'File below data root: {rel}')
                if workflow.data_kind == 'sim-manifest':
                    checks['shards', task, method] = packed_shards_check(f'{task} {method} HDF5 shards', manifest)
            if workflow.data_kind == 'sim-manifest':
                rel = f'{data_dir}/paper_recipe.json'
                checks['recipe', task] = check_path(f'{task} Paper packing recipe', paths.data / rel if paths.data else None,
                                                    readable_file, f'File below data root: {rel}')
            else:
                for method, file in (('Marker', 'marker/policy.pt'), ('Paper', 'paper/latest.pt')):
                    rel = f'{SETTING2_ARTIFACTS}/{task}/{file}'
                    checks['checkpoint', task, method] = check_path(f'{task} {method} checkpoint',
                        paths.output / rel if paths.output is not None else None, readable_file,
                        f'Non-empty checkpoint below output root: {rel}')
    return list(checks.values())
