"""Recreate the paths used by the archived experiment scripts."""

import json
from pathlib import Path, PurePosixPath
import shutil


def _relative_path(value: str, allowed_roots: tuple[str, ...]) -> PurePosixPath:
    if not isinstance(value, str) or '\\' in value or ':' in value:
        raise ValueError(f'Invalid workspace layout path: {value!r}')
    path = PurePosixPath(value)
    if (not path.parts or path.parts[0] not in allowed_roots
            or '..' in path.parts or path.as_posix() != value):
        raise ValueError(f'Invalid workspace layout path: {value!r}')
    return path


def materialize_workspace(root: Path, destination: Path) -> int:
    """Copy mapped engine files to a fresh workspace in the historical layout."""
    root = root.resolve()
    engine = root / 'engine'
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Workspace destination already exists: {destination}')
    destination = destination.resolve()
    if destination.is_relative_to(engine.resolve()):
        raise ValueError(f'Workspace destination must be outside the engine directory: {destination}')

    layout = json.loads((engine / 'workspace-layout.json').read_text(encoding='utf-8'))
    if not isinstance(layout, dict) or not layout:
        raise ValueError('engine/workspace-layout.json must contain a directory mapping')
    mappings = [(_relative_path(current, ('engine',)), _relative_path(legacy, ('code', 'data', 'others')))
                for current, legacy in layout.items()]
    mappings.sort(key=lambda pair: len(pair[0].parts), reverse=True)

    copies = {}
    for source in engine.rglob('*'):
        if '__pycache__' in source.parts or source.suffix in ('.pyc', '.pyo'):
            continue
        if source.is_symlink() or not source.is_file():
            continue
        relative = PurePosixPath(source.relative_to(root).as_posix())
        for current, legacy in mappings:
            if relative.is_relative_to(current) and relative != current:
                target = destination / legacy / relative.relative_to(current)
                if target in copies:
                    raise ValueError(f'Multiple engine files map to {target.relative_to(destination)}')
                copies[target] = source
                break

    destination.mkdir(parents=True)
    try:
        for target, source in copies.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    except BaseException as error:
        try:
            shutil.rmtree(destination)
        except OSError as cleanup_error:
            raise OSError(f'Could not remove incomplete workspace {destination}: {cleanup_error}') from error
        raise
    return len(copies)
