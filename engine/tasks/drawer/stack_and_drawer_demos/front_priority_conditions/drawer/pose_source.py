"""Choose one RGB-D view per object in front-priority mode."""

SOURCE_IDS = {"missing": -1, "front": 0, "side": 1}


def front_first(front, side):
    poses, sources = [], []
    for primary, secondary in zip(front, side, strict=True):
        if primary is not None:
            pose, source = primary, "front"
        elif secondary is not None:
            pose, source = secondary, "side"
        else:
            pose, source = None, "missing"
        poses.append(pose)
        sources.append(source)
    return tuple(poses), tuple(sources)
