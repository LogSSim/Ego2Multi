"""Register the unmodified Menagerie AgileX PiPER model."""
from setting49 import CODE, PIPER_XML

CALIBRATED_MODEL = CODE / "piper_calibrated.xml"


def register():
    from embodiment_scene import ROBOTS, Robot

    if not PIPER_XML.is_file():
        raise FileNotFoundError(PIPER_XML)
    xml = CALIBRATED_MODEL if CALIBRATED_MODEL.is_file() else PIPER_XML
    ROBOTS["piper"] = Robot(str(xml), "base_link", "link6", (0, 0, 1), ("link7", "link8"),
                            tuple(f"joint{i}" for i in range(1, 7)), "gripper", (.035, 0.), impratio=10.)
