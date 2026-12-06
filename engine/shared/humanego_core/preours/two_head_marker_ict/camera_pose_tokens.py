"""Explicit optical-camera poses in the reset marker frame for HumanEgo ICT."""
import numpy as np


CAMERA_CONDITIONING = "T_marker_camera_xyz_m_rot6d_v1"
FIRST_CAMERA_SLOT = 6


def add_camera_tokens(ict, mask, marker_from_camera):
    """Append camera tokens in RGB view order, preserving hand/object slots.

    The leading dimensions may represent a whole recording. The first column
    identifies the RGB slot, followed by optical-center XYZ (metres) and the
    first two columns of R, row-major, just as in HumanEgo's action rotation.
    """
    transforms = np.asarray(marker_from_camera)
    count = transforms.shape[-3]
    if transforms.shape[-2:] != (4, 4) or not 1 <= count <= 2:
        raise ValueError("Expected one or two homogeneous marker-from-camera transforms")
    if (ict.shape[-2:] != (8, 20) or mask.shape != ict.shape[:-1]
            or transforms.shape[:-3] != ict.shape[:-2] or mask[...,FIRST_CAMERA_SLOT:].any()):
        raise ValueError("Camera slots conflict with the input ICT layout")
    rot = transforms[...,:3,:3]
    if (not np.isfinite(transforms).all() or not np.allclose(transforms[...,3,:],[0,0,0,1],atol=1e-5)
            or not np.allclose(np.swapaxes(rot,-1,-2) @ rot,np.eye(3),atol=2e-4)
            or not np.allclose(np.linalg.det(rot),1.,atol=2e-4)):
        raise ValueError("Camera conditioning needs finite proper rigid transforms")
    result = np.array(ict, copy=True)
    active = np.array(mask, copy=True)
    slots = slice(FIRST_CAMERA_SLOT, FIRST_CAMERA_SLOT+count)
    out = result[...,slots,:]
    out[...] = 0.
    out[...,0] = 5 + np.arange(count)
    out[...,1:4] = transforms[...,:3,3]
    out[...,4:10] = rot[...,:,:2].reshape(*rot.shape[:-2],6)
    out[...,19] = -1.
    active[...,slots] = True
    return result, active
