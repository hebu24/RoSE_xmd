"""Camera/action/MAP contracts. No simulator or model dependency."""
import numpy as np
from scipy.spatial.transform import Rotation

# Fixed downward tool frame, chosen on training demonstrations only. Avoids
# the world-frame axis-angle branch cut at the Panda's normal downward pose.
ROTATION_REFERENCE = Rotation.from_euler('xyz',[np.pi,0,-3*np.pi/4])
POLICY_ENCODING = 'world_xyz_reference_rotvec_gripper_v2'


def policy_action(world_action):
    a=np.asarray(world_action,dtype=np.float32).copy()
    a[...,3:6]=(ROTATION_REFERENCE.inv()*Rotation.from_rotvec(a[...,3:6])).as_rotvec()
    return a


def policy_state(world_state):
    state=np.asarray(world_state,dtype=np.float32).copy()
    state[...,:7]=policy_action(state[...,:7])
    return state


def pose_action(pose, gripper):
    return np.r_[np.asarray(pose)[:3], Rotation.from_quat(pose[3:7]).as_rotvec(), gripper].astype(np.float32)


def simulator_action(action,relative_rotation=False):
    a = np.asarray(action, dtype=np.float64)
    if a.shape != (7,) or not np.isfinite(a).all():
        raise ValueError('Invalid action')
    rotation=Rotation.from_rotvec(a[3:6])
    if relative_rotation:rotation=ROTATION_REFERENCE*rotation
    return np.r_[a[:3], rotation.as_quat(), float(a[6] > .5)]


def unproject(waypoints, intrinsic, camera_to_world, image_shape):
    p = np.asarray(waypoints, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p):
        raise ValueError('Planner returned no valid 3D waypoints')
    if not np.isfinite(p).all() or np.any(p[:, 2] <= 0) or np.any((p[:, :2] < 0) | (p[:, :2] > 1000)):
        raise ValueError('Invalid planner coordinates/depth')
    h, w = image_shape[:2]
    # The official planner normalizes pixels by image width/height, not W-1/H-1.
    uv1 = np.c_[p[:, 0] * w / 1000, p[:, 1] * h / 1000, np.ones(len(p))]
    camera = (np.linalg.inv(intrinsic) @ uv1.T).T * p[:, 2:3]
    return (camera @ camera_to_world[:3, :3].T + camera_to_world[:3, 3]).astype(np.float32)


def reference_from_plan(plan, intrinsic, extrinsic, image_shape):
    xyz = unproject(plan['waypoints'], intrinsic, extrinsic, image_shape)
    actions = plan['actions']
    if len(actions) != len(xyz):
        raise ValueError('Planner action/waypoint lengths differ')
    values = np.zeros((len(xyz), 7), np.float32)
    mask = np.zeros_like(values)
    values[:, :3] = xyz; mask[:, :3] = 1
    for i, action in enumerate(actions):
        if action in ('Close Gripper', 'Open Gripper'):
            values[i, 6] = float(action == 'Open Gripper'); mask[i, 6] = 1
        elif action is not None:
            raise ValueError(f'Unknown gripper event: {action}')
    return values, mask


def normalize(x, low, high):
    return 2 * (x - low) / np.maximum(high - low, 1e-5) - 1


def advance_cursor(xyz, reference, cursor=0, mask=None, gripper=None):
    """Monotonic local nearest waypoint; never consult test demonstration timing."""
    end = min(len(reference), cursor + 5)
    if mask is not None and gripper is not None:
        pending=np.flatnonzero((mask[cursor:end,6]>0)&((reference[cursor:end,6]>.5)!=(gripper>.5)))
        if len(pending):end=cursor+int(pending[0])+1
    distances = np.linalg.norm(reference[cursor:end, :3] - xyz, axis=1)
    nearest = cursor + int(distances.argmin())
    # Advance only within local tolerance: avoid jumping a loop/crossing.
    if distances[nearest - cursor] < .08:
        cursor = nearest
    pending_here=mask is not None and gripper is not None and mask[cursor,6]>0 and (reference[cursor,6]>.5)!=(gripper>.5)
    if np.linalg.norm(reference[cursor, :3] - xyz) < .025 and cursor < len(reference) - 1 and not pending_here:
        cursor += 1
    return cursor


def map_window(values, mask, cursor, low, high, horizon=32):
    if not np.any(mask):
        return np.zeros((2,8,horizon),np.float32)
    ids = np.arange(cursor, cursor + horizon)
    valid = ids < len(values); clipped = np.minimum(ids, len(values) - 1)
    m = mask[clipped].copy(); m[~valid] = 0
    v = normalize(values[clipped], low, high) * m
    progress = clipped / max(1, len(values) - 1)
    v = np.c_[v, progress]; m = np.c_[m, valid.astype(np.float32)]
    return np.stack([v.T, m.T]).astype(np.float32)
