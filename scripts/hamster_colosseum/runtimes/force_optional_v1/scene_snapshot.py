"""Named simulator initialization snapshots, never policy inputs or demonstrations."""
import json
import numpy as np
from pyrep.objects.object import Object
from pyrep.objects.joint import Joint


def capture(task):
    objects={}
    for root in (task._task.get_base(),task._robot.arm,task._robot.gripper):
        for obj in root.get_objects_in_tree(exclude_base=False):objects[obj.get_name()]=obj
    canonicalized=[]
    for name,obj in objects.items():
        if isinstance(obj,Joint):
            cyclic,interval=obj.get_joint_interval();value=obj.get_joint_position()
            if not cyclic:
                bounded=float(np.clip(value,interval[0],sum(interval)))
                if bounded!=value:
                    # Physics can overshoot a hard stop slightly; the simulator
                    # setter clamps it on reload. Canonicalize before imaging.
                    obj.reset_dynamic_object();obj.set_joint_position(bounded)
                    canonicalized.append(dict(name=name,original=value,stored=obj.get_joint_position()))
    def depth(obj):
        n=0
        while obj.get_parent() is not None:n+=1;obj=obj.get_parent()
        return n
    rows=[]
    for name,obj in sorted(objects.items(),key=lambda x:depth(x[1])):
        row=dict(name=name,pose=obj.get_pose().tolist())
        if isinstance(obj,Joint):
            row.update(joint_position=obj.get_joint_position(),target_position=obj.get_joint_target_position(),
                       target_velocity=obj.get_joint_target_velocity())
        rows.append(row)
    return dict(protocol='named_initial_state_v1',frame='world',objects=rows,canonicalized_joint_limits=canonicalized)


def restore(task,state):
    if state['protocol']!='named_initial_state_v1' or state.get('frame')!='world':raise ValueError('Unknown reset snapshot protocol')
    objects=[(Object.get_object(row['name']),row) for row in state['objects']]
    for obj,row in objects:
        if 'joint_position' in row:
            # disable_dynamics=True secretly advances simulation twice per
            # joint in PyRep; resetting a snapshot must not advance physics.
            obj.reset_dynamic_object()
            obj.set_joint_position(row['joint_position'],disable_dynamics=False)
    for obj,row in objects:obj.set_pose(row['pose'])
    for obj,row in objects:
        if 'joint_position' in row:
            obj.set_joint_target_position(row['target_position']);obj.set_joint_target_velocity(row['target_velocity'])
    position_error=rotation_error=joint_error=0.;worst_joint=None
    for obj,row in objects:
        actual=np.asarray(obj.get_pose());expected=np.asarray(row['pose'])
        position_error=max(position_error,float(np.max(np.abs(actual[:3]-expected[:3]))))
        rotation_error=max(rotation_error,float(min(np.linalg.norm(actual[3:]-expected[3:]),np.linalg.norm(actual[3:]+expected[3:]))))
        if 'joint_position' in row:
            error=abs(obj.get_joint_position()-row['joint_position'])
            if error>joint_error:joint_error=error;worst_joint=row['name']
    task._snapshot_restore_error=dict(position=position_error,quaternion=rotation_error,joint=joint_error,worst_joint=worst_joint)
    if max(position_error,rotation_error,joint_error)>1e-5:
        raise RuntimeError(f'Initial configuration restore exceeds numerical tolerance: {task._snapshot_restore_error}')
    # Forces are unavailable immediately after resetting dynamics; neither is
    # a policy input. Read RGB/proprio before any new simulation step.
    config=task._scene._obs_config
    config.joint_forces=config.gripper_touch_forces=False
    # Keep unused force channels off: an invalid first action may return
    # without a simulation step, so forces can still be unavailable.
    return task.get_observation()
