"""Advance COM reference by elapsed control time, not prediction horizon."""
import numpy as np


def advance(traj, robot, gait, now, command, enabled):
    previous = getattr(traj, '_reference_time', now)
    traj._reference_time = now
    was_enabled = getattr(traj, '_reference_enabled', False)
    traj._reference_enabled = enabled
    if not enabled:
        return
    if not was_enabled:
        traj.pos_des_world[:2] = robot.pos_com_world[:2]
    if getattr(gait, 'blocked', False):
        target = getattr(gait, 'hold_target', None)
        traj.pos_des_world[:2] = robot.pos_com_world[:2] if target is None else target
        return
    dt = max(0., now - previous)
    velocity = robot.R_z @ np.array([command[0], command[1], 0.])
    traj.pos_des_world[:2] += velocity[:2] * dt
    # Upstream generator retains its existing +/-10cm tracking clamp.
