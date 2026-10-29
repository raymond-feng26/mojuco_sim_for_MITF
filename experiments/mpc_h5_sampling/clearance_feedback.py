"""Measured-progress gates for a single rear-leg clearance maneuver."""
import numpy as np


class ClearanceFeedback:
    def __init__(self, points, time):
        self.points = [np.array(p).copy() for p in points]
        self.phase = 0
        self.elapsed = 0.
        self.last_time = time
        self.confirmed_since = None
        self.transitions = []

    def update(self, time, position, clearance, supported):
        dt = max(0., time-self.last_time)
        self.last_time = time
        duration = (.15, .2, .15)[self.phase]
        if supported:
            self.elapsed += dt
        u = float(np.clip(self.elapsed/duration, 0., 1.))
        start, end = self.points[self.phase:self.phase+2]
        target = start+(end-start)*(u*u*(3-2*u))
        velocity = (end-start)*6*u*(1-u)/duration if supported else np.zeros(3)
        # Time only interpolates a target. It never authorizes the next phase.
        ready = supported and u == 1. and clearance >= .005 and np.linalg.norm(position-end) <= .01
        if ready and self.phase < 2:
            if self.confirmed_since is None:
                self.confirmed_since = time
            if time-self.confirmed_since >= .02:
                self.transitions.append(dict(time=time,phase=self.phase+1,clearance=clearance,error=float(np.linalg.norm(position-end))))
                self.phase += 1
                self.elapsed = 0.
                self.confirmed_since = None
        else:
            self.confirmed_since = None
        return target, velocity
