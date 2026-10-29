"""Current-step stance-torque constraints for the experimental descent MPC."""
import casadi as ca
import numpy as np
from convex_mpc.centroidal_mpc import CentroidalMPC
LEGS=('FL','FR','RL','RR')
class TorqueLimitedMPC(CentroidalMPC):
    def __init__(self,go2,traj,limits):
        self.robot=go2;self.torque_limits=.95*np.asarray(limits)
        self.audit=[]
        super().__init__(go2,traj)
        self.Q=self.Q.copy();self.base_velocity_weights=self.Q.diagonal()[6:8].copy();self.hold_braking=False
    def set_hold_braking(self,enabled):
        if enabled==self.hold_braking:return
        # Single bounded comparison: 10x planar velocity cost during a measured wait.
        for axis in (6,7):
            value=self.base_velocity_weights[axis-6]*(10 if enabled else 1)
            self.Q[axis,axis]=value
            for k in range(self.N):self.H_const[12*k+axis,12*k+axis]=2*value
        self.hold_braking=enabled
    def torque_matrix(self):
        rows=[];cols=[];values=[]
        for i,k in enumerate(LEGS):
            J=self.robot.compute_3x3_foot_Jacobian_world(k).T
            for joint in range(3):
                for axis in range(3):
                    rows.append(3*i+joint);cols.append(12*self.N+3*i+axis);values.append(float(J[joint,axis]))
        return ca.DM.triplet(rows,cols,values,12,self.nvars)
    def _assemble_A_matrix(self,Ad,Bd):
        return ca.vertcat(super()._assemble_A_matrix(Ad,Bd),self.torque_matrix())
    def _update_sparse_matrix(self,traj):
        g,A,lo,hi=super()._update_sparse_matrix(traj)
        self.audit_problem=(g,A,ca.vertcat(lo,-self.torque_limits),ca.vertcat(hi,self.torque_limits))
        return self.audit_problem
    def solve_QP(self,go2,traj,verbose=False):
        self.robot=go2
        sol=super().solve_QP(go2,traj,verbose)
        g,A,lo,hi=self.audit_problem;lb,ub=self._compute_bounds(traj)
        x=sol['x'];v=A@x
        violation=lambda value,lower,upper:float(max(0.,np.max(np.asarray(lower-value)),np.max(np.asarray(value-upper))))
        stationarity=self.H_const@x+g+A.T@sol['lam_a']+sol['lam_x']
        stats=self.solver.stats()
        self.audit.append(dict(status=str(stats.get('return_status')),success=bool(stats.get('success')),iterations=stats.get('iter_count'),hold_braking=self.hold_braking,linear_violation=violation(v,lo,hi),bound_violation=violation(x,lb,ub),stationarity=float(np.max(np.abs(np.asarray(stationarity)))),force=np.array(x).ravel()[12*self.N:12*self.N+12].tolist()))
        return sol
