import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'experiments/mpc_trot'),str(ROOT/'experiments/go2_convex_mpc_upstream/src')]
from contact_handoff import ContactGait,LEGS
from convex_mpc.gait import Gait
x=ContactGait.__new__(ContactGait);Gait.__init__(x,3.,.6)
x.engaged=True;x.blocked=False;x.contact_active=True;x.clock=51.36;x.wall=60.;x.data=SimpleNamespace(time=60.);x.loaded=dict.fromkeys(LEGS,True);x.last_force_signature=None
assert np.array_equal(x.compute_current_mask(60.1),Gait.compute_contact_table(x,51.46,0,1))
assert not np.array_equal(x.compute_current_mask(60.1),x.compute_current_mask(60.))
tr=SimpleNamespace(contact_table=x.compute_contact_table(60.,1/48,16))
assert list(tr.contact_table[:,0])==[0,1,1,0]
x.mask_unloaded(tr);assert list(tr.contact_table[:,0])==[1,1,1,1]
assert not x.force_refresh_needed();x.loaded['RL']=False;assert x.force_refresh_needed()
x.mask_unloaded(tr);assert list(tr.contact_table[:,0])==[1,1,0,1]
x.blocked=True;assert np.array_equal(x.compute_current_mask(61.),x.compute_current_mask(60.))
assert np.all(x.compute_current_mask(60.)==1)
print('Six scheduling regressions passed: future time, distinct phase, midpoint mismatch correction, force refresh, unloaded exclusion, all-stance pause.')

from contact_handoff import support_anchor
pts=np.array([[0.,0.],[1.,0.],[0.,1.]])
for q in ([.2,.2],[2.,2.],[-1.,.2]):
 z=support_anchor(pts,q);assert np.min(z)>=0 and sum(z)<=1
assert np.allclose(support_anchor(np.array([[0.,0.],[1.,0.],[2.,0.]]),[0.,1.]),[1.,0.])
print('Support-anchor tests passed for interior, exterior and degenerate supports.')
held=support_anchor(pts,[.2,.2]);initial=held.copy()
for _ in range(200):held=support_anchor(pts,held,inward=0.)
assert np.allclose(held,initial), 'A held target must not drift under unchanged support.'
shifted=pts+np.array([.5,0.]);projected=support_anchor(shifted,held,inward=0.)
assert projected[0]>=.5 and np.sum(projected-[.5,0.])<=1.+1e-9
print('Held target is stationary for fixed support and projected after support changes.')

g=ContactGait.__new__(ContactGait);g.consistent_held_support=True;g.contact_active=True;g.blocked=True
g.loaded=dict(FL=True,FR=False,RL=True,RR=True);g.pending_landings={'FR':np.array([.5,.1,.15])}
actual=np.array([.2,.1,.3]);com=np.array([.1,0.,.6]);updates=[]
robot=SimpleNamespace(pos_com_world=com,get_single_foot_state_in_world=lambda k:(actual,np.zeros(3)))
tr=SimpleNamespace(pos_traj_world=np.tile(np.array([.3,0.,.5])[:,None],(1,16)),_continuousDynamics=lambda _:updates.append('continuous'),_discreteDynamics=lambda _:updates.append('discrete'))
for k in ('FL','FR','RL','RR'):setattr(tr,'r_'+k.lower()+'_foot_world',np.zeros((3,16)))
g.update_pending_prediction(tr,robot,.02)
assert np.allclose(tr.r_fl_foot_world[:,0],actual-com)
assert np.allclose(tr.r_fl_foot_world[:,1],actual-tr.pos_traj_world[:,1])
assert np.allclose(tr.r_fr_foot_world[:,1],g.pending_landings['FR']-tr.pos_traj_world[:,1])
assert updates==['continuous','discrete']
print('Held support lever arms match current COM, future reference and pending footholds.')

from torque_mpc import TorqueLimitedMPC
m=TorqueLimitedMPC.__new__(TorqueLimitedMPC);m.N=16;m.nvars=384
J=np.array([[.1,.2,.3],[.4,.5,.6],[.7,.8,.9]])
m.robot=SimpleNamespace(compute_3x3_foot_Jacobian_world=lambda k:J)
a=m.torque_matrix();v=np.arange(384.)/100
assert np.allclose(np.array(a@v).ravel()[:3],J.T@v[192:195])
assert a.sparsity().nnz()==36
m.robot=SimpleNamespace(compute_3x3_foot_Jacobian_world=lambda k:np.eye(3))
assert a.sparsity()==m.torque_matrix().sparsity()
print('Torque constraint mapping and fixed sparsity tests passed.')

import casadi as ca
m.Q=np.diag([1,1,50,10,20,1,2,2,1,1,1,1]);m.base_velocity_weights=np.array([2,2]);m.hold_braking=False
m.H_const=ca.diag(ca.DM(np.r_[np.tile(2*np.diag(m.Q),m.N),np.full(12*m.N,2e-5)]))
before=np.array(m.H_const);structure=m.H_const.sparsity();m.set_hold_braking(True)
assert m.Q[6,6]==20 and m.Q[7,7]==20
assert float(m.H_const[6,6])==40 and float(m.H_const[18,18])==40
assert m.H_const.sparsity()==structure
m.set_hold_braking(False);assert np.array_equal(np.array(m.H_const),before)
print('Wait-only braking updates linear-cost weights and Hessian, preserves sparsity, and restores baseline.')
