"""Joint-limited endpoint search on a separate MuJoCo data object."""
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares

def solve_body_reach(model,data,feet,leg,landing,all_terrain=False):
    copy=mj.MjData(model);q0=data.qpos.copy();copy.qpos[:]=q0;mj.mj_forward(model,copy)
    names=('FL','FR','RL','RR');fg=[feet[k] for k in names]
    targets=copy.geom_xpos[fg].copy();targets[names.index(leg)]=landing
    support=targets[[i for i,k in enumerate(names) if k!=leg],:2]
    bary_matrix=np.vstack([support.T,np.ones(3)])
    base=model.body('base').id
    def support_weights():
        return np.linalg.lstsq(bary_matrix,np.r_[copy.subtree_com[base,:2],1.],rcond=None)[0]
    ids=[model.joint(k+'_'+n+'_joint').id for k in names for n in ('hip','thigh','calf')];qa=model.jnt_qposadr[ids]
    plane=model.geom('plane5_geom').id
    links=[g for g in range(model.ngeom) if model.geom_contype[g] and g not in fg and model.body(model.geom_bodyid[g]).name.startswith(names)]
    terrain=[plane]
    if all_terrain:
        terrain=[model.geom(n).id for n in ('floor','test_block_geom','test_platform_geom','second_block_geom','second_platform_geom','plane5_geom','plane3_geom','plane4_geom','high_block_geom')]
        terrain=[g for g in terrain if model.geom(g).name=='floor' or np.all(np.abs(copy.geom_xpos[g,:2]-q0[:2])<model.geom_size[g,:2]+.8)]
        links=[g for g in range(model.ngeom) if model.geom_contype[g] and g not in fg and 0<model.geom_bodyid[g]<model.body('test_block').id]
    def clearances():return [mj.mj_geomDistance(model,copy,g,t,.1,None) for g in links for t in terrain]
    lo=np.r_[[-.08,-.08,-.10],model.jnt_range[ids,0]+.05];hi=np.r_[[.08,.08,.03],model.jnt_range[ids,1]-.05]
    def install(x):
        copy.qpos[:]=q0;copy.qpos[:3]+=x[:3];copy.qpos[qa]=x[3:];mj.mj_forward(model,copy)
    def residual(x):
        install(x);gaps=clearances()
        return np.r_[100*(copy.geom_xpos[fg]-targets).ravel(),100*np.minimum(np.array(gaps)-.003,0),10*np.minimum(support_weights()-.1,0),2*x[:3],.01*(x[3:]-q0[qa])]
    sol=least_squares(residual,np.clip(np.r_[np.zeros(3),q0[qa]],lo,hi),bounds=(lo,hi),max_nfev=80,ftol=1e-7,xtol=1e-7,gtol=1e-7)
    install(sol.x);errors=np.linalg.norm(copy.geom_xpos[fg]-targets,axis=1)
    gap=min(clearances())
    weights=support_weights()
    return dict(accepted=bool(max(errors)<.002 and gap>=.002 and min(weights)>=.08),delta=sol.x[:3].tolist(),errors=errors.tolist(),gap=float(gap),support_weights=weights.tolist(),evaluations=sol.nfev,terrain=[model.geom(g).name for g in terrain])
