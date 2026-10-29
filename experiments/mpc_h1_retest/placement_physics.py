"""Exogenous placement-time properties, separate from locomotion tuning."""
import numpy as np
import mujoco as mj

def apply_properties(model,data,body,properties):
    bid=model.body(body).id;gid=model.geom(body+'_geom').id
    mass=float(properties['mass']);mu=float(properties['friction'])
    if not np.isfinite(mass) or not .5<=mass<=1.5:raise ValueError('placement mass outside [0.5,1.5] kg')
    if not np.isfinite(mu) or mu<=0:raise ValueError('invalid block friction')
    previous=dict(mass=float(model.body_mass[bid]),inertia=model.body_inertia[bid].tolist(),friction=model.geom_friction[gid].tolist())
    changed=mass!=model.body_mass[bid]
    if changed:
        model.body_inertia[bid]*=mass/model.body_mass[bid]
        model.body_mass[bid]=mass
        # Recompute model constants using scratch data, never the live robot state.
        mj.mj_setConst(model,mj.MjData(model))
    model.geom_friction[gid,0]=mu
    half=model.geom_size[gid]
    expected=mass/3*np.array([half[1]**2+half[2]**2,half[0]**2+half[2]**2,half[0]**2+half[1]**2])
    if not np.allclose(model.body_inertia[bid],expected):raise ValueError('box inertia mismatch')
    return dict(time=float(data.time),body=body,previous=previous,mass=float(model.body_mass[bid]),inertia=model.body_inertia[bid].tolist(),geom_friction=model.geom_friction[gid].tolist())

def enable_block_contact_friction(model):
    """Block priority selects its friction; assert other mixed properties equal."""
    ids=[i for i in range(model.ngeom) if model.geom_contype[i] or model.geom_conaffinity[i]]
    for field in ('geom_condim','geom_solref','geom_solimp','geom_margin','geom_gap','geom_solmix','geom_priority'):
        value=getattr(model,field)[ids]
        if not np.all(value==value[0]):raise ValueError('nonuniform contact property: '+field)
    for name in ('test_block_geom','second_block_geom','high_block_geom'):
        model.geom_priority[model.geom(name).id]=1
