"""Use the physical collision-sphere center as the controller foot point."""
import numpy as np
import mujoco as mj

def align_foot_frames(robot,model):
    changes=[]
    for leg in ('FL','FR','RL','RR'):
        geoms=[g for g in range(model.ngeom) if model.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE and model.geom_contype[g] and model.body(model.geom_bodyid[g]).name==leg+'_calf']
        assert len(geoms)==1,(leg,geoms)
        g=geoms[0];frame=robot.model.frames[getattr(robot,leg+'_foot_id')]
        assert robot.model.names[frame.parentJoint]==leg+'_calf_joint'
        joint=model.joint(leg+'_calf_joint').id
        assert np.allclose(model.jnt_pos[joint],0)
        old=frame.placement.translation.copy()
        frame.placement.translation=np.array(model.geom_pos[g])
        changes.append(dict(leg=leg,old=old.tolist(),new=frame.placement.translation.tolist()))
    robot.update_model(robot.current_config.get_q(),robot.current_config.get_dq())
    return changes
