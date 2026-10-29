"""Read-only comparison of the two physical MuJoCo models at the same pose."""
import json
from pathlib import Path
import mujoco as mj

root=Path(__file__).resolve().parents[2]
result={}
for name,path in [('upstream',root/'experiments/go2_convex_mpc_upstream/models/MJCF/go2/scene.xml'),('current',root/'go2_rl_gym/resources/robots/go2/flat.xml')]:
    m=mj.MjModel.from_xml_path(str(path));d=mj.MjData(m)
    d.qpos[:]=[0,0,.27,1,0,0,0]+[0,.9,-1.8]*4;mj.mj_forward(m,d)
    result[name]=dict(mass=float(m.body_subtreemass[1]),joint_order=[m.joint(j).name for j in range(1,m.njnt)],actuators=[dict(name=m.actuator(a).name,joint=m.joint(m.actuator_trnid[a,0]).name,range=m.actuator_ctrlrange[a].tolist()) for a in range(m.nu)],foot_centers={m.body(m.geom_bodyid[g]).name:d.geom_xpos[g].tolist() for g in range(m.ngeom) if m.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(('FL','FR','RL','RR'))})
out=root/'diagnostics/mpc_trot_2026-09-10';out.mkdir(exist_ok=True)
(out/'model_audit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
