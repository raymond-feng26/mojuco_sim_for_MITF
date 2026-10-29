"""Exogenous trial perturbations; no controller tuning per case."""
import json,math
NOMINAL={1:[1.2,0,.075],2:[-.4,0,.075],3:[-.5,-1.1,.375],4:[2.7,.8,.075],5:[2.8,-2.2,.45]}
RISERS={1:(0,1,1.5),2:(1,-1,.3),3:(1,-1,1.4),4:(1,-1,-.5),5:(0,1,3.1)}
def adjacent_overlap(index,delta):
    axis,sign,face=RISERS[index];yaw=math.radians(delta[2])
    half=.3*(abs(math.cos(yaw))+abs(math.sin(yaw)))
    return max(0.,sign*(NOMINAL[index][axis]+delta[axis])+half-face)
def read_trial(path):
    spec={'start':[0.,0.,0.],'placements':{}} if path is None else json.loads(path.read_text())
    if set(spec)-{'start','placements','case_id','placement_physics'}:raise ValueError('Unknown trial fields')
    physics=spec.get('placement_physics',{})
    if physics:
        if set(physics)!=set(map(str,range(1,6))):raise ValueError('physics must specify all five placements')
        for values in physics.values():
            if set(values)!={'mass','friction'}:raise ValueError('expected mass and friction')
            if not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v) for v in values.values()):raise ValueError('nonfinite physics')
            if not .5<=values['mass']<=1.5 or not .5<=values['friction']<=1.5:raise ValueError('invalid physics range')
    for delta in [spec.get('start',[0.,0.,0.]),*spec.get('placements',{}).values()]:
        if len(delta)!=3 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in delta):raise ValueError('Each perturbation is dx_m, dy_m, yaw_deg')
        if abs(delta[0])>.05 or abs(delta[1])>.05 or abs(delta[2])>5:raise ValueError('Outside declared perturbation domain')
    if any(k not in ('1','2','3','4','5') for k in spec.get('placements',{})):raise ValueError('Placement index must be 1..5')
    if any(adjacent_overlap(int(k),delta)>1e-8 for k,delta in spec.get('placements',{}).items()):raise ValueError('Placement overlaps adjacent platform; invalid physical trial')
    return spec
