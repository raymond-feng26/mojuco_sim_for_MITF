"""Predeclare exogenous perturbations; reject initial static-box intersections."""
import math,random,xml.etree.ElementTree as ET
NOMINAL={1:[1.2,0,.075],2:[-.4,0,.075],3:[-.5,-1.1,.375],4:[2.7,.8,.075],5:[2.8,-2.2,.45]}

def platforms_from_scene(path):
    result=[]
    for b in ET.parse(path).getroot().find('worldbody').findall('body'):
        if b.find('freejoint') is not None:continue
        g=b.find('geom')
        if g is not None and g.get('type')=='box':
            assert b.get('quat') is None and b.get('euler') is None
            result.append((b.get('name'),list(map(float,b.get('pos').split())),list(map(float,g.get('size').split()))))
    return result

def intersections(index,delta,platforms):
    p=[NOMINAL[index][0]+delta[0],NOMINAL[index][1]+delta[1],NOMINAL[index][2]];hz=.15 if index==5 else .075
    a=math.radians(delta[2]);u=(math.cos(a),math.sin(a));v=(-u[1],u[0]);hits=[]
    for name,c,size in platforms:
        if min(p[2]+hz,c[2]+size[2])-max(p[2]-hz,c[2]-size[2])<=1e-8:continue
        penetrating=True
        for n in ((1,0),(0,1),u,v):
            distance=abs(sum((p[j]-c[j])*n[j] for j in (0,1)))
            radius=.3*(abs(sum(u[j]*n[j] for j in (0,1)))+abs(sum(v[j]*n[j] for j in (0,1))))+sum(size[j]*abs(n[j]) for j in (0,1))
            if radius-distance<=1e-8:penetrating=False;break
        if penetrating:hits.append(name)
    return hits

def build_cases(scene,seed=471143):
    platforms=platforms_from_scene(scene)
    assert all(not intersections(i,[0,0,0],platforms) for i in NOMINAL)
    assert intersections(1,[.005,0,0],platforms)==['test_platform']
    assert not intersections(1,[-.005,0,0],platforms)
    assert intersections(5,[-.005,0,0],platforms)==['plane3']
    assert intersections(5,[.005,0,0],platforms)==['plane4']
    assert not intersections(5,[0,.02,0],platforms)
    rng=random.Random(seed);cases=[];rejections={str(i):0 for i in NOMINAL}
    for i in range(60):
        cases.append(dict(case_id=f'start_{i:02d}',group='start',start=[rng.uniform(-.02,.02),rng.uniform(-.02,.02),rng.uniform(-2,2)],placements={}))
    for i in range(60):
        index=i%5+1
        while True:
            delta=[0,rng.uniform(-.02,.02),0] if index==5 else [rng.uniform(-.02,.02),rng.uniform(-.02,.02),rng.uniform(-2,2)]
            if not intersections(index,delta,platforms):break
            rejections[str(index)]+=1
        cases.append(dict(case_id=f'placement_{i:02d}',group='placement',start=[0,0,0],placements={str(index):delta}))
    return dict(seed=seed,cases=cases,rejected_initial_intersections=rejections,platforms=platforms,
        domain='Start: independent uniform xy +/-2cm and yaw +/-2deg. P1-P4: same proposal conditioned on no static-platform intersection. P5: y only +/-2cm; zero-clearance x slot disallows local nonzero x/yaw. Single placement perturbed per trial,12 per index. No claim for simultaneous errors, invalid intersecting poses, friction variation or arbitrary states.')

if __name__=='__main__':
    import json,sys
    result=build_cases(sys.argv[1]);print(json.dumps({k:v for k,v in result.items() if k!='cases'},indent=2));print('cases',len(result['cases']))
