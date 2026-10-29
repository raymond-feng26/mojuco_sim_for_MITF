import numpy as np
from clearance_feedback import ClearanceFeedback

points=np.array([[0,0,0],[0,0,.04],[0,.06,.04],[0,.06,0]])
f=ClearanceFeedback(points,0.)
f.update(.5,points[1],-.001,True)
assert f.phase==0, 'Elapsed time must not override collision'
f.update(.6,points[0],.01,True)
assert f.phase==0, 'Clearance alone must not override tracking error'
f.update(.7,points[1],.01,True)
f.update(.73,points[1],.01,True)
assert f.phase==1
elapsed=f.elapsed
_,velocity=f.update(1.,points[2],.01,False)
assert f.elapsed==elapsed and not velocity.any()
f.update(1.3,points[1],.01,True)
assert f.phase==1, 'Do not lower before forward tracking'
f.update(1.4,points[2],.01,True)
f.update(1.43,points[2],.01,True)
assert f.phase==2
print('Collision, tracking, support-loss and measured-transition checks passed.')
