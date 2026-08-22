from geometry_local import *
from approach_views import register
cv2.setNumThreads(2)
axes=[b.axis for b,p in stream("I").lanes if b.key.startswith("NW-E/paint")]
v=(axes[1]-axes[0])/2
corners=np.vstack([(axes[0]-v)[[0,-1]],(axes[1]+v)[[-1,0]]])[[0,3,2,1]]
roads=[];views=[];mats=[];errors=[]
frames=list(range(230*30,276*30,6))
for f,a,h,n,e in register(frames):
    poly=transform(np.linalg.inv(mapping("I",h)),corners)
    mat=cv2.getPerspectiveTransform(np.float32(poly),np.float32([[0,0],[64,0],[64,320],[0,320]]))
    roads.append(cv2.warpPerspective(a,mat,(64,320)))
    views.append(cv2.resize(a[:1200,2240:],(640,480),interpolation=cv2.INTER_AREA))
    mats.append(mat@np.array([[2.5,0,2240],[0,2.5,0],[0,0,1]]))
    errors.append(e)
assert len(roads)==len(frames)
np.savez(out/'early-I.npz',frames=frames,roads=roads,views=views,mats=mats)
print(len(roads),max(errors))
