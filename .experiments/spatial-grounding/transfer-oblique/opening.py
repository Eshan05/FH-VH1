from collect import multi
from geometry_local import *
roads=[];views=[];mats=[];errors=[]
for f,a,h,n,e in multi(0,2820):
    mat=cv2.getPerspectiveTransform(quad[[3,2,1,0]],np.float32([[0,0],[64,0],[64,320],[0,320]]))@h
    roads.append(cv2.warpPerspective(a,mat,(64,320)))
    views.append(a[400:848,2540:2988].copy())
    mats.append(mat@np.array([[1,0,2540],[0,1,400],[0,0,1]]))
    errors.append(e)
print(len(roads),max(errors))
np.savez(out/'O-road.npz',frames=np.arange(0,2820,6),roads=roads,views=views,mats=mats,errors=errors)
