"""Infer down from vertical-line consensus across the two views, independently of the map."""
from angle_check import load_points,solve,relpose
from rotation import multi_file,capfile,read_at,multi,tel,cv2,root,intrinsic
from scene import np,pd,pose
from scipy.optimize import least_squares

def segments(gray):
    raw=cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1,4)
    length=np.linalg.norm(raw[:,2:]-raw[:,:2],axis=1)
    # One vote per spatial cell and orientation bin limits the influence of repeated textures.
    tall=raw[(length>90)&(raw[:,1]>230)&(raw[:,3]>230)]
    tall=tall[np.argsort(-np.linalg.norm(tall[:,2:]-tall[:,:2],axis=1))]
    c=(tall[:,:2]+tall[:,2:])/2
    a=np.mod(np.arctan2(tall[:,3]-tall[:,1],tall[:,2]-tall[:,0]),np.pi)
    return tall[np.unique(np.c_[c//120,a//.1],axis=0,return_index=True)[1]]

def lines(v):
    d=v[:,2:]-v[:,:2]
    length=np.linalg.norm(d,axis=1)
    return (v[:,2:]+v[:,:2])/2,d[:,::-1]*[-1,1]/length[:,None],length

def estimate(views,f,ref=pose):
    terms=[]
    for seg,R in views:
        c,n,le=lines(seg)
        terms.append((c,n,np.clip(le/150,.6,2),intrinsic(f)@R))
    def offsets(z):
        pitch,roll=np.radians(z)
        down=np.array([np.cos(pitch)*np.sin(roll),np.cos(pitch)*np.cos(roll),-np.sin(pitch)])
        for c,n,w,B in terms:
            ray=B@down
            u=ray[:2]-ray[2]*c
            err=np.sum(u*n,axis=1)/np.maximum(np.linalg.norm(u,axis=1),1e-9)
            yield err,w
    def score(z):
        return sum((w/(1+(e/.009)**2)).sum()/len(w) for e,w in offsets(z))
    grid=[(p,r) for p in np.arange(ref.gimbal_pitch_deg-6,ref.gimbal_pitch_deg+6.1,.25)
                for r in np.arange(-4,4.1,.25)]
    z=max(grid,key=score)
    def residual(z):
        return np.concatenate([np.sqrt(w/len(w))*e/np.hypot(.009,e) for e,w in offsets(z)])
    ans=least_squares(residual,z).x
    return ans,[abs(e)<.012 for e,w in offsets(ans)]

def run(sec):
    points,R=load_points(sec)
    z,_=solve(points,R)
    a,pa=read_at(capfile,tel,sec)
    b,_=read_at(multi_file,multi,sec if sec<=300 else 0)
    views=[(segments(a),np.eye(3)),(segments(b),relpose(z,R))]
    for use in [views[:1],views[1:],views]:
        ans,idx=estimate(use,z[0],pa)
        print(sec,ans.round(3),[(int(np.sum(m)),len(m)) for m in idx])
    images=[]
    for gray,(v,_),ids in zip([a,b],views,idx):
        im=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
        for x,y,X,Y in v[ids].astype(int):
            cv2.line(im,(x,y),(X,Y),(40,250,240),9,16)
        images.append(cv2.resize(im,(800,450),interpolation=cv2.INTER_AREA))
    cv2.imwrite(str(root/f'gravity-{sec}.jpg'),np.vstack(images))
    return [sec,*ans]

if __name__=='__main__':
    result=[run(s) for s in [330,0,120,240]]
    pd.DataFrame(result,columns=['sec','pitch','roll']).to_csv(root/'gravity.csv',index=False)
