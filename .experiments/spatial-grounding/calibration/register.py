from mapview import *
import json
from scipy.optimize import least_squares
cv2.setRNGSeed(0)
def en(p):
    return np.radians(np.array(p)-[pose.longitude,pose.latitude])*l2.EARTH_RADIUS_M*[np.cos(np.radians(pose.latitude)),1]
features=json.loads((root.parent/'class-flow/traffic.geojson').read_text())['features']
def link_geometry(features):
    # discover.py writes both directions with the same divider as the first half.
    links,dividers=[],{}
    for f in features:
        if f['properties']['role']!='estimated link':
            continue
        arm,_=f['properties']['link'].rsplit('-',1)
        ring=en(f['geometry']['coordinates'][0][:-1])
        if len(ring)<4 or len(ring)%2:
            raise ValueError('Invalid link ring')
        links.append(ring)
        line=ring[:len(ring)//2]
        if not np.allclose(dividers.setdefault(arm,line),line,atol=1e-5,rtol=0):
            raise ValueError(f'Inconsistent divider for {arm}')
    if len(dividers)!=2:
        raise ValueError('Expected two main-road arms')
    return links,dict(sorted(dividers.items()))

links,dividers=link_geometry(features)
main=np.vstack(list(dividers.values()))
spines=[en(f['geometry']['coordinates']) for f in features if f['properties']['role']=='side approach']
spines=[a[::-1] if f['properties']['travel']=='in' else a for a,f in zip(spines,[f for f in features if f['properties']['role']=='side approach'])]
branch=np.mean([a[:min(map(len,spines))] for a in spines],axis=0)
def axis(p):return np.linalg.svd(p-p.mean(0),full_matrices=False)[2][0]
def signed(p,line):
    a=np.diff(line,axis=0)
    length=np.linalg.norm(a,axis=1)
    ok=length>1e-5
    u=a[ok]/length[ok,None]
    diff=p[:,None,:]-line[:-1][ok]
    dist=np.einsum('ijk,jk->ij',diff,u)
    residual=diff-u*np.clip(dist,0,length[ok])[:,:,None]
    ix=np.linalg.norm(residual,axis=2).argmin(1)
    return (residual[np.arange(len(p)),ix]*u[ix,::-1]*[-1,1]).sum(1)
def nearby(pts,roadtypes):
    result=[]
    for key,(line,kind) in roads.items():
        if kind not in roadtypes:continue
        p=transform(np.linalg.inv(C),line)
        dp=np.diff(p,axis=0)
        unit=dp/np.maximum(np.linalg.norm(dp,axis=1,keepdims=True),1e-6)
        dot=unit@axis(pts)
        valid=abs(dot)>.85
        if not valid.any():continue
        along=((pts.mean(0)-p[:-1])*unit).sum(1)
        delta=p[:-1]+unit*np.clip(along,0,np.linalg.norm(dp,axis=1))[:,None]-pts.mean(0)
        score=np.where(valid,np.linalg.norm(delta,axis=1),np.inf)
        j=score.argmin()
        if score[j]<35:result.append((score[j],key,p if dot[j]>0 else p[::-1]))
    return sorted(result,key=lambda r:r[0])
pair=nearby(main,{'primary','secondary','trunk'})[:2]
side=nearby(branch,{'tertiary','residential','secondary'})[0]
def rigid(z):
    x,y,t=z
    R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return np.vstack([np.column_stack([R,centre+[x,y]-R@centre]),[0,0,1]])
def res(z):
    M=rigid(z)
    a=transform(M,main)
    b=transform(M,branch)
    return np.r_[np.mean([signed(a,r[2]) for r in pair],axis=0),signed(b,side[2]),z[2]/.1]
fit=least_squares(res,[0.,0.,0.],loss='soft_l1',bounds=([-30,-30,-.26],[30,30,.26]))
M=rigid(fit.x)
def visual():
    # Restrict both feature sets to roads, excluding elevated building roofs.
    mask=np.zeros((1024,1024),np.uint8)
    for a in links:cv2.fillPoly(mask,[np.int32(transform(C,a))],255)
    cv2.polylines(mask,[np.int32(transform(C,branch))],False,255,65)
    cv2.circle(mask,tuple(np.int32(transform(C,[main.mean(0)])[0])),65,255,-1)
    detector=cv2.SIFT_create(contrastThreshold=.015)
    keys=[]
    for name,m in [('ortho',mask),('sat',cv2.dilate(mask,np.ones((151,151),np.uint8)))]:
        im=cv2.imread(str(root/(name+'.jpg')),0)
        keys.append(detector.detectAndCompute(im,m))
    (k,a),(l,b)=keys
    matches=[(k[i.queryIdx].pt,l[i.trainIdx].pt) for i,j in cv2.BFMatcher().knnMatch(a,b,k=2) if i.distance<.8*j.distance]
    reverse={(j1.trainIdx,j1.queryIdx) for j1 in cv2.BFMatcher().match(b,a)}
    unique={(k[i.queryIdx].pt,l[i.trainIdx].pt) for i,j in cv2.BFMatcher().knnMatch(a,b,k=2) if i.distance<.8*j.distance and (i.queryIdx,i.trainIdx) in reverse}
    if __name__=='__main__':print('ratio matches',len(matches),'mutual',len(unique))
    matches=sorted(unique)
    if len(matches)<3:return len(matches),0,None
    x,y=np.array(matches).transpose(1,0,2)
    A,ok=cv2.estimateAffinePartial2D(x.copy(),y.copy(),method=cv2.RANSAC,ransacReprojThreshold=6)
    if A is None:return len(matches),0,None
    count=int(ok.sum())
    if __name__=='__main__':print('inliers', np.c_[x,y][ok.ravel()>0].round(),A)
    if count<8 or np.linalg.norm(A[:,0])<.7 or np.linalg.norm(A[:,0])>1.4:return len(matches),count,None
    return len(matches),count,np.linalg.inv(C)@np.vstack([A,[0,0,1]])@C
if __name__=='__main__':
    print('main and side',[(i[0],i[1]) for i in pair+[side]],transform(C,branch).round(0))
    print('rigid',fit.x,'rms',*[np.mean(res(z)[:-1]**2)**.5 for z in ([0,0,0],fit.x)])
    print('visual',visual())
    marks=pd.read_csv(root/'checks.csv')
    a=transform(np.linalg.inv(C),marks[['x','y']])
    b=transform(np.linalg.inv(C),marks[['ref_x','ref_y']])
    for name,h in [('telemetry',np.eye(3)),('roads',M)]:
        marks[name]=np.linalg.norm(transform(h,a)-b,axis=1)
    print(marks.round(2))
    marks.to_csv(root/'errors.csv',index=False)
    print('span',np.linalg.norm(a[0]-a[1]),np.linalg.norm(b[0]-b[1]))
