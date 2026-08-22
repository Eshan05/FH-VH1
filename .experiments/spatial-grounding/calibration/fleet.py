"""Diagnostic only. Reuse L3 detections; no dependence on OSM or imagery."""
from scene import root,repo,cfg,pose,pd,np,l2,transform
from scipy.spatial.transform import Rotation
from itertools import product

# Forward camera matrix composed independently of L2's ray construction.
def camera(p):
    R=Rotation.from_euler('ZXY',[-p.gimbal_yaw_deg,p.gimbal_pitch_deg,p.gimbal_roll_deg],degrees=True).as_matrix()
    axes=R@np.array([[1,0,0],[0,0,1],[0,-1,0]])
    f=3840*p.focal_mm*p.digital_zoom/36
    K=np.array([[f,0,1920],[0,f,1080],[0,0,1]])
    return K@axes.T@np.column_stack([np.eye(3),[0,0,-p.relative_altitude_m]])

def verify():
    uv=np.array(list(product(np.linspace(0,3840,9),np.linspace(0,2160,7))))
    for angles in [None,(33,-78,8),(-110,-56,-9),(0,-90,0)]:
        p=pose.copy()
        if angles:p[['gimbal_yaw_deg','gimbal_pitch_deg','gimbal_roll_deg']]=angles
        q=l2.project_ground_points(pd.DataFrame(uv,columns=['bottom_x','bottom_y']),cfg,p)
        xy=q[['ground_east_m_raw','ground_north_m_raw']].to_numpy()
        h=camera(p)[:,[0,1,3]]
        err=np.linalg.norm(transform(h,xy)-uv,axis=1).max()
        print(angles,err)
        assert err<1e-7

sign=np.array(list(product([-1,1],repeat=3)))
def extent(P,pos,u,dims):
    length,width,height=dims
    v=u[:,::-1]*[-1,1]
    corners=pos[:,None,:]+(u[:,None,:]*length*sign[None,:,0,None]+v[:,None,:]*width*sign[None,:,1,None])/2
    z=np.broadcast_to((sign[:,2]+1)*height/2,corners.shape[:2])
    pts=np.dstack([corners,z,np.ones_like(z)])@P.T
    return np.ptp(pts[:,:,:2]/pts[:,:,2:],axis=1)

def run(name):
    d=pd.read_csv(repo/'artifacts/l3'/name/'kinematics.csv')
    p=d.iloc[0]
    P=camera(p)
    inv=np.linalg.inv(P[:,[0,1,3]])
    d=d[d.kinematics_valid & (d.class_name=='car')].copy()
    if name=='approach30':
        mats={int(r[0]):r[1:].reshape(3,3) for r in np.loadtxt(repo/'dataset/artifacts/l3/geotrax_intersection_330_360/Intersection_Merged_vid_transf.txt',delimiter=',')}
        mats[9890]=np.eye(3)
        for f,g in d.groupby('source_frame'):
            for cols in [['center_x','center_y'],['bottom_x','bottom_y']]:
                d.loc[g.index,cols]=transform(mats[f],g[cols])
    d=d.sort_values(['track_id','time_seconds'])
    center=transform(inv,d[['center_x','center_y']])
    bottom=transform(inv,d[['bottom_x','bottom_y']])
    foot=center*(1-.75/p.relative_altitude_m)
    for tag,a in [('bottom',bottom),('center',center),('foot',foot)]:
        d[[tag+'E',tag+'N']]=a
    dt=d.groupby('track_id').time_seconds.diff()
    d['run']=((dt.isna())|(dt>.31)|(dt<=0)).cumsum()
    d['clean']=(d.confidence>=.6)&(d.x1>5)&(d.y1>5)&(d.x2<3835)&(d.y2<2155)
    d['range_m']=np.linalg.norm(foot,axis=1)
    for tag in ['bottom','center','foot']:
        xy=d.groupby('run')[[tag+'E',tag+'N']]
        t=d.groupby('run').time_seconds
        d[tag+'_speed']=np.linalg.norm(xy.shift(-2)-xy.shift(2),axis=1)/(t.shift(-2)-t.shift(2))
    d.to_csv(root/(name+'_anchors.csv'),index=False)
    rows=[]
    for idx,g in d.groupby('run'):
        g=g[g.clean]
        if len(g)<8:continue
        xy=g[['footE','footN']].to_numpy()
        span=np.linalg.norm(xy[-1]-xy[0])
        if span<12:continue
        u=(xy[-1]-xy[0])/span
        if np.max(abs((xy-xy[0])@np.array([-u[1],u[0]])))>1:continue
        obs=np.column_stack([g.x2-g.x1,g.y2-g.y1])
        for label,dims in [('flat',(4.1,1.75,0)),('small',(3.8,1.65,1.45)),('base',(4.1,1.75,1.5)),('large',(4.5,1.85,1.65))]:
            pred=extent(P,xy,np.tile(u,(len(g),1)),dims)
            ratio=(pred*obs).sum(1)/(obs**2).sum(1)
            for i,r in enumerate(g.itertuples()):
                rows.append([idx,r.track_id,r.source_frame,label,ratio[i],r.range_m,r.foot_speed,*pred[i],r.time_seconds])
    scores=pd.DataFrame(rows,columns='run track frame prior factor depth speed width_px height_px time'.split())
    assert len(scores)
    scores.to_csv(root/(name+'_fleet.csv'),index=False)
    print(name,'depth coverage',d.range_m.quantile([.1,.9]).tolist())
    print(scores.groupby(['prior','track']).factor.median().groupby(level=0).agg(['size','median']))
    print('one-second-ish speeds, slow proxy')
    cols=['bottom_speed','center_speed','foot_speed']
    slow=d[d.clean & (d.speed_kmh==0)].groupby('track_id')[cols].median().dropna()
    print(len(slow),slow.median().to_list())
    diffs=[]
    for idx,g in scores[scores.prior=='base'].dropna().groupby('run'):
        if g.depth.max()-g.depth.min()<10 or len(g)<8 or g.speed.min()<2:continue
        near=g.nsmallest(len(g)//3,'depth')
        far=g.nlargest(len(g)//3,'depth')
        diffs.append([idx,g.track.iloc[0],np.sign(g.depth.iloc[-1]-g.depth.iloc[0]),far.speed.median()/near.speed.median(),far.factor.median()/near.factor.median()])
    paired=pd.DataFrame(diffs,columns='run track direction speed_ratio factor_ratio'.split())
    print(paired.groupby('direction').agg({'run':'size','speed_ratio':'median','factor_ratio':'median'}))
    paired.to_csv(root/(name+'_depth.csv'),index=False)

if __name__=='__main__':
    verify()
    for clip in ['approach30','pulse120']:run(clip)
