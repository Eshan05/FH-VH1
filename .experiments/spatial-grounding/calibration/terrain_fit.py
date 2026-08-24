"""Terrain fit. See README.md for study names."""

from scene import root, repo, cfg, pose, pd, np, l2, transform
from scipy.spatial.transform import Rotation
from itertools import product
from register import main, branch, H, pair, side, signed, least_squares, rigid, fit, centre, en, axis
from functools import lru_cache
import json
import re
from mapview import tree, nodes

# --- fleet ---
# Diagnostic only. Reuse L3 detections; no dependence on OSM or imagery.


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


def run_fleet():
    verify()
    for clip in ['approach30','pulse120']:run(clip)


# --- height ---


def projection(f,h,yaw=0):
    p=pose.copy()
    p.relative_altitude_m=h
    p.focal_mm=f*36/3840
    p.gimbal_yaw_deg+=yaw
    return camera(p)

def residual(f,h,yaw=0):
    T=np.linalg.inv(projection(f,h,yaw)[:,[0,1,3]])@np.linalg.inv(H)
    a=transform(T,main)
    b=transform(T,branch)
    return np.mean([signed(a,l) for _,_,l in pair],axis=0),signed(b,side[2])

def fit_height(f,yaw,arm):
    def err(x):return residual(f,x[0],yaw)[arm]
    return least_squares(err,[90],bounds=(40,160),loss='soft_l1').x[0]

def cars(f,h):
    p=projection(f,h)
    inv=np.linalg.inv(p[:,[0,1,3]])
    k=pd.read_csv(root/'approach30_anchors.csv')
    g=pd.read_csv(root/'approach30_fleet.csv').query("prior=='base'").merge(k,left_on=['run','frame'],right_on=['run','source_frame'])
    vals=[]
    for _,a in g.groupby('run'):
        xy=transform(inv,a[['center_x','center_y']])*(1-.75/h)
        u=xy[-1]-xy[0]
        pred=extent(p,xy,np.tile(u/np.linalg.norm(u),(len(a),1)),(4.1,1.75,1.5))
        obs=np.column_stack([a.x2-a.x1,a.y2-a.y1])
        vals.append([a.track.iloc[0],np.median((obs*pred).sum(1)/(obs**2).sum(1))])
    return pd.DataFrame(vals).groupby(0)[1].median().median()


def run_height():
    np.testing.assert_allclose(transform(np.linalg.inv(projection(2560,pose.relative_altitude_m)[:,[0,1,3]])@np.linalg.inv(H),main),main,atol=1e-4)
    rows=[]
    for f in [2560,2750,2820,2900]:
        for yaw in [-2,0,2]:
            a,b=[fit_height(f,yaw,i) for i in range(2)]
            rows.append([f,yaw,a,b,*[np.median(abs(x)) for x in residual(f,a,yaw)]])
        for h in [pose.relative_altitude_m,fit_height(f,0,0)]:
            print(round(f),round(h,2),[round(np.median(abs(x)),2) for x in residual(f,h)],round(cars(f,h),3))
    d=pd.DataFrame(rows,columns='f yaw_delta main_h branch_h main_med branch_med'.split())
    print(d.round(2).to_string(index=False))
    d.to_csv(root/'heights.csv',index=False)


# --- vector_scale ---
# Vector-only scale diagnostics. No imagery, satellite marks or vehicle sizes.


@lru_cache(None)
def profile(s):
    def matrix(z):
        T=rigid(z)
        T[:2,2]+=(1-s)*T[:2,:2]@centre
        T[:2,:2]*=s
        return T
    def residual(z):
        a=transform(matrix(z),main)
        b=transform(matrix(z),branch)
        return np.r_[np.mean([signed(a,r[2]) for r in pair],axis=0),signed(b,side[2]),z[2]/.1]
    f=least_squares(residual,fit.x,loss='soft_l1',bounds=([-30,-30,-.26],[30,30,.26]))
    assert f.success
    return matrix(f.x),np.sqrt(np.mean(f.fun[:-1]**2))

def cross(line,origin,u,v):
    # Intersect a transverse cut with actual finite map segments.
    x=(line-origin)@u
    idx=np.where((x[:-1]>0)!=(x[1:]>0))[0]
    pts=line[idx]+np.diff(line,axis=0)[idx]*(x[idx]/(x[idx]-x[idx+1]))[:,None]
    if not len(pts):return np.nan
    offsets=(pts-origin)@v
    return offsets[np.argmin(abs(offsets))]

def sections(cars):
    for arm,g in cars.groupby('approach'):
        xy=en(g[['lon','lat']])
        u=axis(xy)
        v=u[::-1]*[-1,1]
        along=xy@u
        across=xy@v
        for x in np.arange(np.ceil(along.min()/5)*5,along.max(),5):
            sub=g.assign(offset=across)[abs(along-x)<2.5]
            med=sub.groupby(['direction','track_id']).offset.median().groupby(level=0)
            if len(med.size())!=2 or med.size().min()<3:continue
            y=med.median().to_numpy()
            yield arm,x,u,v,y,med.size().min()


def run_vector_scale():
    import sys
    df=pd.read_csv(root.parent/'class-flow/tracks.csv')
    subset=sys.argv[1] if len(sys.argv)>1 else 'all'
    if subset!='all':
        df=df[df.class_name==subset]
    samples=list(sections(df[df.state=='corridor']))
    rows=[]
    for s in np.round(np.arange(.7,1.601,.01),2):
        T,rms=profile(s)
        R=T[:2,:2]/s
        for arm,x,u,v,y,n in samples:
            origin=transform(T,[x*u+y.mean()*v])[0]
            offsets=[cross(line,origin,R@u,R@v) for _,_,line in pair]
            gap=abs(y[1]-y[0])
            mapped=abs(offsets[1]-offsets[0])
            rows.append([arm,x,n,s,rms,gap,mapped,abs(mapped-s*gap)])
    data=pd.DataFrame(rows,columns='arm section min_tracks scale shape_rms traffic_gap map_gap mismatch'.split())
    data=data.groupby(['arm','section']).filter(lambda d:d.mismatch.notna().all())
    data.to_csv(root/('vector_sections.csv' if subset=='all' else f'vector_sections_{subset}.csv'),index=False)
    p=data.groupby('scale').shape_rms.first()
    print(p.loc[[.8,1.,1.2,1.4]],p.idxmin(),p.min())
    print(data[data.scale==1].groupby('arm').agg({'section':'size','traffic_gap':'median','map_gap':'median'}))
    e=data.groupby(['scale','arm']).mismatch.median().unstack()
    if len(e.columns)!=2:
        print('Insufficient arms for validation',e.idxmin())
        sys.exit()
    for a,b in [e.columns,e.columns[::-1]]:
        s=e[a].idxmin()
        print(a,s,'test',b,e.at[1,b],e.at[s,b])


# --- road_points ---
# Export the matched crossing and along-road sampling locations, before any height fit.


def extended(way):
    # The original map extraction ends before the final bend control rows.
    # Only join a mapped way sharing the exact end node.
    from register import en
    _, key, line = way
    ends = {n.get('ref') for n in tree.find(f"way[@id='{key}']").findall('nd')}
    extensions = json.loads((root/'road_extension.json').read_text())['ways']
    for ext in extensions:
        if not (ends & set(ext['node_ids'])):
            continue
        coords = en(np.array(ext['points'])[:,::-1])
        if ext['node_ids'][0] in ends:
            coords = coords[::-1]
        if np.linalg.norm(line[0]-coords[-1]) < .1:
            return np.vstack([coords[:-1],line])
        if np.linalg.norm(line[-1]-coords[-1]) < .1:
            return np.vstack([line,coords[-2::-1]])
        raise ValueError('Extension junction moved')
    return line

def stations(pair, side):
    def ids(way):
        obj = tree.find(f"way[@id='{way[1]}']")
        return [r.get('ref') for r in obj.findall('nd')]

    # Use shared OSM nodes rather than the camera GPS position or vehicle centroids.
    shared = [set(ids(r)).intersection(ids(side)) for r in pair]
    if any(len(s) != 1 for s in shared):
        raise ValueError('Each carriageway must meet the branch at a unique node')
    junctions = [next(iter(s)) for s in shared]
    origin = np.mean([nodes[k] for k in junctions], axis=0)
    result = {'junction': origin}
    for r, key in zip(pair, junctions):
        line = extended(r)
        i = np.argmin(np.linalg.norm(line-nodes[key], axis=1))
        np.testing.assert_allclose(line[i], nodes[key], atol=1e-5)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]
        arc -= arc[i]
        # Use increasing easting for a reproducible signed distance on this road.
        if line[0,0] > line[-1,0]:
            arc, line = -arc[::-1], line[::-1]
        # Include the bend seen in the second, more oblique clip.
        for m in range(-780,91,30):
            if arc[0] <= m <= arc[-1]:
                result[f'{r[1]}:{m:+d}'] = np.array([np.interp(m,arc,p) for p in line.T])
    for key, p in nodes.items():
        if key in ids(side) and 15 < np.linalg.norm(p-origin) <= 70:
            result['branch:'+key] = p
    def to_ll(p):
        scale = l2.EARTH_RADIUS_M * np.array([np.cos(np.radians(pose.latitude)),1])
        lon,lat = [pose.longitude,pose.latitude] + np.degrees(p/scale)
        return [round(float(lat),8),round(float(lon),8)]
    return {'ways':[r[1] for r in pair+[side]], 'nodes':junctions,
            'points':{k:to_ll(p) for k,p in result.items()}}

def telemetry(path):
    text = path.read_text(encoding='utf-8-sig')
    pairs = np.array(re.findall(r'rel_alt:\s*([-\d.]+)\s+abs_alt:\s*([-\d.]+)',text),float)
    assert len(pairs) and len(pairs)==text.count('FrameCnt:')
    offsets = pairs[:,1]-pairs[:,0]
    return {'records':len(pairs),'median_absolute':float(np.median(pairs[:,1])),
            'absolute_minus_relative_m':[round(float(v),4) for v in (offsets.min(),np.median(offsets),offsets.max())]}


def run_road_points():
    data = stations(pair,side)
    data['srt'] = [telemetry(repo/'artifacts/l3/verified/intersection.srt'),telemetry(root.parent/'multi.srt')]
    data['relative_m'] = float(pose.relative_altitude_m)
    data['absolute_m'] = round(data['relative_m']+data['srt'][0]['absolute_minus_relative_m'][1],4)
    print(data)
    (root/'road_points.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "fleet": run_fleet,
        "height": run_height,
        "vector_scale": run_vector_scale,
        "road_points": run_road_points,
    })
