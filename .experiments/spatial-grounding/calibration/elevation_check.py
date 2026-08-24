"""Altitude hypotheses and cross-view checks. No input to production estimates."""
import json
from terrain_fit import cars, projection
from register import pair, side, branch, H, dividers, en, signed, C, root, pose
from scene import cfg, l2, np, pd, transform
from terrain_fit import camera
from terrain_fit import extended
from scipy.optimize import least_squares

stations = json.loads((root/'road_points.json').read_text())
terrain = json.loads((root/'terrain.json').read_text())
assert terrain['points']==stations['points']
assert stations['ways']==[r[1] for r in pair+[side]]
data = pd.DataFrame(terrain['data'])
multi = l2.parse_telemetry(root.parent/'multi.srt',cfg)
controls = pd.read_csv(root/'multi_check.csv').to_numpy()
marks = pd.read_csv(root/'checks.csv')
sat_ref = transform(np.linalg.inv(C),marks[['ref_x','ref_y']])
raw_marks = transform(np.linalg.inv(C@H),marks[['x','y']])
vertical = {'cop30':'egm08','fab30':'egm08','srtm30m':'egm96','aster30m':'egm96'}
ellipsoid = {key:data[key]+data[datum] for key,datum in vertical.items()}
ground = ellipsoid['cop30']
altitude = stations['absolute_m']-ground.junction
f_lens = pd.read_csv(root/'lens.csv').groupby(['clip','seconds']).f.median().median()
f_raw = pose.focal_mm*3840*pose.digital_zoom/cfg.sensor_width_35mm

def visible(line):
    x,y = transform(np.linalg.inv(H),line).T
    return line[(0<=x)&(x<3840)&(0<=y)&(y<2160)]

arms = {k:visible(line) for k,line in dividers.items()}

def local_map(f,h,delta=(0,0,0)):
    # Apply heading first about the drone position; translation remains in east,north.
    mat = np.linalg.inv(projection(f,h,delta[2])[:,[0,1,3]])
    mat[:2] += np.asarray(delta[:2])[:,None]*mat[2]
    return mat

def residuals(f,h,delta=(0,0,0)):
    T = local_map(f,h,delta)@np.linalg.inv(H)
    out = {}
    for k,line in arms.items():
        a = transform(T,line)
        out[k] = np.mean([signed(a,r[2]) for r in pair],axis=0)
    out['branch'] = signed(transform(T,branch),side[2])
    return out

def map_pose(f,h,keep=None):
    # Nuisance transform only: never scale or shear the plane to improve OSM agreement.
    def fun(z):
        e = residuals(f,h,z)
        return np.concatenate([v for k,v in e.items() if keep is None or k in keep])
    fit = least_squares(fun,[0.,0.,0.],bounds=([-30,-30,-10],[30,30,10]),loss='soft_l1')
    assert fit.success
    return fit.x

def road_profile(key,line,dem):
    labels = [name for name in dem.index if name.startswith(key+':')]
    p = en([stations['points'][k][::-1] for k in labels])
    # Associate stations along the same way, never across the opposing carriageway.
    station = np.array([float(k.split(':')[1]) for k in labels])
    center = p[station==0][0]
    s = np.r_[0,np.linalg.norm(np.diff(line,axis=0),axis=1).cumsum()]
    s -= s[np.linalg.norm(line-center,axis=1).argmin()]
    if line[0,0]>line[-1,0]:
        s = -s
    return np.interp(s,station,dem.loc[labels].to_numpy())-dem.junction

def multi_lines(f,h,delta=(0,0,0),dem=None,p=None):
    p = multi.iloc[0].copy() if p is None else p.copy()
    cam = en([p.longitude,p.latitude])+delta[:2]
    p.gimbal_yaw_deg += delta[2]
    p.focal_mm = f*36/3840
    p.relative_altitude_m += h-pose.relative_altitude_m
    mat = camera(p)
    for way in pair:
        key,line = way[1],extended(way)
        z = np.zeros(len(line)) if dem is None else road_profile(key,line,dem)
        rays = np.c_[line-cam,z,np.ones(len(line))] @ mat.T
        rays = rays[rays[:,2]>1]
        yield rays[:,:2]/rays[:,2,None]

def second_errors(f,h,delta=(0,0,0),dem=None,p=None,points=controls):
    # Two projected centre lines bracket the divider. Compare at fixed image rows.
    xs = []
    for line in multi_lines(f,h,delta,dem,p):
        a,b = line[:-1],line[1:]
        out = []
        for y in points[:,1]:
            i = np.where((a[:,1]>y)!=(b[:,1]>y))[0]
            if len(i)!=1:
                out.append(np.nan)
                continue
            u,v = a[i[0]],b[i[0]]
            out.append(u[0]+(y-u[1])*(v[0]-u[0])/(v[1]-u[1]))
        xs.append(out)
    return np.mean(xs,axis=0)-points[:,0]

def evaluate(name,f,h,dem=None):
    size = cars(f,h)
    for aligned in (False,True):
        z = map_pose(f,h) if aligned else np.zeros(3)
        err = residuals(f,h,z)
        marks_m = np.linalg.norm(transform(local_map(f,h,z),raw_marks)-sat_ref,axis=1)
        second = second_errors(f,h,z,dem)
        result = dict(model=name,aligned=aligned,f_px=f,h_m=h,dx=z[0],dy=z[1],yaw=z[2])
        for k,v in err.items():
            result[k] = np.median(abs(v))
        result.update(landmarks_m=np.median(marks_m),cars=size,multi_n=np.isfinite(second).sum(),
                      multi_px=np.nanmedian(abs(second)),multi_worst_px=np.nanmax(abs(second)))
        yield result

def cases():
    yield 'relative',f_raw,pose.relative_altitude_m,None
    yield 'direct_subtract',f_raw,stations['absolute_m']-data.cop30.junction,None
    yield 'terrain_flat',f_raw,altitude,None
    yield 'terrain',f_raw,altitude,ground
    yield 'terrain_lens',f_lens,altitude,ground
    for key,dem in ellipsoid.items():
        if key!='cop30':
            yield key,f_raw,stations['absolute_m']-dem.junction,dem

if __name__=='__main__':
    print('Ground ellipsoid and drone clearance, metres')
    for key,v in ellipsoid.items():
        print(key,round(v.junction,2),round(stations['absolute_m']-v.junction,2))
    for k in [*arms,'both','branch']:
        def target(x):
            e = residuals(f_raw,x[0])
            return np.concatenate([e[s] for s in arms]) if k=='both' else e[k]
        print('OSM only',k,least_squares(target,[90],bounds=(40,160),loss='soft_l1').x)
    metrics = pd.DataFrame([r for case in cases() for r in evaluate(*case)])
    print(metrics.round(2).to_string(index=False))
    metrics.to_csv(root/'elevation_metrics.csv',index=False)
