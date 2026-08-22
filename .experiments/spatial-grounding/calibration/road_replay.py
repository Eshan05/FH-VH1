"""Geometry-only alternative L4 replay; preserve identities and avoid stale speed labels."""
import json
from mapview import tree,nodes
from register import H,en,pair,l2
from transfer import np,pd,root,f,pose,road_h,altitude,map_pose,local_map,transform

def expected_rows(k):
    ref=pd.read_csv(root.parent/'links.csv')[['frame','id','expected']]
    merged=pd.read_csv(root.parent/'class-flow/merged.csv')
    aliases={(r.source_frame,int(i)):r.track_id for r in merged.itertuples() for i in r.members.split()}
    ref['track_id']=[aliases.get((r.frame,r.id),r.id) for r in ref.itertuples()]
    ref=ref.rename(columns={'frame':'source_frame'})
    out=ref.merge(k.reset_index(),on=['source_frame','track_id'],validate='1:1')
    assert len(out)==len(ref)
    return out

def nearest(xy):
    # Raw OSM node order carries the direction on one-way roads. No heading filter.
    dist={}
    for _,key,_ in pair:
        way=tree.find(f"way[@id='{key}']")
        assert way.find("tag[@k='oneway']").get('v')=='yes'
        line=np.array([nodes[n.get('ref')] for n in way.findall('nd')])
        v=np.diff(line,axis=0)
        assert np.all(np.linalg.norm(v,axis=1)>0)
        distances=[]
        for start in range(0,len(xy),512):
            d=xy[start:start+512,None,:]-line[:-1]
            t=np.clip((v*d).sum(2)/(v*v).sum(1),0,1)
            distances.append(np.linalg.norm(d-t[:,:,None]*v,axis=2).min(1))
        dist['E' if line[-1,0]>line[0,0] else 'W']=np.concatenate(distances)
    assert set(dist)=={'E','W'}
    return np.where(dist['E']<dist['W'],'E','W')

def export(k,xy,pixels,T,delta):
    ll=np.degrees(xy/l2.EARTH_RADIUS_M/[np.cos(np.radians(pose.latitude)),1])+[pose.longitude,pose.latitude]
    ll=np.round(ll,8)
    back=transform(np.linalg.inv(T),en(ll))
    assert np.linalg.norm(back-pixels,axis=1).max()<.1
    stride=int(k.groupby('path_id').source_frame.diff().mode().iloc[0])
    sections=(k.path_id.ne(k.path_id.shift()) | k.source_frame.diff().ne(stride)).cumsum()
    features=[]
    for _,g in k.groupby(sections):
        a=g.iloc[0]
        coords=ll[g.index].tolist()
        geom={'type':'Point','coordinates':coords[0]} if len(g)==1 else {'type':'LineString','coordinates':coords}
        meta={'track':int(a.track_id),'path':int(a.path_id),'first_frame':int(a.source_frame),
              'last_frame':int(g.source_frame.iloc[-1]),'stride':stride,'class':str(g.class_name.mode().iloc[0])}
        features.append({'type':'Feature','geometry':geom,'properties':meta})
    out={'type':'FeatureCollection','name':'Baner experimental road fit','features':features,
         'calibration':{'f_px':f,'effective_height_m':road_h,'east_north_yaw':delta.tolist(),
                        'pixel_to_local_en':T.tolist(),'origin_lonlat':[pose.longitude,pose.latitude],
                        'reference_frame':int(pose.name),'status':'experimental, not surveyed'},
         'attribution':'Map fit: OpenStreetMap contributors, ODbL. https://www.openstreetmap.org/copyright'}
    (root/'road-fit.geojson').write_text(json.dumps(out,allow_nan=False,separators=(',',':')))
    print('export',len(k),k.track_id.nunique(),k.path_id.nunique(),len(features),'pieces')

def run():
    k=pd.read_csv(root.parent/'class-flow/tracks.csv').sort_values(['path_id','source_frame']).reset_index(drop=True)
    assert not k.duplicated(['source_frame','track_id']).any()
    ref=expected_rows(k)
    initial=en(k[['lon','lat']])
    pixels=transform(np.linalg.inv(H),initial)
    samples=k.state=='corridor'
    rows=[]
    for name,h in [('relative',pose.relative_altitude_m),('terrain',altitude),('joint_main',road_h)]:
        for aligned in [False,True]:
            delta=map_pose(f,h) if aligned else np.zeros(3)
            T=local_map(f,h,delta)
            xy=transform(T,pixels)
            positions=nearest(xy)
            ok=ref.expected==positions[ref['index']]
            agrees=positions[samples]==k.loc[samples,'direction']
            rows.append([name,aligned,ok.sum(),len(ok),ok.groupby(ref.id).all().sum(),
                         ref.id.nunique(),agrees.sum(),len(agrees)])
            if name=='joint_main' and aligned:
                export(k,xy,pixels,T,delta)
    report=pd.DataFrame(rows,columns='model aligned sample_ok samples all_ok_ids ids corridor_agree corridor_rows'.split())
    print(report.to_string(index=False))
    report.to_csv(root/'road_replay.csv',index=False)

if __name__=='__main__':
    run()
