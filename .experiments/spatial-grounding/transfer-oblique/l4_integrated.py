"""Full Intersection replay on the cached, registered L3 observations."""
from junction_continuity import Continuity,core
from arms import *
from road_strips import ll,cal
from collections import defaultdict
from network_groups import family
cv2.setNumThreads(2)
dest=out/'integrated'
dest.mkdir(exist_ok=True)
assert cal['reference_frame']==9890
geo=T@np.diag([3.,3.,1.])
def en(points):return transform(geo,np.asarray(points,float))
def feature(role,points,**props):
    p=ll(points).tolist()
    return dict(type='Feature',properties=dict(role=role,**props),geometry=dict(type='LineString' if len(p)>1 else 'Point',coordinates=p if len(p)>1 else p[0]))
def write(name,features):
    (dest/name).write_text(json.dumps(dict(type='FeatureCollection',attribution='OpenStreetMap contributors, ODbL; estimated road geometry',features=features),allow_nan=False,separators=(',',':')))
regions={k:np.float32(p) for k,p in arms.items()}
bands=stream('I').lanes
names={'NW-E':'UR in','NW-W':'UR out','SE-E':'LL out','SE-W':'LL in'}
def inside(p,xy):return cv2.pointPolygonTest(p,tuple(map(float,xy)),False)>=0
def unit(a):return a/np.linalg.norm(a)
directions={k:unit(np.mean(p[2:],0)-np.mean(p[:2],0)) for k,p in regions.items()}
def bind(xy,ground,h):
    lane='unresolved'
    a=next((k for k,p in regions.items() if inside(p,xy)),None)
    matched=[b.key for b,p in bands if inside(p,ground)]
    if a is None and matched:a=names[matched[0].split('/')[0]]
    if a is None:return ('junction' if inside(core,xy) else 'outside','unknown',lane)
    arm=a[:2]
    # Decide travel independently of which side of the survey polygon was hit.
    axis=directions[arm+' in']
    recent=[v for v in h if v[2]==arm]
    move='unknown'
    if recent:
        delta=xy-recent[0][1]
        s=delta@axis
        if abs(s)>=12 and abs(s)>.72*np.linalg.norm(delta):move='in' if s>0 else 'out'
        elif recent[-1][3]!='unknown' and np.linalg.norm(delta)<12:move=recent[-1][3]
    if len(matched)==1 and names[matched[0].split('/')[0]]==arm+' '+move:lane=matched[0]
    return arm,move,lane
def main():
    tracks=list(map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()))
    assert [f for f,_ in tracks]==list(range(0,11971,6))
    base=pd.read_csv(out/'arrival.csv',keep_default_na=False,dtype={'ids':str}).set_index(['frame','arm'])
    state=Continuity()
    history=defaultdict(list);paths=defaultdict(list)
    samples=[];queues=[];roads=[];links=[];corrections=[]
    for k,p in regions.items():roads.append(feature('corridor',en(np.vstack([p,p[0]])),arm=k))
    for b,p in bands:roads.append(feature('estimated_band',b.axis,band=b.key))
    for f,obs in tracks:
        extra=state.step(f,obs)
        members={}
        if f>=60:
            for k in arms:
                ids=set(map(int,base.loc[(f,k),'ids'].split()))
                if ids:
                    for i in ids|extra.get(k,set()):members[i]=k
        points=en([r[2:] for r in obs])
        centers=defaultdict(list)
        for (i,kind,x,y),pt in zip(obs,points,strict=True):
            xy=np.array([x,y]);h=history[i]
            if h and h[-1][0]!=f-6:h.clear()
            while h and h[0][0]<f-30:h.pop(0)
            arm,move,lane=bind(xy,pt,h)
            if arm not in ('junction','outside') and move=='unknown' and h and h[-1][2]==arm and np.linalg.norm(xy-h[-1][1])<4:
                move=h[-1][3]
                if move!='unknown':
                    matches=[b.key for b,p in bands if inside(p,pt) and names[b.key.split('/')[0]]==arm+' '+move]
                    if len(matches)==1:lane=matches[0]
            if kind=='person':move='unknown';lane='unresolved'
            if arm in ('UL','LR') and move!='unknown':
                original=next((k for k,p in regions.items() if inside(p,xy)),None)
                if original and original!=arm+' '+move:corrections.append([f,i,original,arm+' '+move])
            h.append((f,xy,arm,move))
            assigned=members.get(i,'')
            if assigned:centers[assigned].append((i,pt))
            samples.append([f,i,kind,*pt,arm,move,lane,assigned])
            paths[i].append((f,pt,arm,move))
        assert sum(map(len,centers.values()))==len(members)
        for k,group in centers.items():
            # Piecewise carriageway axis through the centre towards opposite exit.
            p=en(regions[k])
            near,far=p.reshape(2,2,2).mean(1)
            opp={'UR':'LL','LL':'UR','UL':'LR','LR':'UL'}[k[:2]]
            exit0=en(regions[opp+' out'][:2]).mean(0)
            seg=np.array([far-near,exit0-far]);length=np.linalg.norm(seg,axis=1)
            u=seg/length[:,None]
            def station(v):
                origins=np.array([near,far])
                dist=np.clip(((v-origins)*u).sum(1),0,length)
                j=np.argmin(np.linalg.norm(v-origins-u*dist[:,None],axis=1))
                return dist[j]+j*length[0]
            ordered=sorted((station(v),i) for i,v in group)
            def at(s):return near+u[0]*s if s<=length[0] else far+u[1]*(s-length[0])
            for chunk in np.split(np.arange(len(ordered)),np.where(np.diff([s for s,i in ordered])>12)[0]+1):
                if len(chunk)<2:continue
                a,b=ordered[chunk[0]][0],ordered[chunk[-1]][0]
                if b-a<.01:continue
                line=[at(a)]+([far] if a<length[0]<b else [])+[at(b)]
                queues.append(feature('observed_center_span',line,frame=f,arm=k,ids=[ordered[j][1] for j in chunk],estimated_m=round(float(b-a),2)))
    df=pd.DataFrame(samples,columns='frame id kind east north arm direction band queue'.split())
    df[['lon','lat']]=ll(df[['east','north']].values)
    df['approach']=df.arm.where(df.direction=='in')
    df['piece']=df.groupby('id').frame.diff().ne(6).groupby(df.id).cumsum()
    df['approach']=df.groupby(['id','piece']).approach.ffill().where(df.arm!='outside')
    df.loc[df.queue!='','approach']=df.loc[df.queue!='','queue'].str[:2]
    lag=df.groupby(['id','piece'])[['east','north','band']].shift(5)
    df['estimated_kmh']=(np.hypot(df.east-lag.east,df.north-lag.north)*3.6/1.001).where((df.band==lag.band)&(df.band!='unresolved'))
    df.to_csv(dest/'bindings.csv',index=False)
    pd.DataFrame(corrections,columns='frame id spatial observed'.split()).to_csv(dest/'direction_changes.csv',index=False)
    valid=df[df.band!='unresolved']
    valid.groupby('band').agg(observed_ids=('id','nunique'),samples=('id','size'),queued_samples=('queue',lambda x:(x!='').sum()),speed_samples=('estimated_kmh','count'),median_estimated_kmh=('estimated_kmh','median')).to_csv(dest/'band_metrics.csv')
    for i,seq in paths.items():
        start=0
        for end in range(1,len(seq)+1):
            if end<len(seq) and seq[end][0]==seq[end-1][0]+6:continue
            part=seq[start:end];start=end
            if len(part)<6:continue
            legs=[(j,a,d) for j,(_,_,a,d) in enumerate(part) if d!='unknown']
            if not legs:continue
            first,src,d=legs[0];last,target,e=legs[-1]
            if d=='in' and e=='out' and src!=target and any(v[2]=='junction' for v in part[first:last]):
                links.append(feature('observed_desire_line',[v[1] for v in part],id=i,source=src,target=target,first=part[0][0],last=part[-1][0]))
    write('geometry.geojson',roads);write('queues.geojson',queues);write('movements.geojson',links)
    print(len(df),len(valid),len(queues),len(links),len(corrections))
    print(df.groupby(['arm','direction']).size())
if __name__=='__main__':main()
