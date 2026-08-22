"""Check textured features across each half instead of relying on a roof centre."""
from collections import deque
import json
import sys

from continuity_bodies import (Data, folder, base, pd, np, cv2, KEY, images, FPS, stride,
                               PPM, W, H, SLOW_KMH, transform, consensus, span, subsection, feature)
from road_metrics import distance
from continuity_texture import S, steps
from junction_motion import flow_points, continue_flow


def sample(now,r,u):
    length = r.chord*PPM/2
    radius = max(2,round(length/2))
    centre = np.array([r.x,r.y])
    samples = []
    for sign in (-1,1):
        p = flow_points(now,*(centre+u*sign*length/2),radius,PPM)
        delta = p[:,0,:]-centre
        along = delta@u*sign
        inside = (along>0)&(along<=length)&(np.abs(delta@np.array([-u[1],u[0]]))<=PPM)
        samples.append(p[inside])
    return samples


def robust(delta,mask):
    valid = delta[:,mask]
    if valid.shape[1]<4:
        return None,0
    residual = valid-np.median(valid,axis=1,keepdims=True)
    keep = (np.linalg.norm(residual,axis=2)<=1.5).all(axis=0)
    if keep.sum()<4 or keep.mean()<=.5:
        return None,0
    return np.median(valid[:,keep],axis=1),int(keep.sum())


def trace(now,history,starts):
    anchor = np.vstack(starts)
    valid = np.ones(len(anchor),bool)
    active = anchor.copy()
    displacements = []
    for past,_ in reversed(history):
        if valid.any():
            active[valid],good = continue_flow(now,past,active[valid])
            valid[valid] = good
        displacements.append(active[:,0]-anchor[:,0])
        now = past
    return np.stack(displacements),valid


def collect(data):
    checks = pd.read_csv(folder/'controls.csv')
    groups = dict(tuple(checks.groupby('source_frame')))
    history = deque(maxlen=steps)
    units = {}
    for lane,axis in data.lanes.items():
        a,b = transform(S,axis[[0,-1]])
        units[lane] = (b-a)/np.linalg.norm(b-a)
    records = []
    for f,raw in images(data.clip.frames):
        now = cv2.cvtColor(cv2.warpPerspective(raw,data.clip.matrix(f),(W,H)),cv2.COLOR_BGR2GRAY)
        batch,starts = [],[]
        if f in groups and len(history)==steps:
            for r in groups[f].itertuples():
                if r.piece in history[0][1]:
                    batch.append(r)
                    starts.extend(sample(now,r,units[r.lane]))
        if batch:
            delta,valid = trace(now,history,starts)
            first = 0
            for j,r in enumerate(batch):
                shifts,n = [],[]
                for p in starts[j*2:j*2+2]:
                    end = first+len(p)
                    d,votes = robust(delta[:,first:end],valid[first:end])
                    shifts.append(d)
                    n.append(votes)
                    first = end
                end_error = centre_error = rear = front = np.nan
                if min(n)>=4:
                    trajectory = np.stack([pos[r.piece] for _,pos in reversed(history)])-[r.x,r.y]
                    end_error = np.linalg.norm(shifts[0]-shifts[1],axis=1).max()
                    centre_error = np.linalg.norm(np.array(shifts)-trajectory,axis=2).max()
                    if end_error<=2 and centre_error<=12:
                        rear,front = np.linalg.norm(np.array(shifts)[:,-1],axis=1)*3.6*FPS/(steps*stride*PPM)
                records.append([f,r.track_id,*n,end_error,centre_error,rear,front])
            if first!=len(valid):
                raise ValueError('Incomplete point allocation')
        history.append((now,{r.piece:np.array([r.x,r.y]) for r in data.by_frame[f].itertuples()}))
    return pd.DataFrame(records,columns=KEY+['rear_n','front_n','end_error','centre_error','rear_kmh','front_kmh'])


def checks():
    table = pd.read_csv(folder/'distributed.csv').set_index(KEY)
    for key in ('textures','selected'):
        t = pd.read_csv(folder/f'{key}.csv').set_index(KEY)
        pd.testing.assert_index_equal(t.index.sort_values(),table.index.sort_values())
        table[key] = t.both_kmh
    table['both'] = table[['rear_kmh','front_kmh']].max(axis=1,skipna=False)
    table['central'] = t.flow_kmh
    table['queue'] = t.queue
    table['guard'] = table.both.le(SLOW_KMH-1)&~table.textures.gt(SLOW_KMH)&~table.selected.gt(SLOW_KMH)
    return table


def summary(table):
    both = table.dropna(subset=['central','both'])
    print('Both measurements',len(both))
    print(pd.crosstab(both.central.le(SLOW_KMH),both.both.le(SLOW_KMH)))
    print('Passing guard:',len(both[both.guard]),'worst central:',both[both.guard].central.max())
    print('Guard disagreements',len(both[both.guard & both.central.gt(SLOW_KMH)]))
    q = table[table.queue & table.central.isna()]
    print(q[['rear_n','front_n','end_error','centre_error','rear_kmh','front_kmh','guard']].round(2).to_string())


def export(data,table):
    if table.loc[table.guard,'central'].gt(SLOW_KMH).any():
        raise ValueError('An above-threshold control would qualify')
    groups = pd.read_csv(folder/'spans.csv')
    sizes = pd.read_csv(folder/'endpoints.csv').set_index(KEY)
    flow = pd.read_csv(folder/'measurements.csv').set_index(KEY)
    rows, items, members = [], [], []
    for z,g in zip(data.groups.itertuples(),groups.itertuples(),strict=True):
        f = z.source_frame
        if (f,z.lane,z.ids)!=(g.source_frame,g.lane,g.ids):
            raise ValueError('Group mismatch')
        ids = list(map(int,z.ids.split()))
        keys = [(f,i) for i in ids]
        signals = table.reindex(pd.MultiIndex.from_tuples(keys,names=KEY))
        roof = flow.loc[keys,'flow_kmh']
        other = signals[['textures','selected','both']].max(axis=1)
        conflict = roof.gt(SLOW_KMH)|other.gt(SLOW_KMH)
        fallback = roof.isna()&signals.guard.eq(True)
        ok = ~conflict & (roof.notna()|fallback)
        for i in keys:
            method = ('conflict' if conflict.at[i] else 'distributed' if fallback.at[i] else
                      'centre' if ok.at[i] else 'incomplete')
            members.append((*i,z.lane,method,roof.at[i],signals.both.at[i],other.at[i]))
        status = ('speed conflict' if conflict.any() else 'motion missing' if not ok.all() else
                  g.edge_check if not g.edge_check=='paired' else
                  'distributed' if fallback.any() else 'centre')
        accepted = status in ('distributed','centre')
        starts = ends = np.nan
        if accepted:
            axis = data.lanes[z.lane]
            a,b = sizes.loc[keys[0]],sizes.loc[keys[-1]]
            check,starts,ends = span(axis,z.tail_m,z.head_m,consensus(a.chord,a.rear),
                                     consensus(b.chord,b.front))
            if check!='paired':
                raise ValueError('Corroborated body ends missing')
        row = dict(source_frame=f,time_s=f/FPS,lane=z.lane,ids=z.ids,vehicles=len(ids),
                   near_start=bool(z.near_start),near_end=bool(z.near_end),centre_m=z.span_m,
                   motion_support=int(ok.sum()),edge_check=g.edge_check,status=status,
                   supported=accepted,tail_m=starts,head_m=ends,visible_m=ends-starts)
        rows.append(row)
        if accepted:
            items.append(feature('slow group with image support','LineString',subsection(axis,starts,ends),
                                 **{**row,'ids':ids}))
    q = pd.DataFrame(rows)
    q.to_csv(folder/'checked.csv',index=False,mode='x')
    pd.DataFrame(members,columns=KEY+['lane','support','central_kmh','both_kmh','max_alternate_kmh']).to_csv(
        folder/'members.csv',index=False,mode='x')
    layers = {'checked':items}
    metrics = pd.read_csv(base/'lanes.csv')
    series = []
    for r in metrics.itertuples():
        path = data.lanes[r.lane]
        selected = q[q.source_frame.eq(r.source_frame)&q.lane.eq(r.lane)&q.supported]
        speed = float(r.model_median_kmh) if pd.notna(r.model_median_kmh) else None
        series.append(feature('painted axis','LineString',path,source_frame=r.source_frame,
                    time_s=r.source_frame/FPS,lane=r.lane,link=data.geometry[r.lane].link,
                    axis_m=float(distance(path)[-1]),centres=r.centres,measured=r.measured,
                    median_kmh=speed,slow=r.slow,groups=r.groups,supported_groups=len(selected),
                    longest_visible_m=float(selected.visible_m.max()) if len(selected) else None))
    layers['lane-times'] = series
    for name,items in layers.items():
        doc = json.loads((base/'queues.geojson').read_text())
        doc.update(name=name,features=items)
        with (folder/f'{name}.geojson').open('x') as stream:
            json.dump(doc,stream,separators=(',',':'),allow_nan=False)
    print(q.status.value_counts().to_string())
    print(q[q.supported].groupby('lane').visible_m.agg(['size','max']))
    print(q.nlargest(2,'visible_m').round(3).to_string(index=False))


if __name__=='__main__':
    cv2.setNumThreads(2)
    if sys.argv[1]=='collect':
        path = folder/'distributed.csv'
        if path.exists():
            raise FileExistsError(path)
        collect(Data()).to_csv(path,index=False,mode='x')
    if sys.argv[1]=='export':
        export(Data(),checks())
    elif sys.argv[1] in ('collect','summary'):
        summary(checks())
    else:
        raise SystemExit('Choose collect, summary or export')
