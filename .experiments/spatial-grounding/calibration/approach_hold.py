"""Freeze the geometry; test a separate earlier tracker on the same cached boxes."""
from pathlib import Path
import sys

from approach_views import (np, pd, cv2, base, S, T, W, H, images, matrices,
                            stabilization, sheet, transform, PULSE, REPLAY)
from approach_audit import compare
from approach_assign import directed, assign, paint_link
from approach_modes import faces, sample

HERE = Path(__file__).parent
PREVIOUS = HERE/'approach_marks.csv'
FRESH = HERE/'approach_fresh.csv'


def select():
    # Near the midpoints between previous samples; no detection-dependent choices.
    frames = []
    for source,idx in [(PULSE,[1,16,33,48]),(REPLAY,[24,74,124])]:
        pool = sorted(pd.read_csv(source).source_frame.unique())
        frames.extend(pool[i] for i in idx)
    if set(frames) & set(pd.read_csv(PREVIOUS).source_frame):
        raise ValueError('Repeated test image')
    return frames


def panels():
    mats = {**matrices(),**stabilization()}
    for f,raw in images(select()):
        sheet(cv2.warpPerspective(raw,S@T@mats[f],(W,H)),f)
        print(f,flush=True)


def candidates(d):
    # One location with alternative class logits is not multiple vehicles.
    b = d[np.isin(d[:,5],[2,4,5,6,7])]
    b = b[np.argsort(-b[:,4],kind='stable')]
    b = b[np.unique(b[:,:4],axis=0,return_index=True)[1]]
    return np.column_stack([(b[:,:2]+b[:,2:4])/2,b[:,4]])


def moving_bodies(raw,mats):
    sys.path.insert(0,str(base.parent))
    from motion_rule import link
    stamps = sorted(raw)
    t = link(raw).rename(columns={'frame':'source_frame','id':'track_id'})
    if t.track_id.max()>=10000 or t.duplicated(['track_id','source_frame']).any():
        raise ValueError('Track ID collision')
    stride = int(np.diff(stamps).min())
    if not t.groupby('track_id').source_frame.diff().dropna().eq(stride).all():
        raise ValueError('Unexpected temporal gap')
    for f,g in t.groupby('source_frame'):
        t.loc[g.index,['x','y']] = transform(S@T@mats[f],g[['x','y']])
    t['class_name'] = 'vehicle candidate'
    t['link'] = ''
    t['forward'] = False
    for name,part,p in faces():
        eligible = sample(t,p).between(0,1)
        if t.loc[eligible,'link'].ne('').any():
            raise ValueError('Multiple links')
        t.loc[eligible,'link'] = name
        q = t[eligible].sort_values(['track_id','source_frame'])
        cuts = (q.track_id.ne(q.track_id.shift()) | q.source_frame.diff().ne(stride)).cumsum()
        sign = 1 if name.endswith('-E') else -1
        width = np.median(np.abs(p.edge_y-p.median_y))
        for _,g in q.groupby(cuts):
            t.loc[g.index,'forward'] = directed(g,sign,width)
    return t


def vehicle_motion():
    stamps = sorted(pd.read_csv(PULSE).source_frame.unique())
    raw = {f:candidates(np.load(base/f'pulse-inputs/{f}.npy')) for f in stamps}
    t = moving_bodies(raw,matrices())
    t.to_csv(base/'potential-bodies.csv',index=False,float_format='%.6f')
    # Replace the whole non-rider layer in this alternative. Never append
    # fragments to official IDs or join the two tracker outputs to boost recall.
    riders = pd.read_csv(base/'earlier-riders.csv')
    both = pd.concat([t[t.forward],riders[riders.class_name.eq('motorcycle')]],ignore_index=True)
    fields = 'source_frame track_id class_name x y link'.split()
    both = both[fields].copy()
    both['clip'] = 'earlier'
    confirmed = paint_link(pd.read_csv(REPLAY))
    alt = assign(both,confirmed)
    alt.to_csv(base/'earlier-motion.csv',index=False,float_format='%.6f')
    print('Unique proposals / retained observations / with sustained direction:',
          sum(map(len,raw.values())),len(t),int(t.forward.sum()))


def inspect():
    motion = pd.read_csv(base/'earlier-motion.csv')
    data = {'replay':pd.read_csv(base/'positions.csv',low_memory=False),
            'earlier':pd.read_csv(base/'earlier.csv'),
            'riders':pd.read_csv(base/'earlier-riders.csv'),'motion':motion}
    rows = []
    for cohort,path in [('first',PREVIOUS),('fresh',FRESH)]:
        if not path.is_file():
            continue
        marks = pd.read_csv(path)
        if cohort=='fresh' and set(marks.source_frame)!=set(select()):
            raise ValueError('Incomplete test images')
        marks['y'] = marks.sheet_y-36
        marks['label_id'] = marks.index+1
        for name,k in data.items():
            g = marks[marks.source_frame.isin(k.source_frame)]
            m = compare(g,k,name)
            m['cohort'] = cohort
            rows.append(m)
    results = pd.concat(rows,ignore_index=True)
    results.to_csv(base/'hold-inspection.csv',index=False,float_format='%.4f')
    tab = []
    for (phase,run),q in results.groupby(['cohort','set'],sort=False):
        for field in ('side_hint','geometric','occupancy','side'):
            p = q[q.mark.isin(['m','o'])]
            cnt = p[field+'_result'].value_counts()
            if cnt.empty:
                continue
            tab.append([phase,run,field,len(p),*[cnt.get(v,0) for v in
                        ['agree','opposite','wrong link','withheld','missing']]])
    df = pd.DataFrame(tab,columns='cohort set method picks agree opposite wrong_link withheld missing'.split())
    df.to_csv(base/'hold-audit.csv',index=False)
    print(df[df.method.isin(['side','side_hint'])].to_string(index=False))


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--panels' in sys.argv:
        panels()
    else:
        vehicle_motion()
        inspect()
