"""Separate non-rider, non-overlapping movement proposals. No new official IDs."""
from continuity_source import clips,out,pd,np,cv2,stride
from continuity_score import report, check
from continuity_gaps import read
from approach_context import supplemental,TOL
from approach_hold import candidates,moving_bodies
from approach_views import transform

trial = out/'additional'


def run(c):
    raw = {f:c.boxes(f) for f in c.frames}
    inputs = {f:candidates(b) for f,b in raw.items()}
    motion = moving_bodies(inputs,c.mats)
    initial = read(c)
    add = supplemental(initial,stride,motion)
    if not len(add):
        return pd.DataFrame(columns='track_id source_frame x y class_name'.split())
    origin,clearance = {},{}
    for f,g in add.groupby('source_frame'):
        a = raw[f]
        pts = transform(c.matrix(f),(a[:,:2]+a[:,2:4])/2)
        prior = initial.loc[initial.source_frame.eq(f),['x','y']].to_numpy()
        for z in g.itertuples():
            ds = np.linalg.norm(pts-[z.x,z.y],axis=1)
            j = np.flatnonzero((ds<.01)&np.isclose(a[:,4],z.confidence))
            if not len(j):
                raise ValueError('Non-detector supplement')
            origin[z.Index] = [int(j[0]),int(a[j[0],5])]
            clearance[z.Index] = np.linalg.norm(prior-[z.x,z.y],axis=1).min()
    add[['box_index','box_class']] = pd.DataFrame.from_dict(origin,orient='index')
    add['clearance'] = pd.Series(clearance)
    if add.clearance.min()<=2*TOL or add.duplicated(['source_frame','box_index']).any():
        raise ValueError('Attributed to another ID')
    cols = 'track_id source_frame class_name x y link confidence box_index box_class clearance'.split()
    return add[cols]


if __name__=='__main__':
    trial.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    labels = []
    for c in clips():
        f = trial/f'proposals-{c.name}.csv'
        if f.exists():
            extra = pd.read_csv(f)
        else:
            extra = run(c)
            extra.to_csv(f,index=False)
        m = read(c)
        full = pd.concat([m,extra],ignore_index=True) if len(extra) else m
        labels.extend(check(c,full,'supplement'))
        print(c.name,len(extra),extra.track_id.nunique(),flush=True)
    report(labels,trial)
