"""Source clock, coverage and held-sample checks for the L4 presentation pass."""
import sys

from continuity_source import clips, out, stride, cv2, np, pd, S, T
from approach_views import register, transform, FPS
from east_approach import INBOUND
from road_strips import capfile

src = out/'result'
dest = out/'playback'


def frame_mask(table, panel):
    if panel=='map':
        return table.surveyed|table.movement.notna()
    if panel=='entry':
        return table.outcome.notna()
    if panel=='left':
        return table.surveyed & table.link.eq(INBOUND)
    if panel=='queue':
        return table.link.eq(INBOUND)
    raise KeyError(panel)


def select(table,panel):
    active = frame_mask(table,panel)
    # Deliberately do not group by ID: an ID can survive a gap. Only include
    # measured context bracketed by in-scope samples on this very piece.
    before = active.groupby(table.piece).cummax()
    after = active[::-1].groupby(table.piece[::-1]).cummax()
    return table[before & after].assign(current=active)


def positions():
    k = pd.read_csv(src/'map'/'positions.csv',low_memory=False)
    if k.duplicated(['track_id','source_frame']).any() or k.groupby('piece').track_id.nunique().max()!=1:
        raise ValueError('Ambiguous track samples')
    if k.groupby('piece').source_frame.diff().dropna().ne(stride).any():
        raise ValueError('Unobserved edge')
    return k


def clock_check():
    target = dest/'clock.csv'
    if target.exists():
        raise FileExistsError(target)
    cv2.setNumThreads(2)
    clip = next(clips('main'))
    cap = cv2.VideoCapture(str(capfile))
    last = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1
    cap.release()
    if not 0<=last-clip.frames[-1]<stride:
        raise ValueError('Unexpected end of source')
    probes = np.array([[0.,0.],[3839,0],[3839,2159],[0,2159],[1920,1080]])
    cols = ['frame','inliers','residual_px','anchor_delta_px','luma','median']+[f'h{i}' for i in range(9)]
    part = dest/'clock.partial.csv'
    rows = []
    if part.exists():
        old = pd.read_csv(part,float_precision='round_trip')
        if list(old.columns)!=cols or old.drop(columns='anchor_delta_px').isna().any().any():
            raise ValueError('Incomplete registration checkpoint')
        if old.frame.tolist()!=list(range(clip.frames[0],clip.frames[0]+len(old))):
            raise ValueError('Different source clock')
        rows = list(old.itertuples(index=False,name=None))
    flushed = len(rows)
    for f,raw,mat,n,err in register(range(clip.frames[0]+len(rows),last+1)):
        delta = np.nan
        if f in clip.mats:
            delta = np.linalg.norm(transform(mat,probes)-transform(clip.mats[f],probes),axis=1).max()
            mat = clip.mats[f]
        # A full-frame brightness step is distinct from a blink in a map symbol.
        grey = cv2.cvtColor(raw[::8,::8],cv2.COLOR_BGR2GRAY)
        rows.append((f,n,err,delta,grey.mean(),np.median(grey),*mat.ravel()))
        if len(rows)%150==0 or f==last:
            pd.DataFrame(rows[flushed:],columns=cols).to_csv(part,index=False,
                                    header=not flushed,mode='a' if flushed else 'x')
            flushed = len(rows)
            print('Registered',len(rows),flush=True)
    clock = pd.DataFrame(rows,columns=cols)
    if len(clock)!=last-clip.frames[0]+1 or clock.anchor_delta_px.max()>1.:
        raise ValueError('Check registration against existing anchors')
    print('Frames',len(clock),'minimum support',clock.inliers.min(),'max residual',clock.residual_px.max())
    print('Worst anchor change',clock.anchor_delta_px.max(),'luma step',clock.luma.diff().abs().max())
    part.rename(target)


def matrices():
    table = pd.read_csv(dest/'clock.csv',float_precision='round_trip')
    h = table[[f'h{i}' for i in range(9)]].to_numpy().reshape(-1,3,3)
    result = dict(zip(table.frame,S@T@h,strict=True))
    clip = next(clips('main'))
    for f in clip.frames:
        np.testing.assert_allclose(result[f],clip.matrix(f),atol=1.e-9,rtol=0)
    return result


def held():
    rows = []
    for clip in clips():
        z = pd.read_csv(src/f'input-{clip.name}.csv',low_memory=False)
        z = z[~z.class_name.isin(['person','bicycle'])].sort_values(['track_id','source_frame'])
        xy = z[['x','y']].values
        v = z.groupby('piece')
        before = v[['x','y']].shift().values
        after = v[['x','y']].shift(-1).values
        ok = (z.source_frame-v.source_frame.shift()).eq(stride)&(v.source_frame.shift(-1)-z.source_frame).eq(stride)
        for name,estimate in [('hold',before),('linear',(before+after)/2)]:
            err = np.linalg.norm(estimate-xy,axis=1)
            for group,mask in [('all',ok),('rider',ok & z.class_name.eq('motorcycle')),
                              ('four wheels',ok & z.class_name.isin(['bus','truck','van','car']))]:
                d = err[mask]
                rows.append((clip.name,group,name,len(d),*np.percentile(d,[50,95,99,100])))
    t = pd.DataFrame(rows,columns='clip group method n p50 p95 p99 worst'.split())
    print(t[t.group.eq('all')].round(2).to_string(index=False))
    t.to_csv(dest/'held.csv',index=False,mode='x')


def audit():
    k = positions()
    rows = []
    for panel in ['left','entry','map']:
        t = select(k,panel)
        for label,z in [('original',t[t.current]),('with_context',t)]:
            gap = z.groupby('track_id').source_frame.diff()
            edges = gap.gt(stride)
            split = gap.ne(stride).cumsum()
            lengths = z.groupby(split).size()
            visible = z.groupby(split).source_frame.last().lt(k.source_frame.max())
            dist = np.hypot(z.x.diff(),z.y.diff()).where(gap.eq(stride),0)
            tail = dist.groupby(split).rolling(20 if panel=='entry' else 13,min_periods=1).sum()
            span = tail.groupby(level=0).last()*(1 if panel=='left' else .5)
            rows.append((panel,label,len(z),len(lengths),lengths.le(2).sum(),edges.sum(),
                         gap.eq(2*stride).sum(),(visible&span.ge(50)).sum()))
    table = pd.DataFrame(rows,columns='panel display samples runs short gaps single erased_50px'.split())
    print(table.to_string(index=False))
    table.to_csv(dest/'coverage.csv',index=False,mode='x')


if __name__=='__main__':
    {'clock':clock_check,'coverage':audit,'held':held}[sys.argv[1]]()
