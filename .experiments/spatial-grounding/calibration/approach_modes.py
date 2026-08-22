"""Separate two-stream evidence from an equal-width, geometric side of road."""
from approach_views import np, pd, base, interp, FIND, WINDOWS, FPS


BANDWIDTH = .07
GRID = np.linspace(.05, .95, 91)
BAND_GUARD = .08
EDGE = .05


def faces():
    p = pd.read_csv(base/'surface-probes.csv')
    for (link, part), face in p[p.covered].groupby(['link','segment']):
        if len(face) >= 3:
            yield link, part, face.sort_values('x')


def sample(k, face, edge='edge_y'):
    near = interp(face[['x','median_y']].values,k.x)
    far = interp(face[['x',edge]].values,k.x)
    return (k.y-near)/(far-near)


def active(k):
    car = k[k.kind.eq('car')].length.median()
    d = k[(k.confidence >= .5)&~k.kind.eq('motorcycle')
          &(k.length>=.65*car)&(k.length>1.2*k.width)].copy()
    # A car stopped at a light or in a parking strip should not build a mode.
    # Reject nearby repeats on either side in time, not all dark/white objects.
    prev = np.zeros(len(d),bool)
    pt = d[['x','y']].to_numpy()
    frame = d.source_frame.to_numpy()
    for f in np.unique(frame):
        now = frame==f
        adjacent = (frame!=f)&(np.abs(frame-f)<3*FPS)
        delta = pt[now,None,:]-pt[None,adjacent,:]
        prev[now] = np.any((delta**2).sum(axis=2) < (.22*car)**2,axis=1)
    return d[~prev].copy()


def density(r, bw):
    return np.exp(-.5*((GRID[:,None]-np.asarray(r))/bw)**2).sum(axis=1)


def modes(r, bw=BANDWIDTH):
    z = density(r,bw)
    peaks = np.flatnonzero((z[1:-1]>z[:-2]) & (z[1:-1]>z[2:]))+1
    peaks = peaks[np.argsort(-z[peaks])]
    result = dict(n=len(r), peaks=len(peaks), low=np.nan, high=np.nan, split=np.nan,
                  valley=np.nan, support=False)
    if len(peaks)<2:
        return result
    i,j = sorted(peaks[:2])
    low, high = GRID[[i,j]]
    split = (low+high)/2
    valley = z[i:j+1].min()/min(z[i],z[j])
    third = len(peaks)>2 and z[peaks[2]]>.5*min(z[i],z[j])
    enough = len(r)>=40 and .2<=np.mean(np.asarray(r)<split)<=.8
    return dict(n=len(r),peaks=len(peaks),low=low,high=high,split=split,valley=valley,
                support=bool(enough and not third and high-low>=.28 and valley<=.8))


def trials(d):
    yield 'all', d.r, BANDWIDTH
    for bw in (.055, .085, .10):
        yield f'bandwidth-{bw}', d.r, bw
    for name, subset in [('early',d.window<len(WINDOWS)//2),('west',d.axial<.5)]:
        yield name, d.r[subset], BANDWIDTH
        yield {'early':'late','west':'east'}[name], d.r[~subset], BANDWIDTH
    for i in range(len(WINDOWS)):
        yield f'without-{i}', d.r[d.window!=i], BANDWIDTH
    yield 'unmasked', d.unmasked, BANDWIDTH


def main():
    k = pd.read_csv(base/'occupancy.csv')
    if set(k.source_frame)!=set(FIND):
        raise ValueError('Cross-sectional samples differ from planned time windows')
    d = active(k)
    d['window'] = -1
    for i,(start,end) in enumerate(WINDOWS):
        d.loc[(d.source_frame/FPS).between(start-.1,end), 'window'] = i
    rows, tests, studies = [], [], []
    for key,seg,face in faces():
        f = d.copy()
        f['link'], f['segment'] = key,seg
        f['r'] = sample(f,face)
        f['unmasked'] = sample(f,face,'unmasked_y')
        f['axial'] = (f.x-face.x.min()) / (face.x.max()-face.x.min())
        f = f[f.r.between(EDGE,1-EDGE)]
        rows.append(f)
    k = pd.concat(rows)
    if not k.index.is_unique:
        raise ValueError('Overlapping road regions')
    k.to_csv(base/'sampled-centres.csv',index=False,float_format='%.5f')
    for key,f in k.groupby('link'):
        for name,r,bw in trials(f):
            tests.append(dict(link=key,subset=name,bandwidth=bw,**modes(r,bw)))
        checks = pd.DataFrame([row for row in tests if row['link']==key])
        pooled = modes(f.r)
        # A split needs to survive temporal and spatial halves and smoothing,
        # not merely appear in the aggregated profile.
        held = checks[checks.subset.isin(['all','early','late','west','east','bandwidth-0.085','unmasked'])]
        stable = held.support.all() and (held.split-pooled['split']).abs().max() <= BAND_GUARD
        leave = checks[checks.subset.str.startswith('without-')]
        studies.append(dict(link=key,**pooled,supported=bool(stable),
                            without_pass=int(leave.support.sum()),split_min=leave.split.min(),
                            split_max=leave.split.max()))
    result = pd.DataFrame(studies)
    result.to_csv(base/'modes.csv',index=False,float_format='%.5f')
    pd.DataFrame(tests).to_csv(base/'mode-checks.csv',index=False,float_format='%.5f')
    print(result.round(3).to_string(index=False))


if __name__=='__main__':
    main()
