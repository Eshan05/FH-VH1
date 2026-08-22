"""Two-way image support on the actual source video, not the review JPEGs."""
from collections import defaultdict

from continuity_source import clips, out, cv2, images, window, np, pd, stride
from continuity_motion import trial as motion
from continuity_order import trial as order
from continuity_score import control

trial = out/'appearance'
R = 48
SIDE = 2*R+1


def examples(clip,t):
    edges = pd.read_csv(motion/'links.csv')
    g = edges[edges['clip'].eq(clip.name)].copy()
    g['kind'] = 'natural'
    g['gap'] = g.steps-1
    g['ref'] = g.index
    checks = pd.concat([pd.read_csv(order/'controls.csv'),pd.read_csv(motion/'controls.csv')])
    checks = checks[(checks['clip']==clip.name)&checks.motion].drop_duplicates()
    checks['cut'] = checks.end
    checks['ref'] = -1
    q = pd.concat([g,checks],ignore_index=True)
    index = {tag:p.source_frame.to_numpy() for tag,p in t.groupby('track_id')}
    for z in q.itertuples():
        # The last/first points that would survive the switch. Never use
        # the hidden sample itself, or an image from both sides at one time.
        a,b = index[z.a],index[z.b]
        left = [(z.a,int(f)) for f in a[a<=z.cut][-3:]]
        right = [(z.b,int(f)) for f in b[b>=max(z.cut+stride,z.start)][:3]]
        if not left or not right or left[-1][1]>=right[0][1]:
            raise ValueError('Invalid image comparison')
        if z.kind!='natural' and (left[-1][1]!=z.end or right[0][1]!=z.start):
            raise ValueError('Counterexample leaked into the visible portion')
        yield z,left,right


def patches(clip,t,todo):
    index = t.set_index(['track_id','source_frame'])
    keys = {key for _,left,right in todo for key in left+right}
    by_frame = defaultdict(list)
    for tag,f in keys:
        x,y = index.loc[(tag,f),['x','y']].to_numpy(dtype=float)
        by_frame[f].append((tag,x,y))
    found = {}
    for f,img in images(by_frame):
        mat = clip.matrix(f)
        for tag,x,y in by_frame[f]:
            found[tag,f] = cv2.warpPerspective(img,window(x-R,y-R)@mat,(SIDE,SIDE))
    return found


def peak(a,b,r,offset=(0,0)):
    dx,dy = offset
    patch = a[R+dy-r:R+dy+r+1,R+dx-r:R+dx+r+1]
    radius = 12
    more = r+radius
    query = b[R-more:R+more+1,R-more:R+more+1]
    if patch.max()<8 or patch.std()<4:
        return 0.,0.,(0,0)
    s = cv2.matchTemplate(query,patch,cv2.TM_CCOEFF_NORMED)
    _,score,_,(u,v) = cv2.minMaxLoc(s)
    s[max(v-4,0):v+5,max(u-4,0):u+5] = -1
    return score,score-float(s.max()),(u-radius,v-radius)


def witness(before,after,r):
    # Comparison is local to each pair. All thresholds except the search
    # radius were used by the earlier image evidence check.
    f,margin,offset = peak(before,after,r)
    if f<.8 or margin<.06:
        return f,False
    b,m,o = peak(after,before,r,offset)
    return min(f,b),b>=.8 and m>=.06 and np.hypot(*o)<=1


def evidence(a,b,small):
    n = 12 if small else 20
    peaks,verified = [],[]
    for i,p in enumerate(a):
        for j,s in enumerate(b):
            score,hit = witness(p,s,n)
            peaks.append(score)
            if hit:
                verified.append((i,j))
    support = any(i!=k and j!=m for i,j in verified for k,m in verified)
    return dict(strong=max(peaks),median=np.median(peaks),votes=len(verified),
                distinct=support)


def compute():
    cv2.setNumThreads(2)
    trial.mkdir(parents=True,exist_ok=True)
    for clip in clips():
        final = trial/f'matches-{clip.name}.csv'
        if final.exists():
            print('Already measured',clip.name,flush=True)
            continue
        t = control(clip,'boxes')
        todo = list(examples(clip,t))
        samples = patches(clip,t,todo)
        print('Raw patches',clip.name,len(samples),flush=True)
        results,panels = [],[]
        for r,left,right in todo:
            a,b = [samples[k] for k in left],[samples[k] for k in right]
            result = evidence(a,b,r.small)
            results.append(dict(clip=r.clip,a=r.a,b=r.b,end=r.end,start=r.start,ref=r.ref,
                                small=r.small,kind=r.kind,gap=r.gap,**result))
            if r.kind=='natural' or r.kind=='swap':
                panels.append((r.ref,r.a,r.b,r.end,a[0],a[-1],b[0],b[-1]))
        # Lossless crops of proposed junctions for independent review.
        np.save(trial/f'patches-{clip.name}.npy',np.array([p[4:] for p in panels]))
        pd.DataFrame([p[:4] for p in panels],columns=['ref','a','b','end']).to_csv(
            trial/f'index-{clip.name}.csv',index=False)
        pd.DataFrame(results).to_csv(final,index=False)
        del samples
    report = pd.concat([pd.read_csv(trial/f'matches-{c.name}.csv') for c in clips()],ignore_index=True)
    report.to_csv(trial/'matches.csv',index=False)
    print(report.groupby(['kind','small']).agg(n=('votes','size'),distinct=('distinct','sum'),
          one=('votes',lambda x:(x>0).sum()),median_peak=('strong','median')).round(3))
    print(report[report.kind.eq('swap')].round(2).to_string(index=False))


if __name__=='__main__':
    compute()
