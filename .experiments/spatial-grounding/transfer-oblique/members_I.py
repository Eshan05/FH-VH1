from geometry_local import *
from network_queues import family
from audit import score
from itertools import groupby
labels=json.loads((out/'visible_I.json').read_text())
tex=pd.read_csv(out/'intersection_split.csv').query("mode=='texture'").set_index('frame')
cl=pd.read_csv(out/'I-compare-groups.csv').query("model=='CL'")
prior={f:set(map(int,' '.join(g.ids).split())) for f,g in cl.groupby('frame')}
def raw(x):
    return (x-[2240,0])*.4
def run(name):
    D=data(name)
    assert len(D)==(616 if name=='extended' else 230)
    d=np.load(out/('I-road.npz' if name=='extended' else 'early-I.npz'))
    mats=d['mats']
    assert list(D)==list(d['frames'])
    rows=[];checks=[]
    hist={};previous=set();last=-100
    for j,(f,(h,n,e,p,det)) in enumerate(D.items()):
        points={};bands=[[],[]]
        for r in p.itertuples():
            if family(r.class_name)!='large':continue
            tid=r.track_id
            xy=np.array([r.x,r.y])
            x,y=transform(mats[j],raw(xy)[None])[0]
            if not (0<=x<64 and 0<=y<320):continue
            points[tid]=(x,y,xy)
            series=hist.setdefault(tid,[])
            if series and f-series[-1][0]>12:series.clear()
            series.append((f,y))
            series[:]=[v for v in series if f-v[0]<=30]
            dt=f-series[0][0]
            if dt<18:continue
            # Screen-space displacement per second as a fraction of the visible approach.
            speed=abs(y-series[0][1])*30/dt/320
            if speed<=(.075 if tid in previous else .045):
                bands[int(x>=32)].append((y,tid))
        members=set()
        for band in bands:
            chain=[]
            for y,tid in sorted(band):
                if chain and y-chain[-1][0]>65:chain=[]
                chain.append((y,tid))
                if len(chain)>=2:members.update(i for _,i in chain)
        previous=members
        if f not in tex.index:continue
        z=tex.loc[f]
        texture=bool(z.active)
        support=texture or len(members)>=3
        if support:last=f
        active=f-last<=6
        tail=min((points[i][1] for i in members),default=np.nan)
        baseline=min([v for v,w in [(z.lo0,z.hi0),(z.lo1,z.hi1)] if w-v>=3],default=np.nan)*20
        rows.append([f,texture,support,active,baseline,tail,' '.join(map(str,sorted(members)))])
        if f%30 or str(f//30) not in labels['marks']:continue
        t=str(f//30)
        def marks(key):
            a=np.array(labels[key].get(t,[])).reshape(-1,2)
            return transform(np.linalg.inv(mats[j]),a/1.5)*2.5+[2240,0] if len(a) else a
        a,b=marks('marks'),marks('passing')
        for model,ids in [('tracked',set(p.track_id)),('CL',prior.get(f,set())),('split',members)]:
            v=p[p.track_id.isin(ids)][['x','y']].values
            checks.append([t,model,len(a),score(a,v,40),len(b),score(b,v,40),len(ids)])
    df=pd.DataFrame(rows,columns='frame texture support active texture_tail member_tail ids'.split())
    df.to_csv(out/(name+'-members.csv'),index=False)
    for col in ['texture','support','active']:
        for lo,hi in ([(0,294),(294,310),(310,400)] if name=='extended' else [(0,276.3)]):
            a=df[(df.frame*1.001>=lo*30)&(df.frame*1.001<hi*30)][col]
            print(name,col,lo,len(a),a.sum(),sum(a&~a.shift(fill_value=False)))
    if checks:
        c=pd.DataFrame(checks,columns='t model marked matched passing pass_hit total'.split())
        c.to_csv(out/'I-members-score.csv',index=False)
        print(c.groupby('model').sum(numeric_only=True))
        print(df[df.frame.isin([int(t)*30 for t in labels['tail']])][['frame','texture_tail','member_tail']].round(1))
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
