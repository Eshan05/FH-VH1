from direction import *
def split(roads):
    x=features(roads)
    energy=(x*x).mean(-1)+144
    similarity=(x[2:]*x[:-2]).mean(-1)/np.sqrt(energy[2:]*energy[:-2])
    texture=np.lib.stride_tricks.sliding_window_view(similarity,9,axis=0).mean(-1)
    a=[profile(im) for im in roads]
    raw=np.array([match(u,v)[1] for u,v in zip(a,a[1:])])
    flow=raw.reshape(-1,16,2,3).mean(3)
    movement=np.lib.stride_tricks.sliding_window_view(flow,10,axis=0).mean(-1)
    whole=np.lib.stride_tricks.sliding_window_view(raw.mean(2),10,axis=0).mean(-1)
    return texture,movement,whole
if __name__=='__main__':
    sys.argv=['intersection','--wide']
    rows=[]
    for clip in ['I-road','early-I']:
        d=np.load(out/(clip+'.npz'))
        roads=d['roads']
        tex,mov,whole=split(roads)
        for i in [0,100,len(roads)-35]:
            for x,y in zip(split(roads[i:i+35]),(tex,mov,whole)):assert np.allclose(x,y[i:i+25])
        for f,t,m,w in zip(d['frames'][10:],tex,mov,whole,strict=True):
            for mode in ['whole','halves','texture']:
                if mode=='whole':
                    masks=((t.mean(1)>=.25)&(w.mean()<.20))[:,None]
                else:
                    masks=(t>=.35)&((m.mean(0).round(8)<.20) if mode=='halves' else True)
                spans=[longest(z) for z in masks.T]
                if len(spans)==1:spans.append((0,0))
                rows.append([clip,f,mode,*spans[0],*spans[1],*m.mean(0),any(b-a>=3 for a,b in spans)])
    df=pd.DataFrame(rows,columns="clip frame mode lo0 hi0 lo1 hi1 flow0 flow1 active".split())
    df.to_csv(out/'intersection_split.csv',index=False)
    prior=pd.read_csv(out/'direction.csv').query("road=='I' and gate==-1 and ready")
    assert np.array_equal(prior.active,df.query("clip=='I-road' and mode=='whole'").active)
    for mode,g in df.groupby('mode'):
        print(mode)
        for a,b in [(230,276.25),(276.25,294),(294,310),(310,365),(365,400)]:
            z=g[(g.frame*1.001>=a*30)&(g.frame*1.001<b*30)]
            print(a,len(z),z.active.sum(),sum(z.active&~z.active.shift(fill_value=False)),z[z.active].frame.min()*1.001/30)
