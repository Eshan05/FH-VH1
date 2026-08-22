from geometry_local import *
from occupancy import longest
cv2.setNumThreads(2)
def features(roads):
    # Remove broad illumination gradients and exclude border strips.
    out=[]
    for a in roads:
        b=cv2.GaussianBlur(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),(5,5),1.2).astype(np.float32)
        hp=b-cv2.GaussianBlur(b,(1,21) if "--along" in sys.argv else (21,21),5)
        if '--body' in sys.argv or '--wide' in sys.argv:
            hp=b-cv2.GaussianBlur(b,(1,61),15)
        out.append(hp[:,8:56].reshape(16,20,2,24).transpose(0,2,1,3).reshape(16,2,-1))
    return np.array(out)
def predict(x,lag=2):
    a,b=x[lag:],x[:-lag]
    # Regularized cosine: flat asphalt has little energy even if unchanged.
    power=(x*x).mean(-1)+12**2
    similarity=(a*b).mean(-1)/np.sqrt(power[lag:]*power[:-lag])
    window=9
    pooled=np.lib.stride_tricks.sliding_window_view(similarity,window,axis=0).mean(-1)
    scores=pooled.mean(2) if '--wide' in sys.argv else pooled.max(2)
    return np.vstack([np.full((window+lag-1,16),np.nan),scores])
if __name__=='__main__':
    rows=[]
    for k,starts in [('O',[0]),('M',[94,165,215,255]),('I',[276,312,345,375])]:
        d=np.load(out/(k+'-road.npz'))
        frames=d['frames']
        x=features(d['roads'])
        scores=predict(x)
        for start in starts:
            ix=list(frames).index(start*30)
            z=predict(x[ix:]) if ix else scores
            assert np.allclose(z[10:],scores[ix+10:])
            assert np.allclose(predict(x[ix:ix+25])[10:],z[10:25])
            for threshold in [.25,.35,.45]:
                for j,v in enumerate(z):
                    lo,hi=longest(v>=threshold)
                    rows.append([k,start,threshold,frames[ix+j],j>=10,hi-lo>=3,lo,hi])
    df=pd.DataFrame(rows,columns="road start threshold frame ready active lo hi".split())
    df.to_csv(out/('wide.csv' if '--wide' in sys.argv else 'body.csv' if '--body' in sys.argv else 'along.csv' if '--along' in sys.argv else 'cold.csv'),index=False)
    for (k,t),g in df[df.ready].groupby(['road','start']):
        for a,b in ({0:[(2,48),(48,68),(68,94)],94:[(96,143),(158,305)],276:[(278,294),(310,400)]}.get(t,[(t+2,500)])):
            r=g[(g.frame*1.001>=30*a)&(g.frame*1.001<30*b)]
            p=r[r.threshold==.35]
            print(k,t,a,len(p),list(r.groupby('threshold').active.sum()),p[p.active].frame.min()/30)
        if t==94:
            print([(f//30,h if active else None) for f,h,active in zip(g.frame,g.hi,g.active) if f//30 in [160,170,185,200,220,245,270,295] and f%30==0][:24])
