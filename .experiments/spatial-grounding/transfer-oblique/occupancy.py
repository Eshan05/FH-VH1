from geometry_local import *
def estimate(roads):
    # Warm start from passing traffic; fixed background avoids absorbing a long stop.
    a=np.array([cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(5,5),1.2) for im in roads],np.float32)
    bg=np.median(a[:60],axis=0)
    limit=np.maximum(24,3*np.median(abs(a[:60]-bg),axis=0)) if '--robust' in sys.argv else 24
    history=[]
    for i,img in enumerate(a):
        if i<60:
            history.append(np.zeros(16))
            continue
        changed=np.abs(img-bg)>limit
        stable=np.abs(img-a[i-2])<14
        if "--persistent" in sys.argv:
            delta=a[i-9:i+1]-bg
            same=(np.sum(delta>24,axis=0)>=9)|(np.sum(delta<-24,axis=0)>=9)
            stable &= same
        history.append((changed & stable).reshape(16,20,64).mean((1,2)))
    return np.array([np.mean(history[max(0,i-9):i+1],axis=0) for i in range(len(a))])
def longest(v):
    edges=np.flatnonzero(np.diff(np.r_[False,v,False].astype(int))).reshape(-1,2)
    return max(edges,key=lambda p:p[1]-p[0],default=(0,0))
for k,start,end in ([('M',143,158),('I',294,310)] if __name__=='__main__' else []):
    d=np.load(out/(k+'-road.npz'))
    times=d['frames']*1.001/30
    scores=estimate(d['roads'])
    res=[]
    for threshold in [.12,.18,.24]:
        for i,v in enumerate(scores):
            lo,hi=longest(v>=threshold)
            res.append([threshold,d['frames'][i],times[i],lo,hi,hi-lo>=3])
    df=pd.DataFrame(res,columns='threshold frame sec lo hi queue'.split())
    df.to_csv(out/(k+('-robust.csv' if '--robust' in sys.argv else '-persistent.csv' if '--persistent' in sys.argv else '-occupancy.csv')),index=False)
    for val,g in df.groupby('threshold'):
        print(k,val,[(int(z.queue.sum()),len(z)) for z in [g.iloc[60:][g.iloc[60:].sec<start],g[(g.sec>=start)&(g.sec<end)],g[g.sec>=end]]],g[g.queue].sec.min())
