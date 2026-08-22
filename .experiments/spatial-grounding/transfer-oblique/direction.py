from cold import *
def match(prev,cur):
    # Both views oriented downstream. Signed offsets in rectified pixels per sample.
    shifts=np.arange(-30,31)
    a=np.pad(prev,((30,30),(0,0)))
    shifted=np.lib.stride_tricks.sliding_window_view(a,len(cur),axis=0)[::-1].transpose(0,2,1)
    def pool(x):
        b=x.reshape(-1,16,20,6).sum(2)
        return b+np.pad(b,((0,0),(1,1),(0,0)))[:,:-2]+np.pad(b,((0,0),(1,1),(0,0)))[:,2:]
    cc=pool(shifted*cur)/np.sqrt((pool(shifted**2)+3600)*(pool(cur**2)+3600))
    peak=cc.max(0)
    velocity=shifts[cc.argmax(0)]
    # Require directional evidence over stationary and opposing alternatives.
    fast=(velocity>=4)&(peak>.55)&(peak>cc[:33].max(0)+.06)
    return velocity,fast
def profile(a):
    b=cv2.GaussianBlur(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),(5,5),1.2).astype(np.float32)
    return (b-cv2.GaussianBlur(b,(1,61),15))[:,8:56].reshape(320,6,8).mean(2)
def replay(roads):
    x=[profile(a) for a in roads]
    flow=[match(a,b)[1].mean(1) for a,b in zip(x,x[1:])]
    motion=np.vstack([np.zeros((10,16)),np.lib.stride_tricks.sliding_window_view(np.array(flow),10,axis=0).mean(-1)])
    return predict(features(roads)),motion
if __name__=='__main__':
    sys.argv=['direction','--wide']
    test=np.random.default_rng(3).normal(0,40,(320,6)).astype('f')
    for delta in [-12,0,12]:
        v,f=match(test,np.roll(test,delta,axis=0))
        assert np.all(v[2:-2]==delta) and np.all(f[2:-2]==(delta>0))
    assert not match(test*0,test*0)[1].any()
    rows=[]
    for k in 'OMI':
        d=np.load(out/(k+'-road.npz'))
        a=d['roads']
        if k!='I':a=a[:,::-1]
        score,motion=replay(a)
        for start in [0,len(a)//2,len(a)-40]:
            check=replay(a[start:start+32])
            for u,v in zip(check,(score,motion)):assert np.allclose(u[10:],v[start+10:start+32])
        for i,f in enumerate(d['frames']):
            for gate in [1.1,.30,.20,.10,-1]:
                valid=(score[i]>=.35)&(motion[i]<gate)
                if gate==-1:
                    valid=score[i]>=.25
                    if motion[i].mean()>=.2:valid[:]=False
                lo,hi=longest(valid)
                if k!='I':lo,hi=16-hi,16-lo
                rows.append([k,f,gate,i>=10,lo,hi,hi-lo>=3,motion[i].mean()])
    df=pd.DataFrame(rows,columns='road frame gate ready lo hi active motion'.split())
    df.to_csv(out/'direction.csv',index=False)
    for k,s,e in [('O',2,48),('O',48,68),('O',68,94),('M',96,143),('M',158,305),('I',278,294),('I',310,400),('I',377,400)]:
        z=df[(df.road==k)&df.ready&(df.frame*1.001>=s*30)&(df.frame*1.001<e*30)]
        print(k,s,len(z)//5,z.motion.mean().round(3),z.groupby('gate').active.sum().to_dict())
