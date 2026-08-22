from arms import *
from cold import features,longest
from network_groups import family
from all_flow import directions
cv2.setNumThreads(2)
frames=list(range(0,11971,6))
def strips():
    yy,xx=np.mgrid[:320,:64]
    points=np.column_stack([xx.ravel(),yy.ravel()])
    coords=np.float32(np.hstack([transform(np.linalg.inv(matrix(p)),points).reshape(320,64,2) for p in arms.values()]))
    pack=np.memmap(out/'strips.raw',dtype='uint8',mode='w+',shape=(len(frames),320,512,3))
    for f in frames:
        a=cv2.imread(str(out/'junction'/f'{f}.jpg'))
        pack[f//6]=cv2.remap(a,coords,None,cv2.INTER_LINEAR)
    sys.argv=['cold','--wide']
    result={}
    for j,k in enumerate(arms):
        x=features([a[:,64*j:64*j+64] for a in pack])
        power=(x*x).mean(-1)+144
        cc=(x[2:]*x[:-2]).mean(-1)/np.sqrt(power[2:]*power[:-2])
        tex=np.lib.stride_tricks.sliding_window_view(cc,9,axis=0).mean(-1)
        result[k]=np.array([[longest(col>=.35) for col in t.T] for t in tex])
    np.savez(out/'arm_texture.npz',**result)
def evaluate():
    tracks=list(map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()))
    assert [f for f,_ in tracks]==frames
    directions(tracks)
    cache=np.load(out/'arm_texture.npz')
    rows=[]
    for k,p in arms.items():
        spans=cache[k]
        mat=matrix(p)
        prev=set();hist={}
        for j,(f,obs) in enumerate(tracks):
            bands=[[],[]]
            a=[r for r in obs if family(r[1])=='large']
            if a:
                for r,(x,y) in zip(a,transform(mat,np.array([r[2:] for r in a]))):
                    if not(0<=x<64 and 0<=y<320):continue
                    tid=r[0]
                    series=hist.setdefault(tid,[])
                    if series and f-series[-1][0]>12:series.clear()
                    series.append((f,y))
                    series[:]=[pt for pt in series if f-pt[0]<=30]
                    dt=f-series[0][0]
                    if dt<18:continue
                    if abs(y-series[0][1])*30/dt/320<=(.075 if tid in prev else .045):
                        bands[int(x>=32)].append((y,tid))
            prev=set()
            for band in bands:
                chain=[]
                for y,tid in sorted(band):
                    if chain and y-chain[-1][0]>65:chain=[]
                    chain.append((y,tid))
                    if len(chain)>=2:prev.update(i for _,i in chain)
            if j<10:continue
            u,v=spans[j-10]
            texture=u[1]-u[0]>=3 or v[1]-v[0]>=3
            rows.append([k,f,texture,len(prev),texture or len(prev)>=3,*u,*v,' '.join(map(str,sorted(prev)))])
    df=pd.DataFrame(rows,columns='arm frame texture count flag lo0 hi0 lo1 hi1 ids'.split())
    df.to_csv(out/'junction_flags.csv',index=False)
    for k,g in df.groupby('arm'):
        for lo,hi in ([(0,294),(294,310),(310,400)] if k=='UR in' else [(0,380),(380,400)] if k=='LR in' else [(0,400)]):
            z=g[(g.frame*1.001>=lo*30)&(g.frame*1.001<hi*30)]
            print(k,lo,len(z),int(z.texture.sum()),int((z['count']>=3).sum()),int(z.flag.sum()),int((z.flag&~z.flag.shift(fill_value=False)).sum()))
if __name__=='__main__':
    if 'strips' in sys.argv:strips()
    else:evaluate()
