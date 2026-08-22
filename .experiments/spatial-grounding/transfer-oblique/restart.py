from occupancy import *
cv2.setNumThreads(2)
sys.argv=['restart','--robust']
labels=json.loads((out/'tail_labels.json').read_text())
def texture(roads):
    # Stable local contrast as evidence of stopped bodies without an empty-road image.
    a=np.array([cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(5,5),1.2) for im in roads],np.float32)
    raw=[]
    for i,b in enumerate(a):
        contrast=abs(b-cv2.GaussianBlur(b,(21,21),5))>16
        still=abs(b-a[max(0,i-2)])<14
        raw.append((contrast & still).reshape(16,20,64).mean((1,2)))
    return np.array([np.mean(raw[max(0,i-9):i+1],axis=0) for i in range(len(a))])
rows=[]
for k,starts in [('O',[0]),('M',[94,165,215,255]),('I',[276,312,345,375])]:
    d=np.load(out/(k+'-road.npz'))
    a=d['roads']; frames=d['frames']
    for t in starts:
        idx=list(frames).index(t*30)
        tests=[('bg',estimate,60),('local',texture,11)]
        if idx:tests.append(('saved',estimate,11))
        for name,fn,warm in tests:
            values=fn(np.concatenate([a[:60],a[idx:]]))[60:] if name=='saved' else fn(a[idx:])
            for j,v in enumerate(values):
                lo,hi=longest(v>=.18)
                rows.append([k,t,name,frames[idx+j],j>=warm,hi-lo>=3,lo,hi])
df=pd.DataFrame(rows,columns='road start model frame ready active lo hi'.split())
df.to_csv(out/'restart.csv',index=False)
for (k,t,m),g in df.groupby(['road','start','model']):
    if k=='O':
        print(m,[(i,len(z),int(z.active.sum())) for i in [12,48,68] if len(z:=g[(g.frame>=i*30)&(g.frame<{12:48,48:68,68:94}[i]*30)])])
    else:
        z=g.iloc[60:]
        if t in [94,276]:
            print(k,m,'negative',z[z.frame*1.001<(143 if k=='M' else 294)*30].active.sum())
            z=z[z.frame*1.001>=(158 if k=='M' else 310)*30]
        print(k,t,m,int(z.active.sum()),len(z))
    if k=='M' and t==94:print([(i,int(g[g.frame==int(i)*30].hi.iloc[0]) if g[g.frame==int(i)*30].active.iloc[0] else None) for i in labels['M']])
