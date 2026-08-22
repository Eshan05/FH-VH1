from arms import *
from network_groups import family
from collections import defaultdict
def run(tracks):
    rows=[]
    for key,p in arms.items():
        matrix0=matrix(p)
        h=defaultdict(list)
        prev=set()
        for f,obs in tracks:
            slow=[];moving=[]
            a=[r for r in obs if family(r[1])=='large']
            if a:
                for r,(x,y) in zip(a,transform(matrix0,np.array([r[2:] for r in a]))):
                    if not(0<=x<64 and 0<=y<320):continue
                    i=r[0]
                    s=h[i]
                    if s and f-s[-1][0]>12:s.clear()
                    s.append((f,y))
                    recent=[v for v in s if f-v[0]<=30]
                    dt=f-recent[0][0]
                    if dt<18:continue
                    speed=(y-recent[0][1])*30/dt/320
                    if speed>.075:moving.append(i)
                    if y-min(z for _,z in s)<16 or y-s[0][1]<10:continue
                    if -.02<=speed<=(.075 if i in prev else .045):slow.append((y,x,i))
            prev=set()
            for y,x,i in slow:
                for z,w,j in slow:
                    if 6<z-y<=65 and abs(x-w)<30:prev.update([i,j])
            if f>=60:rows.append([key,f,len(prev),' '.join(map(str,sorted(prev))),' '.join(map(str,moving))])
    df=pd.DataFrame(rows,columns='arm frame count ids moving'.split())
    df.to_csv(out/'arrival.csv',index=False)
    for k,g in df.groupby('arm'):
        hit=g['count']>=2
        print(k,int(hit.sum()),g[hit].frame.min()/30,g[hit].frame.max()/30,int((hit&~hit.shift(fill_value=False)).sum()))
if __name__=='__main__':
    tracks=list(map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()))
    assert len(tracks)==1996
    run(tracks)
