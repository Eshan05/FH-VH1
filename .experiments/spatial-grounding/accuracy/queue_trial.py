"""Retrospective centre-span experiment. Does not overwrite the map export."""
from spatial import (root,run,clips,ref,votes,bind,attach_motion,attach_sections,
                     matrices,transform,S,subsection,geometry,np,pd,queues,negatives)
from network_evidence import read, DEST, primary
from network_queues import eligibility, groups, annotate
from approach_views import repo
import cv2,subprocess

dest=root/'queue-trial'
dest.mkdir(exist_ok=True)
mats=matrices()
def points(g):
    axis=geometry()[g.band].axis
    return transform(np.linalg.inv(mats[g.source_frame])@S,subsection(axis,g.tail_m,g.head_m))

def prepare(k):
    attach_sections(k)
    k["same_1m"]=k["same_2m"]=""
    eligibility(k,retrospective=True)

def evaluate():
    k,_=read(DEST/str(primary))
    prepare(k)
    baseline=pd.read_csv(root.parent/"network-pass/330/map/queues.csv")
    results=[]
    trials={"original":baseline,"dwell":groups(k)}
    for m in [1.0,1.25,1.5]:
        trials[str(m)]=groups(k,clearance=m)
    for label,q in trials.items():
        annotate(k,q)
        for (f,side),line in queues.items():
            ref_len=2*np.linalg.norm(np.subtract(*line))
            lengths=[]
            for g in q[q.source_frame.eq(f)&q.band.str.endswith("/"+side)].itertuples():
                xy=points(g)
                lengths.append(np.linalg.norm(xy[-1]-xy[0]))
            results.append([label,f,side,ref_len,max(lengths,default=np.nan),len(lengths)])
    df=pd.DataFrame(results,columns="trial frame side reference_px centre_px groups".split())
    df["error_px"]=(df.reference_px-df.centre_px).abs()
    df.to_csv(dest/"errors.csv",index=False)
    print(df.groupby("trial").error_px.mean())
    q=trials["1.25"]
    q.to_csv(dest/"centres.csv",index=False)
    checks=[]
    for clip in clips:
        t=pd.read_csv(run/f"input-{clip}.csv")
        t=t[~t.class_name.isin(["person","bicycle"])].copy()
        t["stage"]=""
        z,j,_=bind(t,votes,ref)
        attach_motion(z,j,ref)
        prepare(z)
        hits=groups(z,clearance=1.25)
        for f in set(negatives)&set(z.source_frame):
            checks.append((f,int(hits.source_frame.eq(f).sum())))
    assert sorted(f for f,n in checks)==sorted(negatives)
    print(checks)
    pd.DataFrame(checks,columns=["frame","groups"]).to_csv(dest/"negatives.csv",index=False)

def film():
    cv2.setNumThreads(2)
    cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
    tables=[pd.read_csv(root.parent/"network-pass/330/map/queues.csv"),pd.read_csv(dest/"centres.csv")]
    last=max(f for f,_ in queues)
    first=min(f for f,_ in queues)-60
    cap.set(1,first)
    cmd=["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1440x560","-r","15","-i","-","-pix_fmt","yuv420p","-movflags","+faststart",str(dest/"comparison.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for f in range(first,last+1,6):
            ok,raw=cap.read()
            assert ok
            for _ in range(5):cap.grab()
            out=np.zeros((560,1440,3),np.uint8)
            marked=any(t==f for t,_ in queues)
            for i,q in enumerate(tables):
                img=raw[:1040,2200:].copy()
                for (t,side),line in queues.items():
                    if t==f:cv2.line(img,*((np.array(line)+[100,0])*2),(255,255,255),6,16)
                color=(45,184,255) if not i else (155,248,70)
                for g in q[q.source_frame.eq(f)].itertuples():
                    xy=np.int32(points(g)-[2200,0])
                    cv2.polylines(img,[xy],False,color,10,16)
                    for p in xy[[0,-1]]:cv2.circle(img,p,13,color,-1,16)
                x=i*720
                out[55:512,x:x+720]=cv2.resize(img,(720,457),interpolation=cv2.INTER_AREA)
                cv2.putText(out,["Original","Retrospective"][i]+"   /   frame "+str(f),(x+18,36),0,.8,color,2,16)
            cv2.putText(out,"Dots: group endpoints    /    Lines: centre spans    /    White: manual extent on marked frames",(20,544),0,.7,(255,255,255),2,16)
            for _ in range(30 if marked else 4):proc.stdin.write(out.tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    cap.release()

if __name__=="__main__":
    evaluate()
    film()
