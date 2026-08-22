from queue_trial import dest,points,np,pd,cv2,repo,subprocess
from network_bounded import inputs,table
from network_waiting import Waiting
from continuity_source import clips
from network_export import DEST,primary
from collect import root
import json
folder=DEST/str(primary)/"map"
s=Waiting(1,identity_only=True)
out={}
for sample in inputs(next(clips("main"))):
    row=s.push(*sample)
    if row:out[row[0]]=row[1]
while s.pending:
    f,rows=s.emit()
    out[f]=rows
base=pd.read_csv(folder/"bounded-1.csv")
z=table(out)
pd.testing.assert_frame_equal(z,base[z.columns])
events=pd.DataFrame(s.events,columns="frame episode phase band tail head ids".split())
events.to_csv(folder/"queue-episodes.csv",index=False,mode="x")
print(events.phase.value_counts(),flush=True)
tables=[base,pd.read_csv(dest/"waiting.csv")]
marks=json.loads((root/"temporal-marks.json").read_text())
cap=cv2.VideoCapture(str(repo/"artifacts/originals/Intersection_Merged.MP4"))
cmd=["ffmpeg","-n","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1536x944","-r","10","-i","-","-threads","3","-pix_fmt","yuv420p","-movflags","+faststart",str(dest/"waiting.mp4")]
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
    for start,end in [(10202,10364),(11546,11714),(11840,11966)]:
        cap.set(1,start)
        for f in range(start,end+1,6):
            ok,a=cap.read()
            assert ok
            for _ in range(5):cap.grab()
            out=np.full((944,1536,3),22,np.uint8)
            for i,q in enumerate(tables):
                b=a.copy()
                for p in marks.get(str(f),[]):
                    cv2.circle(b,np.int32(np.array(p)/.3+[2240,0]),28,(255,255,255),5,16)
                for g in q[q.source_frame.eq(f)].itertuples():
                    xy=np.int32(points(g))
                    cv2.polylines(b,[xy],False,(130,245,75),12,16)
                    for p in xy[[0,-1]]:cv2.circle(b,p,16,(130,245,75),-1)
                x=i*768
                out[40:472,x:x+768]=cv2.resize(b,(768,432),interpolation=cv2.INTER_AREA)
                out[512:,x:x+768]=cv2.resize(b[:1080,1920:],(768,432),interpolation=cv2.INTER_AREA)
                cv2.putText(out,["Baseline","Temporal trial"][i]+f"   /   {f}",(x+12,27),0,.7,(245,245,245),1,16)
                cv2.putText(out,"NW inbound    /    white: visual picks    green: queue spans",(x+12,498),0,.56,(245,245,245),1,16)
            for _ in range(13 if str(f) in marks else 1):proc.stdin.write(out.tobytes())
    proc.stdin.close()
    assert proc.wait()==0
