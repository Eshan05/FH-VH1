from pathlib import Path
import sys,numpy as np,pandas as pd
root=Path(__file__).resolve().parent
repo=root.parents[1]
sys.path.insert(0,str(repo))
from video_intelligence import l1
out=root/'bus-flow'
p=pd.read_csv(out/'south.csv')
polys=l1.load_roi_polygons(str(repo/'configs/l1_rois.json'),'Intersection_Merged.MP4',3840,2160)
# Test only the lower edge of this road. Not a global buffer on every ROI.
extension=np.int32([[2050,1350],[2430,1350],[3360,2160],[2850,2160]])
frame=np.zeros((2160,3840,3),np.uint8)
rows=[]
for name,roi in [('base',polys),('trial',polys+[extension])]:
    tracker=l1.make_tracker('fasttrack',.35,.15,30,'0')
    for f,g in p.groupby('frame'):
        d=l1.DetectionSet(g[['x1','y1','x2','y2']].to_numpy(np.float32),g.confidence.to_numpy(np.float32),g['class'].map({'bus':4,'van':6}).to_numpy(np.int32))
        d=l1.filter_to_roi(d,roi)
        tracks=l1.update_tracker(tracker,d,frame,l1.EDNET_CANONICAL_NAMES)
        rows.append([name,f,len(d),len(tracks),' '.join(str(t.track_id) for t in tracks)])
r=pd.DataFrame(rows,columns=['mode','frame','boxes','tracks','ids'])
print(r.groupby(['mode','ids']).size())
r.to_csv(out/'south-trial.csv',index=False)
