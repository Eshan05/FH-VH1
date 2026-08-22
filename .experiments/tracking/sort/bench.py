import os,sys
sys.path.insert(0,'compat')
from cases import *
sys.path[:0]=['lib','upstream',str(project)]
os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD']='1'
import torch,boxmot
from AFLink.AppFreeLink import AFLink,LinkData,PostLinker
from GSI import GSInterpolation
os.chdir(project)
from video_intelligence import l1
os.chdir(Path(__file__).parent)
torch.set_num_threads(2)
cv2.setNumThreads(3)
class Replay(l1.RoadUserDetector):
    def __init__(self):
        self.nms_iou=.5
        self.max_detections=800
        self._roi_mask_key=None
    def _infer(self,image):
        x,y,b,s,c=next(self.it)
        assert image.ctypes.data-im.ctypes.data==im.strides[0]*y+3*x
        return l1.DetectionSet(np.array(b,np.float32).reshape(-1,4),np.array(s,np.float32),np.array(c,np.int32))
model=PostLinker()
aligned='--aligned' in sys.argv
if aligned:
    import yaml
    src=src.resolve()
    weights=Path('osnet_x0_25_msmt17.pt').resolve()
    Path('aligned').mkdir(exist_ok=True)
def tracker(k):
    path=boxmot.get_tracker_config(k)
    args=None
    if aligned:
        args={a:b['default'] for a,b in yaml.safe_load(path.read_text()).items()}
        if k=='botsort':args.update(track_high_thresh=.35,track_low_thresh=.15,new_track_thresh=.35)
        elif k=='strongsort':args.update(min_conf=.35)
        else:args.update(det_thresh=.35)
    return boxmot.create_tracker(k,path,weights if aligned else Path('osnet_x0_25_msmt17.pt'),torch.device('cuda:0'),False,evolve_param_dict=args)
model.load_state_dict(torch.load('af.pth',map_location='cpu',weights_only=True))
if aligned:
    import cases
    cases.src=src
    os.chdir('aligned')
for name in ['Intersection330','Intersection120','Multi_Road120']:
    dest=Path(name+'.json')
    if dest.exists():continue
    net=Replay()
    poly=l1.load_roi_polygons(str(project/'configs/l1_rois.json'),name[:-3]+'_Merged.MP4',3840,2160)
    ts={k:tracker(k) for k in ['ocsort','botsort','deepocsort','strongsort']}
    print(name,ts['botsort'].with_reid,ts['deepocsort'].embedding_off,flush=True)
    out={k:[] for k in ts}
    out['fasttrack']=json.loads((src/dest).read_text())['base']
    for f,im in frames(name):
        net.it=iter(json.loads((src/name/f'{f:02}.json').read_text())['raw'])
        d=net.detect(im,'tiled',1280,.2,'ownership',poly)
        det=np.column_stack((d.boxes,d.scores,d.classes)).astype(np.float32)
        emb=ts['strongsort'].model.get_features(det[:,:4],im)
        for k,t in ts.items():
            result=t.update(det.copy(),im,**({} if k=='ocsort' else {'embs':emb.copy()}))
            for x,y,u,v,i,s,c,*_ in result.tolist():out[k].append([f,int(i),int(c),x,y,u,v])
        if f%10==0:print(name,f,flush=True)
    np.savetxt(name+'.txt',[[f,i,x,y,u-x,v-y,1,-1,-1,-1] for f,i,c,x,y,u,v in out['strongsort']],delimiter=',')
    AFLink(name+'.txt',name+'.linked',model,LinkData('',''),(0,30),75,.05).link()
    GSInterpolation(name+'.linked',name+'.gsi',20,10)
    out['strong++']=[[int(f),int(i),-1,x,y,x+w,y+h] for f,i,x,y,w,h,*_ in np.loadtxt(name+'.gsi',delimiter=',')]
    dest.write_text(json.dumps(out))
