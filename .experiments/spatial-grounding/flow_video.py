from discover import *
import subprocess
ink=(28,23,20)
white=(244,244,244)
teal=(202,222,45)
gold=(54,189,250)
rose=(149,83,255)
lilac=(255,162,198)
def label(a,t,x,y,c=white,size=.75):
    cv2.putText(a,t,(x,y),0,size,c,2,16)
def north(xy):
    return np.rint((ground(xy)-[-111,30])*[4.3,-4.3]+[12,8]).astype(np.int32)
def paint(a,project):
    layer=a.copy()
    for feat in features[:4]:
        l=feat['properties']['link']
        v=edges[l[-1]]
        lo,hi=(-750,-155) if l.startswith('SE') else (155,800)
        pts=project(np.vstack([segment(lo,hi,divider),segment(hi,lo,v)]))
        color=teal if l.endswith('E') else gold
        cv2.fillPoly(layer,[pts],color)
        cv2.polylines(a,[pts],True,color,2,16)
    cv2.addWeighted(layer,.13,a,.87,0,a)
    layer=a.copy()
    for route,i,xy in paths+partials:
        pts=project(xy)
        c=white if route.startswith('junction') else lilac if 'south' in route else (175,160,131)
        cv2.polylines(layer,[pts],False,ink,4,16)
        cv2.polylines(layer,[pts],False,c,2,16)
    cv2.addWeighted(layer,.57,a,.43,0,a)
    for l in lines:cv2.polylines(a,[project(l)],False,white,2,16)
    cv2.polylines(a,[project(line)],False,teal,3,16)
base=np.full((420,600,3),(40,34,29),np.uint8)
paint(base,north)
label(base,'N',544,40)
cv2.arrowedLine(base,(552,92),(552,52),white,2,16,tipLength=.3)
label(base,'10 m',20,376)
cv2.line(base,(20,388),(63,388),white,3)
def stroke(a,p):
    cv2.polylines(a,[p],False,ink,10,16)
    cv2.polylines(a,[p],False,rose,6,16)
    for v in [p[0],p[-1]]:cv2.circle(a,v,7,rose,-1,16)
def render(f,im):
    a=np.full((972,2040,3),ink,np.uint8)
    view=a[80:890,:1440]
    view[:]=cv2.resize(im,(1440,810),interpolation=cv2.INTER_AREA)
    inv=np.linalg.inv(mat[f])
    def screen(xy):return np.rint(cv2.perspectiveTransform(np.asarray(xy,dtype=float)[None]/.375,inv)[0]*.375).astype(np.int32)
    paint(view,screen)
    panel=a[80:500,1440:]
    panel[:]=base
    sub=k[k.source_frame==f]
    active=sub[(sub.link!='')|(sub.state=='junction')]
    for r in active.itertuples():
        c=teal if r.direction=='E' else gold if r.direction=='W' else lilac
        p=round(r.center_x*.375),round(r.center_y*.375)
        q=tuple(np.rint((np.array([r.east,r.north])-[-111,30])*[4.3,-4.3]+[12,8]).astype(int))
        for img,pt in [(panel,q),(view,p)]:
            cv2.circle(img,pt,5,ink,-1,16)
            cv2.circle(img,pt,3,c,-1,16)
        if riders and r.class_name=='motorcycle':
            cv2.circle(view,p,9,c,2,16)
        if r.track_id in [121,64,19,154,214,196] and r.route:
            past=k[(k.part==r.part)&(k.source_frame<=f)&(k.source_frame>f-120)]
            if len(past)>2:
                cv2.polylines(view,[screen(past[['x','y']].to_numpy())],False,lilac,4,16)
                cv2.polylines(panel,[north(past[['x','y']].to_numpy())],False,lilac,3,16)
            cv2.circle(view,p,17,lilac,3,16)
            cv2.rectangle(view,(p[0]-22,p[1]-42),(p[0]+22,p[1]-19),ink,-1)
            label(view,str(r.track_id),p[0]-18,p[1]-24,lilac,.56)
    current=[q for q in queues if q[0]==f]
    for _,l,ids,z,xy in current:
        stroke(view,screen(xy))
        stroke(panel,north(xy))
        for r in sub[sub.track_id.isin(ids)].itertuples():
            cv2.circle(view,(round(r.center_x*.375),round(r.center_y*.375)),14,rose,3,16)
    label(a,'BANER ROAD    /    MOTORCYCLES RINGED' if riders else 'BANER ROAD    /    MOVEMENT NETWORK',28,53,white,1.02)
    label(a,f'{f*1001/30000:.1f} s    /    {f}',1100,52)
    label(a,'SRT projection   /   North up',1470,52,white,.9)
    turns=sum(('south' in v) != ('north' in v) for v,i,p in paths)
    label(a,'OBSERVED PATHS    /    30 s',1470,543)
    label(a,f'{len(paths)-turns} through     {turns} turns     {len(partials)} partial',1470,590,lilac,.87)
    label(a,'EASTBOUND    /    MARKED SECTION',1470,660)
    for j,l in enumerate(['median','outer']):
        sel=sub[sub.lane==l]
        label(a,l.title(),1470,701+40*j,teal)
        label(a,f'{len(sel)} tracks',1625,701+40*j)
        label(a,f'{sel.speed_kmh.median():.1f} km/h' if sel.speed_kmh.notna().any() else 'n/a',1820,701+40*j)
    label(a,'LONGEST SLOW GROUP   /   CENTRE SPAN',1470,806,white,.69)
    if current:
        _,l,ids,z,xy=max(current,key=lambda q:q[3])
        label(a,f'{l.title()}    {len(ids)} tracks    {z:.1f} m',1470,859,rose,.92)
    else:label(a,'No qualifying group',1470,859,white,.85)
    label(a,'Eastbound',28,940,teal)
    label(a,'Westbound',212,940,gold)
    label(a,'Turns / junction',405,940,lilac)
    label(a,'Slow group',655,940,rose)
    label(a,'Speed excludes motorcycles   /   Slow groups are not queues' if riders else 'Estimated geometry   /   Slow groups are not confirmed queues',950,940,white,.76)
    return a
if __name__=='__main__':
    cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
    ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','2040x972','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'network.mp4')],stdin=subprocess.PIPE)
    try:
        for start in (10190,10520):
            cap.set(1,start)
            for f in range(start,start+150,6):
                if f!=start:
                    for _ in range(5):assert cap.grab()
                ok,im=cap.read()
                assert ok
                ff.stdin.write(render(f,im).tobytes())
    finally:
        cap.release()
        ff.stdin.close()
        assert ff.wait()==0
