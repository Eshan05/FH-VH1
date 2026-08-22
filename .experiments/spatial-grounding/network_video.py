import subprocess
from network import *
teal=(203,229,52)
gold=(47,186,255)
white=(242,244,242)
sub=(179,176,168)
ink=(30,25,22)
colors={'E':teal,'W':gold}
def label(im,s,x,y,size=.72,c=white):
    cv2.putText(im,s,(x,y),0,size,c,2,cv2.LINE_AA)
def geo(line):
    return np.rint((ground(line)-[-111,30])*[4.3,-4.3]+[12,8]).astype(np.int32)
def paintmap(im,convert):
    layer=im.copy()
    for key,poly in links.items():
        pts=convert(poly)
        cv2.fillPoly(layer,[pts],colors[key[-1]])
    cv2.addWeighted(layer,.14,im,.86,0,im)
    for key,poly in links.items():
        pts=convert(poly)
        cv2.polylines(im,[pts],True,colors[key[-1]],2,16)
    for line in arms.values():cv2.polylines(im,[convert(line)],False,white,3,16)
    cv2.polylines(im,[convert(paint)],False,(236,136,229),3,16)
base=np.full((430,600,3),(40,34,29),np.uint8)
paintmap(base,geo)
for feat in features[7:]:
    if feat['properties']['role']!='observed through path':continue
    points=np.radians(np.array(feat['geometry']['coordinates'])-[pose.longitude,pose.latitude])*l2.EARTH_RADIUS_M*[np.cos(np.radians(pose.latitude)),1]
    cv2.polylines(base,[np.rint((points-[-111,30])*[4.3,-4.3]+[12,8]).astype(np.int32)],False,(175,146,149),1,16)
label(base,'N',544,40)
cv2.arrowedLine(base,(552,92),(552,52),white,2,16,tipLength=.3)
label(base,'10 m',20,391,.61)
cv2.line(base,(20,404),(63,404),white,3)
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','2040x972','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'road-network.mp4')],stdin=subprocess.PIPE)
try:
    for f in range(9890,10190,6):
        if f!=9890:
            for _ in range(5):assert cap.grab()
        ok,img=cap.read()
        assert ok
        a=np.full((972,2040,3),ink,np.uint8)
        view=a[80:890,:1440]
        view[:]=cv2.resize(img,(1440,810),interpolation=cv2.INTER_AREA)
        inv=np.linalg.inv(mat[f])
        def screen(line):
            return np.rint(cv2.perspectiveTransform(np.asarray(line,dtype=float)[None]/.375,inv)[0]*.375).astype(np.int32)
        paintmap(view,screen)
        overlay=view.copy()
        for feat in features[7:]:
            track=k[k.track_id==int(feat['properties']['name'])].sort_values('source_frame')
            for _,part in track.groupby(track.source_frame.diff().ne(6).cumsum()):
                if len(part)<6 or len(part[part.link!=''])<6:continue
                pts=screen(part[['x','y']].to_numpy())
                cv2.polylines(overlay,[pts],False,ink,5,16)
                cv2.polylines(overlay,[pts],False,(227,220,220),2,16)
        cv2.addWeighted(overlay,.64,view,.36,0,view)
        panel=a[80:510,1440:]
        panel[:]=base
        g=k[k.source_frame==f]
        b=g[g.link!='']
        for r in b.itertuples():
            c=colors[r.dir]
            x,y,u,v=np.rint(np.array([r.x1,r.y1,r.x2,r.y2])*.375).astype(int)
            pt=(round(r.center_x*.375),round(r.center_y*.375))
            cv2.circle(view,pt,5,ink,-1,16)
            cv2.circle(view,pt,4,c,-1,16)
            cv2.circle(panel,tuple(np.rint((np.array([r.east,r.north])-[-111,30])*[4.3,-4.3]+[12,8]).astype(int)),4,c,-1,16)
            if r.track_id in (121,18,25,80,72):
                cv2.rectangle(view,(x,y),(u,v),c,2,16)
                s=f'{r.track_id} {r.dir}'+(' / '+r.lane if r.lane else '')
                ty=y-8 if r.track_id not in (12,25,67) else v+25
                tx=max(0,min(1430-cv2.getTextSize(s,0,.58,2)[0][0],x))
                cv2.rectangle(view,(tx-3,ty-18),(tx+cv2.getTextSize(s,0,.58,2)[0][0]+3,ty+4),ink,-1)
                label(view,s,tx,ty,.58,c)
        label(a,'BANER ROAD    /    NETWORK BINDING',30,51,1.03)
        label(a,f'{f*1001/30000:.1f} s     /     {f}',1110,50,.84,sub)
        label(a,'SRT ground plane   /   North up',1474,50,.89)
        label(a,'BANER ROAD    /    LIVE TRACKS',1474,560,.8)
        for j,(s,c,n) in enumerate([('Eastbound link',teal,sum(b.dir=='E')),('Westbound link',gold,sum(b.dir=='W')),('No link assigned',sub,len(g)-len(b))]):
            label(a,s,1474,609+j*43,.79,c)
            label(a,str(n),1940,609+j*43,.83,c)
        label(a,'MARKED STRETCH    /    EASTBOUND',1474,766,.72)
        for j,l in enumerate(['median','outer']):
            sel=b[b.lane==l]
            label(a,l.title(),1474,811+45*j,.8)
            label(a,str(len(sel))+' tracks',1640,811+45*j,.76)
            label(a,(f'{sel.speed_kmh.median():.1f} km/h' if len(sel) else 'n/a'),1830,811+45*j,.76,teal)
        label(a,'Dots: assigned tracks     /     Boxes: selected IDs     /     Pink: visible lane split     /     Grey: 30 s through paths',28,940,.74,sub)
        label(a,'Estimated geometry   /   Median speed',1474,940,.72,sub)
        ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
