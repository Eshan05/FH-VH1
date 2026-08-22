from divider import *
def label(a,s,x,y,c=(248,248,248),size=.72):
    cv2.putText(a,s,(x,y),0,size,(18,18,18),4,16)
    cv2.putText(a,s,(x,y),0,size,c,2,16)
def pix(p):return tuple(np.rint((p-[-105,19])*[6.1,-6.1]).astype(int))
colors={'W':(51,183,255),'E':(213,229,47)}
training=(247,215,119)
test=(243,135,251)
cap=cv2.VideoCapture(str(repo/'artifacts/originals/Intersection_Merged.MP4'))
cap.set(1,9890)
ff=subprocess.Popen(['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','bgr24','-s','1600x984','-r','5000/1001','-i','-','-c:v','libx264','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'divider.mp4')],stdin=subprocess.PIPE)
try:
    for f in range(9890,10035,6):
        if f!=9890:
            for _ in range(5):assert cap.grab()
        ok,im=cap.read()
        assert ok
        a=np.full((984,1600,3),23,np.uint8)
        a[:450,:800]=cv2.resize(im,(800,450),interpolation=cv2.INTER_AREA)
        label(a,'BANER ROAD    /    '+str(round(f*1001/30000,1))+' s',840,62,size=1)
        label(a,'Fit divider',840,122,training,.9)
        label(a,'Held-out divider',1120,122,test,.9)
        label(a,'Median held-out offset from map midpoint',840,196,size=.89)
        label(a,'7.02 m   to   3.89 m',840,261,size=1.25)
        label(a,'Vehicle rings: observed travel direction',840,339)
        label(a,'Eastbound',840,397,colors['E'],.86)
        label(a,'Westbound',1080,397,colors['W'],.86)
        for i,pt in enumerate(fit+check):
            cv2.circle(a,tuple(np.rint(np.array(pt)/1.8).astype(int)),5,training if i<len(fit) else test,-1,16)
        for r in df[df.frame==f].itertuples():
            cv2.circle(a,(round(r.x/4.8),round(r.y/4.8)),11,colors[r.expected],2,16)
        for idx,delta in enumerate([np.zeros(2),shift]):
            panel=a[508:918,idx*800+3:idx*800+797]
            panel[:]=(39,34,31)
            label(a,['L2 projection','Divider correction'][idx],idx*800+23,491,size=.94)
            for k,line in ways.items():
                pts=np.array([pix(p) for p in line])
                cv2.polylines(panel,[pts],False,(77,70,66),32,16)
                cv2.polylines(panel,[pts],False,colors[k],2,16)
            for i,p in enumerate(P):
                cv2.circle(panel,pix(p+delta),5,training if i<len(fit) else test,-1,16)
            for r in df[df.frame==f].itertuples():
                pt=pix([r.e,r.n]+delta)
                cv2.circle(panel,pt,9,(12,12,12),5,16)
                cv2.circle(panel,pt,9,colors[r.expected],3,16)
                if r.id in (121,18,80):label(panel,str(r.id),pt[0]-12,pt[1]-15,size=.59)
            label(panel,'10 m',24,363)
            cv2.line(panel,(24,378),(85,378),(250,250,250),3)
        label(a,'North up   /   Unsnapped positions   /   No lane assignments',20,962)
        label(a,'Map data (c) OpenStreetMap contributors   /   ODbL',950,962,size=.68)
        ff.stdin.write(a.tobytes())
finally:
    cap.release()
    ff.stdin.close()
    assert ff.wait()==0
