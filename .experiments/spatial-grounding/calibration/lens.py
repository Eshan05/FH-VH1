from scene import cv2,np,repo,root,pd

def edges(im,pitch):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    raw=cv2.createLineSegmentDetector().detect(gray)[0].reshape(-1,4)
    a,b=raw[:,:2],raw[:,2:]
    length=np.linalg.norm(b-a,axis=1)
    dx,dy=(b-a).T
    x,y=((a+b)/2-[1920,1080]).T
    t=np.tan(np.radians(pitch))
    ok=(length>75)&(abs(x)>400)&(abs(dx)>10)&(abs(dy)>20)&(y>-840)
    f=(y[ok]-x[ok]*dy[ok]/dx[ok])*t
    return raw[ok],f,length[ok]

def estimate(im,pitch):
    lines,f,length=edges(im,pitch)
    grid=np.arange(1200,4201,10)
    score=np.minimum(length,300)@np.maximum(0,1-abs(f[:,None]-grid)/140)
    best=grid[score.argmax()]
    use=abs(f-best)<140
    return best,lines[use],f[use],length[use]

if __name__=='__main__':
    rows=[]
    for name,pitch in [('Intersection',63.1),('Multi_Road',18.5)]:
        cap=cv2.VideoCapture(str(repo/'artifacts/originals'/(name+'_Merged.MP4')))
        for sec in [0,120,240]:
            cap.set(cv2.CAP_PROP_POS_MSEC,sec*1000)
            ok,im=cap.read()
            assert ok
            best,lines,f,length=estimate(im,pitch)
            print(name,sec,best,len(lines),np.percentile(f,[25,50,75]))
            for line,fi,w in zip(lines,f,length):
                rows.append([name,sec,*line,fi,w])
                cv2.line(im,tuple(line[:2].astype(int)),tuple(line[2:].astype(int)),(0,240,255),7)
            if not sec:cv2.imwrite(str(root/(name+'-edges.jpg')),cv2.resize(im,(800,450)))
        cap.release()
    pd.DataFrame(rows,columns='clip seconds x1 y1 x2 y2 f length'.split()).to_csv(root/'lens.csv',index=False)
