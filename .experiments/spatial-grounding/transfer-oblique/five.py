from arms import *
cv2.setNumThreads(2)
if len(sys.argv)!=2:raise SystemExit("Usage: five.py path-to-reference-crop.png")
img=cv2.imread(sys.argv[1])
c=cv2.VideoCapture(str(out/'junction-review.mp4'))
best=[]
for i in range(290):
    ok,a=c.read()
    a=cv2.resize(a[:720],(320,180))
    for w in range(40,85,4):
        b=cv2.resize(img,(w,round(w*440/566)),interpolation=cv2.INTER_AREA)
        _,score,_,(x,y)=cv2.minMaxLoc(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED))
        best.append((score,i,w,x,y))
print(sorted(best,reverse=True)[:4])
