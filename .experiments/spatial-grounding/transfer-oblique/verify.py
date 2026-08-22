from geometry_local import *
D=data("M")
a=[]
for t in [0,100,130,152,165,189,215,255,300]:
    if t and t*30 not in D:continue
    im=cv2.imread(str(out/f"m{t}.jpg"))
    h=D[t*30][0] if t else np.array([[1.,0,-2400],[0,1,-320],[0,0,1]])
    mat=np.linalg.inv(h)
    poly=transform(mat,quad)-[2400,320]
    cv2.polylines(im,[np.int32(poly)],True,(0,255,255),1,16)
    b=cv2.resize(im[190:370,220:450],(460,360))
    cv2.putText(b,str(t),(5,25),0,.7,(0,255,255),1)
    a.append(b)
while len(a)%3:a.append(np.zeros_like(a[0]))
cv2.imwrite(str(out/"registered.jpg"),np.vstack([np.hstack(a[i:i+3]) for i in range(0,len(a),3)]))
