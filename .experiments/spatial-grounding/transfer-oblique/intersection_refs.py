from geometry_local import *
d=np.load(out/'I-road.npz')
a=d['roads']
for j,ts in enumerate([[285,304,315,326],[339,352,372,390]]):
    blocks=[]
    for t in ts:
        i=(t-276)*5
        b=np.hstack([a[i-5],a[i],a[i+5]])
        b[::20,64:68]=(0,255,255)
        blocks.append(np.pad(b,((0,0),(0,8),(0,0))))
    cv2.imwrite(str(out/f'trip{j}.jpg'),cv2.resize(np.hstack(blocks),(1200,480)))
