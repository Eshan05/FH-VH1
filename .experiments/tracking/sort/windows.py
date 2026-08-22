from cases import *
spec=[("Intersection120",1,2810,260,300,200),("Intersection120",26,2810,260,300,200),("Intersection330",1,3150,96,720,480),("Multi_Road120",1,1350,460,450,300)]
if __name__=="__main__":
    for name in dict.fromkeys(r[0] for r in spec):
        for f,im in frames(name):
            for j,(n,start,x,y,w,h) in enumerate(spec):
                if n==name and start<=f<start+25:
                    cv2.imwrite(f"sample{j}_{f-start}.png",cv2.resize(im[y:y+h,x:x+w],(540,360)))
    for j in range(4):
        a=[cv2.resize(cv2.imread(f"sample{j}_{k}.png"),(270,180)) for k in range(0,25,3)]
        cv2.imwrite(f"window{j}.jpg",np.vstack([np.hstack(a[i:i+3]) for i in range(0,9,3)]))
