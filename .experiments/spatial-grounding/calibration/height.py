from register import main,branch,H,pair,side,pose,transform,np,pd,root,signed,least_squares
from fleet import camera,extent

def projection(f,h,yaw=0):
    p=pose.copy()
    p.relative_altitude_m=h
    p.focal_mm=f*36/3840
    p.gimbal_yaw_deg+=yaw
    return camera(p)

def residual(f,h,yaw=0):
    T=np.linalg.inv(projection(f,h,yaw)[:,[0,1,3]])@np.linalg.inv(H)
    a=transform(T,main)
    b=transform(T,branch)
    return np.mean([signed(a,l) for _,_,l in pair],axis=0),signed(b,side[2])

def fit_height(f,yaw,arm):
    def err(x):return residual(f,x[0],yaw)[arm]
    return least_squares(err,[90],bounds=(40,160),loss='soft_l1').x[0]

def cars(f,h):
    p=projection(f,h)
    inv=np.linalg.inv(p[:,[0,1,3]])
    k=pd.read_csv(root/'approach30_anchors.csv')
    g=pd.read_csv(root/'approach30_fleet.csv').query("prior=='base'").merge(k,left_on=['run','frame'],right_on=['run','source_frame'])
    vals=[]
    for _,a in g.groupby('run'):
        xy=transform(inv,a[['center_x','center_y']])*(1-.75/h)
        u=xy[-1]-xy[0]
        pred=extent(p,xy,np.tile(u/np.linalg.norm(u),(len(a),1)),(4.1,1.75,1.5))
        obs=np.column_stack([a.x2-a.x1,a.y2-a.y1])
        vals.append([a.track.iloc[0],np.median((obs*pred).sum(1)/(obs**2).sum(1))])
    return pd.DataFrame(vals).groupby(0)[1].median().median()

if __name__=='__main__':
    np.testing.assert_allclose(transform(np.linalg.inv(projection(2560,pose.relative_altitude_m)[:,[0,1,3]])@np.linalg.inv(H),main),main,atol=1e-4)
    rows=[]
    for f in [2560,2750,2820,2900]:
        for yaw in [-2,0,2]:
            a,b=[fit_height(f,yaw,i) for i in range(2)]
            rows.append([f,yaw,a,b,*[np.median(abs(x)) for x in residual(f,a,yaw)]])
        for h in [pose.relative_altitude_m,fit_height(f,0,0)]:
            print(round(f),round(h,2),[round(np.median(abs(x)),2) for x in residual(f,h)],round(cars(f,h),3))
    d=pd.DataFrame(rows,columns='f yaw_delta main_h branch_h main_med branch_med'.split())
    print(d.round(2).to_string(index=False))
    d.to_csv(root/'heights.csv',index=False)
