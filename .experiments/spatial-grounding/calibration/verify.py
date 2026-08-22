from register import H,M,transform,l2,pd,np,cfg,pose,root
uv=np.array([[1920.,270.],[1920.,1080.],[1920.,1890.]])
direct=l2.project_ground_points(pd.DataFrame(uv,columns=['bottom_x','bottom_y']),cfg,pose)
np.testing.assert_allclose(transform(H,uv),direct[['ground_east_m_raw','ground_north_m_raw']],atol=1e-4)
def jac(h,u):
    return (h[:2,:2]-np.outer(transform(h,[u])[0],h[2,:2]))/(h[2,:2]@u+h[2,2])
for u in uv:
    J=jac(H,u)
    step=np.eye(2)*.01
    fd=(transform(H,u+step)-transform(H,u-step)).T/.02
    np.testing.assert_allclose(fd,J,atol=1e-8)
    K=jac(M@H,u)
    np.testing.assert_allclose(K.T@K,J.T@J,atol=1e-10)
    print(u,np.linalg.norm(J,axis=0))
d=pd.read_csv(root/'drift.csv')
d=d[d.frame>9890]
print(len(d),d.patch.nunique(),d[['telemetry','stabilized']].quantile([.5,.95,1]))
print(pd.read_csv(root/'errors.csv')[['telemetry','roads']].median())
