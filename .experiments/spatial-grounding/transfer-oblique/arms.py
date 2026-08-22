from geometry_local import *
# Survey polygons in overview pixels; pair of upstream then downstream edges.
arms={
'UR in':[(1212,29),(1242,60),(916,320),(875,278)],
'UR out':[(832,275),(802,233),(1129,31),(1150,69)],
'LL in':[(74,599),(98,651),(506,444),(479,408)],
'LL out':[(524,451),(550,501),(179,699),(120,657)],
'UL in':[(363,98),(387,81),(553,291),(530,307)],
'UL out':[(486,339),(460,356),(265,94),(287,78)],
'LR in':[(922,664),(942,646),(768,483),(746,499)],
'LR out':[(768,483),(804,451),(974,615),(942,646)]}
def matrix(poly):
    return cv2.getPerspectiveTransform(np.float32(poly),np.float32([[0,0],[64,0],[64,320],[0,320]]))
def outline(im):
    for k,p in arms.items():
        col=(60,235,255) if k.endswith('in') else (255,210,50)
        cv2.polylines(im,[np.int32(p)],True,col,2,16)
        a,b=np.int32(p).reshape(2,2,2).mean(1).astype(int)
        cv2.arrowedLine(im,tuple(a),tuple(b),col,2,16,tipLength=.08)
        cv2.putText(im,k,tuple((a+b)//2),0,.6,(0,0,0),4,16)
        cv2.putText(im,k,tuple((a+b)//2),0,.6,col,1,16)
if __name__=='__main__':
    im=cv2.imread(str(out/'overview.jpg'))
    outline(im)
    cv2.imwrite(str(out/'arms.jpg'),im)
