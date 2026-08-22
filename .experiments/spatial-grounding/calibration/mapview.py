from scene import *
import xml.etree.ElementTree as ET
tree=ET.parse(root.parent/'baner.osm')
nodes={n.get('id'):np.radians([float(n.get('lon'))-pose.longitude,float(n.get('lat'))-pose.latitude])*l2.EARTH_RADIUS_M*[np.cos(np.radians(pose.latitude)),1] for n in tree.findall('node')}
roads={}
for way in tree.findall('way'):
    tag={t.get('k'):t.get('v') for t in way.findall('tag')}
    if 'highway' not in tag:continue
    pts=transform(C,[nodes[n.get('ref')] for n in way.findall('nd')])
    roads[way.get('id')]=(pts,tag['highway'])
if __name__=='__main__':
    for key in ['ortho','sat']:
        im=cv2.imread(str(root/(key+'.jpg')))
        cv2.imwrite(str(root/(key+'-crop.jpg')),cv2.resize(im[335:730,235:725],(980,790)))
        for id,(p,t) in roads.items():
            cv2.polylines(im,[np.rint(p).astype('int32')],False,(0,255,240) if t=='primary' else (40,60,255),2)
            if key=='sat' and (np.linalg.norm(p-512,axis=1)<180).any():print(id,t,p[np.linalg.norm(p-512,axis=1)<300].round(0).tolist())
        cv2.imwrite(str(root/(key+'-map.jpg')),im[260:800,120:920])
