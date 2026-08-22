"""Offline regression checks for local calibration experiments, not a measurement of absolute accuracy."""
from collections import Counter
import json
import unittest
from register import features,link_geometry,dividers,pair,side,root,H,en
from road_points import stations
from elevation_check import data,stations as source,altitude,ground,local_map,pose,f_raw
from transfer import road_h,by_arm,arms,f,transform,np,pd
from scene import cv2

class ElevationChecks(unittest.TestCase):
    def test_arm_order(self):
        _,other=link_geometry(reversed(features))
        self.assertEqual(set(other),set(dividers))
        self.assertEqual(len(other),2)
        for arm in other:
            np.testing.assert_allclose(other[arm],dividers[arm])
        a,b=other.values()
        self.assertGreater(np.linalg.norm(a.mean(0)-b.mean(0)),10)
        self.assertGreater(road_h,min(by_arm(f,[arm]) for arm in arms))
        self.assertLess(road_h,max(by_arm(f,[arm]) for arm in arms))

    def test_junction(self):
        for k,v in stations(pair,side).items():
            self.assertEqual(v,source[k])
        crossings=np.array([source['points'][way+':+0'] for way in source['ways'][:2]])
        np.testing.assert_allclose(crossings.mean(axis=0),source['points']['junction'],atol=1e-7,rtol=0)
        self.assertLess(np.ptp([ground[way+':+0'] for way in source['ways'][:2]]),1)
        self.assertLess(abs(ground.junction-(data.srtm30m.junction+data.egm96.junction)),3)
        # Independent sign check: orthometric aircraft elevation is higher than its ellipsoidal value here.
        self.assertAlmostEqual(altitude+data.cop30.junction,source['absolute_m']-data.egm08.junction,places=5)

    def test_baseline(self):
        samples=np.array([[0.,0.],[1920.,1080.],[3839.,2159.]])
        np.testing.assert_allclose(transform(local_map(f_raw,pose.relative_altitude_m),samples),
                                   transform(H,samples),atol=1e-4)

    def test_export(self):
        doc=json.loads((root/'road-fit.geojson').read_text())
        k=pd.read_csv(root.parent/'class-flow/tracks.csv').set_index(['track_id','path_id','source_frame'])
        T=np.array(doc['calibration']['pixel_to_local_en'])
        spans=[]
        coords=[]
        for feature in doc['features']:
            a=feature['properties']
            pts=np.reshape(feature['geometry']['coordinates'],(-1,2))
            frames=range(a['first_frame'],a['last_frame']+1,a['stride'])
            self.assertEqual(len(pts),len(frames))
            self.assertEqual(feature['geometry']['type'],'Point' if len(pts)==1 else 'LineString')
            spans.extend((a['track'],a['path'],i) for i in frames)
            coords.extend(pts)
        self.assertEqual(Counter(spans),Counter(k.index))
        raw=transform(np.linalg.inv(H),en(k.loc[spans,['lon','lat']]))
        back=transform(np.linalg.inv(T),en(coords))
        self.assertLess(np.linalg.norm(raw-back,axis=1).max(),.1)

    def test_movies(self):
        for movie,n in [('road-replay.mp4',150),('elevation.mp4',55)]:
            cap=cv2.VideoCapture(str(root/movie))
            count=0
            while True:
                ok,frame=cap.read()
                if not ok:break
                if count%10==0:
                    self.assertGreater(frame[::10,::10].std(),10)
                count+=1
            cap.release()
            self.assertEqual(n,count)

if __name__=='__main__':unittest.main(verbosity=2)
