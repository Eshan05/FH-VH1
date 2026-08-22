"""Focused offline checks: analytic fixtures, exported observations and encoded footage."""
import unittest
from types import SimpleNamespace

from road_metrics import (np, pd, cv2, FPS, distance, subsection, station, turn, sections, gate_runs,
                          movements, consecutive_groups, velocity, slow_vehicles)
from road_strips import (out, root, src, T, cal, en, transform, json, stabilization)


class RoadMeasures(unittest.TestCase):
    def test_bend(self):
        line = np.array([[0.,0.],[8.,0.],[8.,7.]])
        np.testing.assert_allclose(station(np.array([[1.,1.],[9.,4.]]), line), [1.,12.])
        section = subsection(line, 1.,12.)
        np.testing.assert_allclose(section, [[1.,0.],[8.,0.],[8.,4.]])
        self.assertAlmostEqual(distance(section)[-1], 11.)
        self.assertLess(np.linalg.norm(section[-1]-section[0]), 11.)

    def test_turn_direction(self):
        east, north = np.eye(2)
        for v,label in [(north,'left'),(-north,'right'),(east,'through'),(-east,'reverse')]:
            self.assertEqual(turn(east, v)[0], label)
        self.assertEqual(turn(-north, east)[0], 'left')

    def test_gates(self):
        k = pd.DataFrame({'path_id':1,'track_id':7,'class_name':'car',
             'link':['a']*4+[np.nan]*4+['b']*3, 'travel':['in']*4+[np.nan]*4+['out']*3,
             'state':['corridor']*4+['junction']*4+['branch']*3,'source_frame':np.arange(11)*6})
        headings = {('a','in'):(np.array([1.,0.]),5), ('b','out'):(np.array([0.,1.]),3)}
        def check(g):
            g = g.copy()
            g['piece'] = sections(g,6)
            return movements(g,list(gate_runs(g)),headings)
        self.assertTrue(check(k).counted.iloc[0])
        self.assertTrue(check(k.iloc[1:]).counted.iloc[0])
        self.assertTrue(check(k.iloc[:-1]).empty)
        self.assertEqual(check(k.drop(index=6)).status.iloc[0], 'gap')
        self.assertFalse(check(k.drop(index=6)).counted.iloc[0])
        self.assertTrue(check(k.assign(state='corridor')).empty)
        headings['b','out'] = (np.array([0.,1.]),1)
        self.assertFalse(check(k).counted.iloc[0])

    def test_no_velocity_across_missing_sample(self):
        frames = np.delete(np.arange(17)*6,8)
        k = pd.DataFrame({'path_id':5,'source_frame':frames,'east':frames/FPS*2,'north':frames/FPS*3})
        k.loc[8:, 'east'] += 1000
        k['piece'] = sections(k,6)
        fitted,support = velocity(k,6)
        np.testing.assert_allclose(fitted[[3,4,5,6,7,11,12]],[[2,3]]*7)
        self.assertTrue(np.isnan(fitted[8:11]).all())
        self.assertEqual(support.tolist(),(['unavailable']*3+['centred']*2+['trailing']*3)*2)

    def test_sustained_same_lane_and_mobility(self):
        g = SimpleNamespace(width=3.5)
        k = pd.DataFrame({'piece':1,'envelope':'M','lane':'M','queue_type':True,
                          'speed_kmh':4.,'station_m':np.arange(40)*.21})
        k.loc[7,'lane']=''
        k.loc[14,'speed_kmh']=6.
        k.loc[20:, 'piece']=2
        slow = slow_vehicles(k,{'M':g},6)
        self.assertEqual(slow[slow].index.tolist(),[5,6,13,*range(25,40)])
        self.assertFalse(slow_vehicles(k.assign(station_m=8),{'M':g},6).any())
        self.assertFalse(slow_vehicles(k.assign(queue_type=False),{'M':g},6).any())

    def test_no_bridging(self):
        def sizes(points):
            rows = [SimpleNamespace(station_m=abs(x), slow=x>=0) for x in points]
            return [len(g) for g in consecutive_groups(rows)]
        self.assertEqual(sizes([0,5,11]), [3])
        self.assertEqual(sizes([0,-4,8]), [])
        self.assertEqual(sizes([0,5,16,20]), [2,2])
        self.assertEqual(sizes([0,1,2]), [])


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = pd.read_csv(out/'positions.csv')
        cls.groups = pd.read_csv(out/'queues.csv').query("model == 'road'")
        cls.events = pd.read_csv(out/'movements.csv')
        cls.network = json.loads((out/'network.geojson').read_text())['features']

    def test_observations(self):
        k = self.k
        points = json.loads((out/'positions.geojson').read_text())['features']
        identity = ['source_frame','track_id']
        self.assertEqual(len(k), len(points))
        raw = pd.read_csv(src/'tracks.csv').set_index(identity)
        indexed = k.set_index(identity)
        self.assertTrue(indexed.index.is_unique)
        self.assertTrue(indexed.index.sort_values().equals(raw.index.sort_values()))
        self.assertEqual([(p['properties']['source_frame'],p['properties']['track_id']) for p in points],
                         indexed.index.tolist())
        xy = en([p['geometry']['coordinates'] for p in points])
        ref = transform(np.linalg.inv(T), xy)
        mats = stabilization()
        differences = []
        for frame,g in k.groupby('source_frame'):
            dst = raw.loc[indexed.index[g.index],['center_x','center_y']].to_numpy()
            inv = np.linalg.inv(mats[frame])
            differences.extend(np.linalg.norm(transform(inv,ref[g.index])-dst,axis=1))
        print('Max raw centre difference (px)',max(differences))
        self.assertLess(max(differences),.1)
        self.assertFalse(k.duplicated(identity).any())
        self.assertTrue(k.groupby('piece').source_frame.diff().dropna().eq(6).all())
        self.assertTrue(k[k.lane.notna()].state.eq('corridor').all())

    def test_lane_regions_and_counts(self):
        k = self.k
        lanes = pd.read_csv(out/'lanes.csv').query("model == 'road'")
        for feat in self.network:
            meta = feat['properties']
            if feat['geometry']['type'] != 'Polygon':
                continue
            ring = en(feat['geometry']['coordinates'][0]).astype('float32')
            np.testing.assert_array_equal(ring[0],ring[-1])
            self.assertGreater(cv2.contourArea(ring, oriented=True),0)
            if meta['role'] == 'lane':
                active = k[k.lane.eq(meta['lane'])]
                self.assertEqual(len(active),meta['samples'])
                self.assertTrue(active.link.eq(meta['link']).all())
                for p in en(active[['lon','lat']]):
                    self.assertGreater(cv2.pointPolygonTest(ring,tuple(p),True),0)
                g = active.groupby('source_frame')
                obs = lanes[lanes.lane.eq(meta['lane'])].set_index('source_frame')
                np.testing.assert_array_equal(obs.centres, g.size().reindex(obs.index,fill_value=0))
                np.testing.assert_allclose(obs.median_kmh, g.speed_kmh.median().reindex(obs.index),atol=.00001,equal_nan=True)

    def test_groups(self):
        k = self.k
        expected = set()
        arcs = [f for f in self.network if f['properties']['role']=='slow group']
        self.assertEqual(len(arcs),len(self.groups))
        for feat,r in zip(arcs,self.groups.itertuples()):
            g = feat['properties']
            self.assertEqual((r.source_frame,r.lane,r.ids), (g['source_frame'],g['lane'],g['ids']))
            ids = [int(s) for s in r.ids.split()]
            expected.update((r.source_frame,t) for t in ids)
            members = k[k.source_frame.eq(r.source_frame)&k.track_id.isin(ids)].sort_values('station_m')
            self.assertEqual(ids,members.track_id.tolist())
            self.assertTrue(members.slow.all() and members.lane.eq(r.lane).all())
            self.assertTrue(members.station_m.diff().dropna().between(2.5,10).all())
            self.assertAlmostEqual(r.span_m, members.station_m.max()-members.station_m.min(),places=5)
            self.assertLess(abs(distance(en(feat['geometry']['coordinates']))[-1]-r.span_m),.003)
        self.assertEqual(expected,set(zip(k[k.queue_member].source_frame,k[k.queue_member].track_id)))
        audit = pd.read_csv(out/'image-checks.csv').query("model == 'road'")
        self.assertEqual(expected,set(zip(audit.source_frame,audit.track_id)))
        self.assertTrue(audit.flow_steps.le(audit.required).all())
        self.assertFalse(audit[audit.flow_steps.lt(audit.required)].optical_kmh.notna().any())

    def test_edge_support(self):
        expanded = pd.read_csv(out/'outlines.csv').query("model == 'road'")
        valid = expanded[expanded.status.eq('estimated')]
        self.assertTrue(expanded[expanded.status.ne('estimated')].visible_span_m.isna().all())
        items = json.loads((out/'visible-extents.geojson').read_text())['features']
        self.assertEqual(len(items),len(valid))
        for f,r in zip(items,valid.itertuples()):
            p = f['properties']
            self.assertEqual((r.source_frame,r.ids),(p['source_frame'],p['ids']))
            self.assertGreater(r.visible_span_m,r.centres_m)
            self.assertAlmostEqual(r.front_m-r.rear_m,r.visible_span_m,places=5)
            self.assertLess(abs(distance(en(f['geometry']['coordinates']))[-1]-r.visible_span_m),.003)
        earlier = pd.read_csv(out/'ends-earlier.csv')
        self.assertFalse(earlier[earlier.measured_m.isna()].paired_m.notna().any())

    def test_ending_window(self):
        samples = self.k
        extras = samples[samples.speed_basis.eq('trailing')]
        self.assertTrue(len(extras)>0)
        for r in extras.itertuples():
            g = samples[samples.piece.eq(r.piece)]
            w = g[g.source_frame.le(r.source_frame)].tail(6)
            self.assertEqual(len(w),6)
            self.assertEqual(w.source_frame.iloc[-1]-w.source_frame.iloc[0],30)
            self.assertLess(g.source_frame.max()-r.source_frame,18)
        self.assertTrue(samples.speed_kmh.isna().equals(samples.speed_basis.eq('unavailable')))
        controls = pd.read_csv(out/'trailing-audit.csv')
        self.assertTrue(controls.optical_kmh.notna().all())
        self.assertTrue((controls.fitted_kmh.le(5)==controls.optical_kmh.le(5)).all())
        self.assertTrue(controls.optical_kmh.gt(5).any())

    def test_counted_events(self):
        k = self.k
        keys = ['path_id','entry_frame','exit_frame']
        records = self.events[self.events.counted]
        obs = records[records.model.eq('road')]
        self.assertTrue(obs.status.eq('continuous').all())
        self.assertFalse(obs.duplicated(keys).any())
        for _, cohort in records.groupby('model'):
            self.assertEqual(obs[keys+['movement']].values.tolist(), cohort[keys+['movement']].values.tolist())
        traced = {f['properties']['path']: f for f in self.network if f['properties']['role']=='crossing'
                  and f['properties']['counted']}
        self.assertEqual(len(obs),len(traced))
        for e in obs.itertuples():
            p = k[k.path_id.eq(e.path_id) & k.source_frame.between(e.first_frame,e.last_frame)]
            self.assertEqual(p.piece.nunique(),1)
            self.assertTrue(p.link.iloc[:3].eq(e.origin).all() and p.link.iloc[-3:].eq(e.destination).all())
            self.assertTrue(p.state.eq('junction').any())
            self.assertTrue(p.movement.eq(e.movement).all())
            np.testing.assert_allclose(traced[e.path_id]['geometry']['coordinates'],p[['lon','lat']],atol=1.e-8,rtol=0)
        self.assertEqual(sum(f['properties']['count'] for f in self.network if f['properties']['role']=='desire line'),len(obs))

    def test_movies(self):
        for name, n, width,height,step in [('l4-replay',150,1600,980,6),('l4-heights',44,1600,1144,6),
                                           ('visible-span',84,1280,760,2)]:
            cap = cv2.VideoCapture(str(out/f'{name}.mp4'))
            count = 0
            try:
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), FPS/step,places=4)
                while True:
                    ok,image = cap.read()
                    if not ok:
                        break
                    self.assertEqual(image.shape,(height,width,3))
                    self.assertGreater(image.std(),12)
                    if count:
                        self.assertGreater(cv2.absdiff(image,prev).mean(),.1)
                    prev = image
                    count += 1
            finally:
                cap.release()
            self.assertEqual(count,n)


if __name__ == '__main__':
    unittest.main(verbosity=2)
