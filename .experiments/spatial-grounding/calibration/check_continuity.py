"""Offline integrity tests against the retained measurements, not model reruns."""
import json
import unittest

from continuity_source import cv2, np, pd, out, clips, primary, stride
from continuity_score import check, control, qualified
from continuity_cases import crosswalk
from continuity_boxes import assign_pieces
from continuity_result import trial as current
from continuity_views import inverse
from continuity_traffic import trial as linked
from continuity_reviewed import trial as reviewed
from continuity_links import exclusive
from continuity_long import relabel
from approach_views import en, S, transform, FPS
from junction_compare import matches
from east_approach import section, INBOUND

KEY = ['track_id','source_frame']


def csv(path):
    return pd.read_csv(path,low_memory=False)


def inputs(root,c):
    return csv(root/f'input-{c.name}.csv')


def layer(folder,name):
    return json.loads((folder/f'{name}.geojson').read_text())['features']


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clips = list(clips())
        cls.main = next(c for c in cls.clips if c.name==primary)

    def test_refuse_clashes_and_cycles(self):
        candidates = pd.DataFrame(dict(a=[1,2,4,4,6],b=[3,3,5,7,8]))
        self.assertEqual(exclusive(candidates).a.tolist(),[6])
        q = pd.DataFrame(dict(track_id=[1,2],source_frame=[5,5]))
        with self.assertRaises(ValueError):
            relabel(q,pd.DataFrame(dict(a=[1],b=[2])))
        with self.assertRaises(ValueError):
            relabel(q,pd.DataFrame(dict(a=[1,2],b=[2,1])))

    def test_actual_tracker_observations_survive_by_source_key(self):
        for c in self.clips:
            t = inputs(current,c)
            self.assertEqual(sorted(t.source_frame.unique()),c.frames)
            self.assertTrue(t['clip'].eq(c.name).all())
            self.assertTrue(t.source.isin(['tracker','detector']).all())
            self.assertFalse(t.duplicated(KEY).any())
            self.assertTrue(t.piece.eq(assign_pieces(t).piece).all())
            observed = t[t.source=='tracker']
            ref = control(c,'boxes').set_index(KEY)
            idx = pd.MultiIndex.from_arrays([observed.observed_id.astype(int),observed.source_frame])
            self.assertTrue(idx.is_unique)
            expected = ref.loc[idx]
            np.testing.assert_allclose(observed[['x','y']],expected[['x','y']],atol=1e-7,rtol=0)
            np.testing.assert_array_equal(observed.original_piece,expected.piece)
            np.testing.assert_array_equal(observed.class_name,expected.class_name)
            self.assertTrue(t.loc[t.source=='detector',['observed_id','original_piece']].isna().all().all())

    def test_detector_evidence(self):
        frames = {c.name:c for c in self.clips}
        fresh = pd.concat([inputs(current,c).query("source=='detector'") for c in self.clips])
        proof = csv(out/'measured'/'provenance.csv')
        proof = proof[proof['pass']].rename(columns={'detected':'box'})
        proof = pd.concat([proof,csv(current/'provenance.csv')],ignore_index=True)
        keys = ['clip','stage','case','source_frame']
        paired = fresh.merge(proof[keys+['box','view']],on=keys,validate='one_to_one')
        self.assertEqual(len(paired),len(fresh))
        self.assertEqual(len(paired),len(proof))
        for stage,q in paired.groupby('stage'):
            if stage=='views':
                pred = csv(out/'views/detections.csv')
                images = csv(out/'views/crops.csv')
                on = ['case','source_frame','view']
                chosen = q.merge(pred,on=on+['box'],validate='one_to_one').merge(
                    images,on=on,validate='one_to_one')
                self.assertEqual(len(chosen),len(q))
                for z in chosen.itertuples():
                    p = (inverse([[z.u,z.v]],int(z.view))+.5)/2-.5+[z.left,z.top]
                    expected = transform(frames[z.clip].matrix(z.source_frame),p)[0]
                    np.testing.assert_allclose([z.x_x,z.y_x,z.confidence],[*expected,z.score],rtol=0,atol=1e-4)
                    self.assertEqual(z.detector_class,z.name)
                continue
            if stage=='series':
                for z in q.itertuples():
                    c = frames[z.clip]
                    a = c.boxes(z.source_frame)[int(z.box)]
                    xy = transform(c.matrix(z.source_frame),np.array([(a[:2]+a[2:4])/2]))[0]
                    np.testing.assert_allclose([*xy,a[4]],[z.x,z.y,z.confidence],atol=1e-6,rtol=0)
                    self.assertGreaterEqual(z.confidence,.15)
                continue
            p = csv(out/stage/'proposals.csv')
            q = q.copy()
            q['size'] = q.crop.astype(float).astype(int)
            join = ['case','source_frame','size','box']
            r = q.merge(p.rename(columns={'index':'box'}),on=join,validate='one_to_one')
            self.assertEqual(len(r),len(q))
            np.testing.assert_allclose(r[['x_x','y_x','confidence']],r[['x_y','y_y','score']],atol=1e-6,rtol=0)
            self.assertTrue(r.detector_class.eq(r.name).all() and r.confidence.ge(.35).all())
            self.assertTrue(r.source_delta.le(12).all())

    def test_quarter_turns_and_held_positions(self):
        im = np.arange(81).reshape(9,9)
        for k in range(4):
            y,x = np.where(np.rot90(im,k)==im[2,7])
            np.testing.assert_array_equal(inverse(np.column_stack([x,y]),k,9),[[7,2]])
        q = csv(out/'views/decisions.csv')
        vote = q[q['mode']=='vote']
        self.assertFalse(vote.loc[vote.trial.eq('swapped'),'accepted'].any())
        table = csv(out/'views/quality.csv')
        accepted = table[table.retain]
        self.assertTrue((accepted.votes.ge(2)&accepted.distance.le(6)&accepted.score.ge(.35)).all())
        self.assertTrue(accepted[accepted['sample']=='hidden'].error.le(6).all())
        new = inputs(current,self.main)
        prev = inputs(linked,self.main)
        base = new[~new.stage.eq('views')].sort_values(KEY).reset_index(drop=True)
        cols = KEY+['source','observed_id','x','y']
        pd.testing.assert_frame_equal(base[cols],prev[cols],check_dtype=False,atol=1e-7,rtol=0)
        self.assertEqual(len(new)-len(prev),accepted['sample'].eq('gap').sum())
        self.assertTrue(csv(out/'views/visibility.csv').strong.eq(False).all())

    def test_physical_separation_of_added_points(self):
        for c in self.clips:
            t = inputs(current,c)
            for p in t[t.source.eq('detector')].itertuples():
                others = t[t.source_frame.eq(p.source_frame)&t.track_id.ne(p.track_id)]
                self.assertFalse(np.hypot(others.x-p.x,others.y-p.y).le(24).any())

    def test_suppression_requires_a_live_alternative(self):
        suppressed = csv(reviewed/'alternates.csv')
        for c in self.clips:
            original = inputs(out/'measured',c).set_index(KEY)
            actual = inputs(reviewed,c).set_index(KEY)
            decisions = suppressed[suppressed['clip']==c.name].set_index(KEY)
            self.assertEqual(set(original.index)-set(actual.index),set(decisions.index))
            kept = zip(decisions.keep,decisions.index.get_level_values('source_frame'))
            self.assertTrue(set(kept)<=set(actual.index))
            np.testing.assert_allclose(original.loc[actual.index,['x','y']],actual[['x','y']],atol=1e-7,rtol=0)
        self.assertEqual(len(suppressed),csv(reviewed/'footprints.csv').shared.sum())

    def test_negative_controls_include_failed_methods(self):
        rider = csv(out/'challenge'/'decisions.csv')
        swaps = rider[rider.kind=='swap']
        self.assertGreater(swaps.motion.sum(),0)
        self.assertFalse(swaps.guarded.any())
        stops = csv(out/'stops'/'links.csv')
        self.assertTrue(((stops.kind=='other')&(stops.status=='supported')).any())
        arrive = csv(out/'arrival'/'decisions.csv')
        self.assertFalse(arrive.loc[arrive.kind=='other','accepted'].any())
        failed = csv(out/'dwell'/'decisions.csv')
        self.assertTrue(failed.loc[failed.kind.eq('swap'),'verified'].any())
        self.assertFalse(failed.selected.any())
        dep = csv(out/'departure'/'decisions.csv')
        self.assertTrue(dep[dep.kind.eq('hidden')].linked.any())
        alt = dep[dep.kind.isin(['swap','moving rival'])]
        self.assertTrue((alt.separation.le(16)&alt.arrived&alt.departed).any())
        self.assertFalse(alt[['linked','series','selected']].any().any())
        paired = pd.concat([csv(out/'neighbours'/f'{i}.csv') for i in ['tests','pack-check']])
        self.assertTrue(paired.loc[paired.kind.eq('same'),'corroborated'].any())
        self.assertFalse(paired.loc[paired.kind.isin(['rival','swap']),'corroborated'].any())
        for stage in ['gaps','bridge','reobserve']:
            q = csv(out/stage/'retile-12-decisions.csv')
            self.assertTrue(q.loc[q['sample'].eq('hidden'),'pass'].any())
            self.assertFalse(q.loc[q.trial=='swapped','pass'].any())

    def test_no_position_inferred_from_link(self):
        for r in csv(current/'links.csv').itertuples():
            clip = next(c for c in self.clips if c.name==r.clip)
            old,new = inputs(reviewed,clip),inputs(current,clip)
            self.assertEqual(old[old.track_id==r.a].source_frame.max(),r.end)
            self.assertEqual(old[old.track_id==r.b].source_frame.min(),r.start)
            path = new[new.track_id.eq(r.a)]
            middle = path[path.source_frame.between(r.end,r.start,inclusive='neither')]
            self.assertTrue(middle.source.eq('detector').all())
            if len(middle)<(r.start-r.end)//stride-1:
                endpoints = path[path.source_frame.isin([r.end,r.start])]
                self.assertEqual(endpoints.piece.nunique(),2)

    def test_unchanged_junction_geometry(self):
        base,now = [],[]
        for c in self.clips:
            base.extend(qualified(c,c.original()))
            now.extend(qualified(c,inputs(current,c)))
        states = list(matches(base,now))
        self.assertEqual(len(base),151)
        self.assertEqual(len(now),len(csv(current/'movements.csv')))
        self.assertEqual([s for _,_,s,_ in states].count('same'),len(base))
        for p,q,s,m in states:
            if p is not None:
                self.assertEqual(q.name,p.name)
                self.assertEqual(s,'same')
                self.assertLess(m['maximum'],1e-6)
                np.testing.assert_array_equal(p.path.source_frame,q.path.source_frame)
            else:
                self.assertEqual(s,'new')

    def test_marks_and_actual_upline(self):
        cols = ['clip','tol','case','index','frame','seed','actual','status','continuous']
        for root in [reviewed,linked,current]:
            table = pd.DataFrame([v for c in self.clips for v in check(c,inputs(root,c),root.name)])
            table['case'] = table['case'].astype(str)
            stored = csv(root/'landmarks.csv')
            pd.testing.assert_frame_equal(stored[cols],table[cols],check_dtype=False)
            ids = crosswalk(self.main.original(),inputs(root,self.main),csv(root/'entries.csv'))
            pd.testing.assert_frame_equal(ids,csv(root/'crosswalk.csv'),check_dtype=False,atol=1e-6,rtol=0)
            self.assertEqual(len(ids),47)
            self.assertEqual(ids.track_id_new.nunique(),46)
            self.assertTrue(csv(root/'shared-ids.csv').empty)
            match = dict(zip(ids.track_id_old,ids.track_id_new))
            s = table[(table.tol==12)&(table['clip']==primary)]
            self.assertEqual(s['case'].nunique(),14)
            self.assertEqual(s.status.isin(['same','different','missing']).sum(),39)
            self.assertTrue(s['case'].astype(int).map(match).eq(s.seed).all())


class Geography(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = next(clips('main'))
        cls.folder = current/'map'
        cls.k = csv(cls.folder/'positions.csv')

    def test_position_clock_and_world(self):
        t = inputs(current,self.c)
        p = self.k
        self.assertEqual(len(p),len(t))
        pd.testing.assert_frame_equal(p[KEY+['piece']],t[KEY+['piece']])
        np.testing.assert_allclose(p[['x','y']],t[['x','y']],atol=1e-7,rtol=0)
        np.testing.assert_allclose(p.time_s,p.source_frame/FPS,atol=1e-8,rtol=0)
        # Output WGS84 coordinate precision, not ground accuracy.
        np.testing.assert_allclose(transform(S,en(p[['lon','lat']].values)),p[['x','y']],atol=.02,rtol=0)
        q = p[p.surveyed&p.link.eq(INBOUND)]
        bounds = section(INBOUND).x
        left = q[q.x.lt((bounds.min()+bounds.max())/2)]
        self.assertEqual(sorted(left.source_frame.unique()),self.c.frames)
        self.assertTrue(left.direction.eq('E').all())
        self.assertFalse(p.loc[p.state.ne('corridor'),'measured_lane'].notna().any())
        self.assertTrue(p.loc[p.measured_lane.notna(),'link'].eq(INBOUND).all())

    def test_map_coordinates_cover_every_assigned_sample_once(self):
        k = self.k
        by_key = k.set_index(['piece','source_frame'])
        for name,mask in [('links',k.surveyed),('traces',k.shown),('entries',k.outcome.notna()),
                          ('movements',k.movement.notna())]:
            keys,coords,ids,metadata = [],[],[],[]
            for feature in layer(self.folder,name):
                p = feature['properties']
                g = feature['geometry']
                times = list(range(p['first'],p['last']+1,stride))
                self.assertEqual(p['stride'],stride)
                self.assertEqual(len(times),p['samples'])
                self.assertEqual(g['type'],'Point' if len(times)==1 else 'LineString')
                xy = np.atleast_2d(g['coordinates'])
                self.assertEqual(len(xy),len(times))
                keys.extend((p['piece'],f) for f in times)
                coords.extend(xy)
                ids.extend([p['track_id']]*len(times))
                if name=='links':
                    metadata.extend([(p['link'],p['direction'],p['painted_lane'] or '')]*len(times))
            self.assertEqual(len(keys),len(set(keys)))
            self.assertEqual(set(keys),set(zip(k.loc[mask,'piece'],k.loc[mask,'source_frame'])))
            actual = by_key.loc[keys]
            np.testing.assert_array_equal(actual.track_id,ids)
            np.testing.assert_allclose(actual[['lon','lat']],coords,rtol=0,atol=1e-8)
            if name=='links':
                np.testing.assert_array_equal(actual[['link','direction','measured_lane']].fillna(''),metadata)

    def test_queues_on_measured_lanes_only(self):
        k = self.k
        usable = k[k.basis.eq('paint')&k.measured_lane.notna()]
        metrics = csv(self.folder/'lanes.csv').set_index(['source_frame','lane'])
        self.assertEqual(len(metrics),len(self.c.frames)*2)
        g = usable.groupby(['source_frame','measured_lane'])
        np.testing.assert_array_equal(g.size().reindex(metrics.index,fill_value=0),metrics.centres)
        np.testing.assert_array_equal(g.slow.sum().reindex(metrics.index,fill_value=0),metrics.slow)
        groups = csv(self.folder/'groups.csv')
        members = set()
        for f,z in zip(layer(self.folder,'queues'),groups.itertuples(),strict=True):
            p = f['properties']
            self.assertEqual((p['lane'],p['source_frame']),(z.lane,z.source_frame))
            self.assertEqual(p['ids'],[int(i) for i in z.ids.split()])
            coords = en(f['geometry']['coordinates'])
            length = np.linalg.norm(np.diff(coords,axis=0),axis=1).sum()
            self.assertAlmostEqual(length,z.head_m-z.tail_m,delta=.01)
            for tag in p['ids']:
                key = (z.source_frame,z.lane,tag)
                self.assertNotIn(key,members)
                members.add(key)
        queued = k[k.queue]
        self.assertTrue(queued.slow.all() and queued.queue_type.all() and queued.basis.eq('paint').all())
        self.assertEqual(members,set(zip(queued.source_frame,queued.measured_lane,queued.track_id)))


class SlowTraffic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = current/'bodies'
        cls.t = csv(cls.folder/'measurements.csv')
        cls.groups = csv(cls.folder/'checked.csv')
        cls.lanes = csv(current/'map'/'lanes.csv')

    def test_lane_metrics_and_unsupported_speeds(self):
        t = self.t
        self.assertFalse(t.duplicated(KEY).any())
        self.assertTrue(t.speed_kmh.isna().eq(t.speed_basis.eq('unavailable')).all())
        self.assertTrue(t.flow_kmh.notna().eq(t.flow_steps.eq(5)).all())
        metrics = self.lanes.set_index(['source_frame','lane'])
        observed = t.dropna(subset=['lane']).groupby(['source_frame','lane']).speed_kmh
        np.testing.assert_allclose(observed.median().reindex(metrics.index),metrics.model_median_kmh)
        np.testing.assert_array_equal(observed.count().reindex(metrics.index,fill_value=0),metrics.measured)
        times = layer(self.folder,'lane-times')
        self.assertEqual(len(times),len(metrics))
        for item,z in zip(times,self.lanes.itertuples(),strict=True):
            p = item['properties']
            self.assertEqual((p['source_frame'],p['lane'],p['centres']),(z.source_frame,z.lane,z.centres))
            self.assertAlmostEqual(p['time_s'],z.source_frame/FPS)
            self.assertEqual(p['median_kmh'] is None,z.measured==0)
            self.assertEqual(p['longest_visible_m'] is None,p['supported_groups']==0)

    def test_envelopes_have_two_visible_ends_on_real_lane_arcs(self):
        from road_metrics import subsection
        axes = {f['properties']['lane']:en(f['geometry']['coordinates'])
                for f in layer(self.folder,'lane-times')[:self.lanes.lane.nunique()]}
        q = self.groups
        self.assertTrue(q.loc[~q.supported,['tail_m','head_m','visible_m']].isna().all().all())
        groups = csv(current/'map'/'groups.csv')
        cols = ['source_frame','lane','ids']
        pd.testing.assert_frame_equal(groups[cols],q[cols])
        np.testing.assert_allclose(q.centre_m,groups.model_centre_span_m)
        paired = q[q.supported]
        self.assertTrue(paired.visible_m.gt(paired.centre_m).all())
        self.assertTrue(paired.motion_support.eq(paired.vehicles).all())
        members = csv(self.folder/'members.csv').set_index(['source_frame','track_id'])
        for item,z in zip(layer(self.folder,'checked'),paired.itertuples(),strict=True):
            p = item['properties']
            self.assertEqual((p['lane'],p['source_frame']),(z.lane,z.source_frame))
            self.assertEqual(p['ids'],list(map(int,z.ids.split())))
            self.assertTrue(members.loc[[(z.source_frame,i) for i in p['ids']]].support.isin(
                            ['centre','distributed']).all())
            xy = en(item['geometry']['coordinates'])
            np.testing.assert_allclose(xy,subsection(axes[z.lane],z.tail_m,z.head_m),atol=.005,rtol=0)
            self.assertAlmostEqual(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum(),z.visible_m,delta=.005)

    def test_whole_body_guard_never_overrides_a_faster_measurement(self):
        from continuity_support import checks
        t = checks()
        self.assertFalse((t.guard & t.central.gt(5)).any())
        self.assertGreater((t.central.gt(5)&t.both.notna()).sum(),1000)
        members = csv(self.folder/'members.csv')
        keys = set(map(tuple,members[KEY].values))
        self.assertEqual(keys,set(map(tuple,self.t.loc[self.t.queue,KEY].values)))
        extra = members[members.support.eq('distributed')]
        self.assertGreater(len(extra),0)
        d = t.loc[list(zip(extra.source_frame,extra.track_id))]
        self.assertTrue(d.central.isna().all())
        self.assertTrue(d.rear_n.ge(4).all() and d.front_n.ge(4).all())
        self.assertTrue(d.end_error.le(2).all() and d.centre_error.le(12).all())
        self.assertTrue(d.both.le(4).all())
        self.assertFalse(extra.max_alternate_kmh.gt(5).any())

    def test_end_marks_are_later_and_not_used_as_replacements(self):
        from approach_views import REPLAY
        q = csv(self.folder/'audit.csv')
        self.assertGreater(q.source_frame.min(),csv(REPLAY).source_frame.max())
        self.assertTrue(q.mark_px.isna().any())
        self.assertTrue((q.mark_px.notna() & q.paired_px.isna()).any())
        clear = q.dropna(subset=['mark_px','paired_px'])
        self.assertGreater(len(clear),len(q)*.75)
        paired = (clear.paired_px-clear.mark_px).abs()
        self.assertLess(paired.median(),(clear.box_px-clear.mark_px).abs().median())


class Footage(unittest.TestCase):
    def test_every_video_frame(self):
        chapters = csv(current/'chapters.csv')
        self.assertEqual(len(chapters),14)
        np.testing.assert_array_equal(chapters.offset,chapters.samples.cumsum()-chapters.samples)
        np.testing.assert_allclose(chapters.start_s,chapters.offset*stride/FPS)
        stops = csv(current/'stops.csv')
        np.testing.assert_array_equal(stops.offset,stops.samples.cumsum()-stops.samples)
        self.assertEqual(stops.reason.eq('unresolved').sum(),1)
        self.assertEqual(len(stops),len(csv(current/'links.csv'))+2)
        for path,n,wh in [(current/'cases.mp4',chapters.samples.sum(),(1504,820)),
                          (current/'stops.mp4',stops.samples.sum(),(1504,846)),
                          (current/'road.mp4',len(next(clips('main')).frames),(1600,1000)),
                          (current/'queues.mp4',len(next(clips('main')).frames),(1600,900)),
                          (current/'rider.mp4',261,(1504,820))]:
            cap = cv2.VideoCapture(str(path))
            try:
                self.assertTrue(cap.isOpened(),str(path))
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),FPS/stride,places=4)
                for i in range(n):
                    ok,im = cap.read()
                    self.assertTrue(ok,(path,i))
                    self.assertEqual(im.shape[:2],wh[::-1])
                    self.assertGreater(im[::20,::20].std(),18)
                self.assertFalse(cap.read()[0])
            finally:
                cap.release()


if __name__=='__main__':
    unittest.main()
