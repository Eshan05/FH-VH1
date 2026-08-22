"""Read-only replay checks on the retained Baner Road source window."""
import unittest
from collections import Counter
from playback import Road, stride, src, dest, positions, sub, transform, cv2, np, pd, matrices
from playback_checks import select
from playback_roofs import review
from playback_queues import LaneFilm
from playback_cases import cases, Chapter
from east_approach import INBOUND
from road_metrics import along


class PositionEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = positions()
        cls.anchors = pd.read_csv(dest/'anchor-arc.csv')
        cls.road = Road(cls.anchors)
        cls.frames = cls.road.old.c.frames

    def test_native_camera(self):
        stamps = sorted(matrices())  # Includes projection equality at every old timestamp.
        self.assertEqual(stamps,list(range(stamps[0],stamps[-1]+1)))
        self.assertEqual(list(self.frames),stamps[::stride])
        self.assertEqual(len(self.frames),347)
        self.assertEqual(len(stamps),2081)

    def test_original_centres_and_counts(self):
        exact = Road()
        for key,obj,view in [('left','top','close'),('entry','mid','whole'),('map','bottom','geo')]:
            data = select(self.k,key)
            live = data[data.current]
            for film in [exact,self.road]:
                self.assertEqual(getattr(film,obj).counts,live.groupby('source_frame').size().to_dict())
            rows = [(i,f,p,*xy) for f in self.frames for i,p,xy,*_ in getattr(exact,obj).heads(f,0)]
            observed = pd.DataFrame(rows,columns=['track_id','source_frame','piece','u','v'])
            self.assertEqual(len(observed),len(data))
            merged = data.merge(observed,on=['track_id','source_frame','piece'],validate='one_to_one')
            self.assertEqual(len(merged),len(data))
            np.testing.assert_allclose(merged[['u','v']],transform(getattr(exact.old,view),merged[['x','y']].values),atol=1.e-8)

    def test_only_bracketed_context(self):
        k = self.k
        for panel,original in [('map',k.surveyed|k.movement.notna()),('left',k.surveyed&k.link.eq(INBOUND)),
                               ('entry',k.outcome.notna()),('queue',k.link.eq(INBOUND))]:
            measured = k[original]
            bounds = measured.groupby('piece').source_frame.agg(['min','max'])
            expected = k.join(bounds,on='piece')
            wanted = expected[expected.source_frame.between(expected['min'],expected['max'])]
            shown = select(k,panel)
            self.assertEqual(set(wanted.index),set(shown.index))
            self.assertEqual(set(shown[shown.current].index),set(measured.index))

    def test_no_line_joins_or_invented_heads(self):
        for obj in [self.road.top,self.road.mid,self.road.bottom]:
            before = {}
            for f in self.frames:
                now = {i:(piece,xy) for i,piece,xy,*_ in obj.heads(f,0)}
                expected = Counter()
                for i,(piece,xy) in now.items():
                    if i in before and piece==before[i][0]:
                        expected[sub([before[i][1],xy]).tobytes()] += 1
                edges = Counter(edge.tobytes() for batch in obj.history.get(f,{}).values() for edge in batch)
                self.assertEqual(expected,edges)
                for dt in (1,stride-1):
                    self.assertEqual(set(now),{i for i,*_ in obj.heads(f,dt)})
                before = now
        # The blue marker next to the sign belongs to a different track.
        active = {f:{r[0] for r in self.road.mid.heads(f,0)} for f in self.frames}
        self.assertIn(302,active[11570])
        self.assertIn(302,active[11630])
        self.assertTrue(all(302 not in active[f] for f in range(11576,11630,stride)))
        self.assertTrue(all(10368 not in active[f] for f in self.frames if f>11780))

    def test_body_anchor_independent_evidence(self):
        _,approved = review()
        a = self.anchors
        change = a[a.handoff]
        events = list(zip(change.frame,change.previous,change.tag))
        self.assertEqual(events,approved)
        flow = pd.read_csv(dest/'body-masked.csv').set_index('frame')
        self.assertEqual(len(change),35)
        self.assertTrue(flow.loc[change.frame].accepted.all())
        joined = self.k.merge(a,left_on=['source_frame','track_id','piece'],right_on=['frame','tag','piece'],
                            validate='one_to_one')
        self.assertEqual(len(joined),len(a))
        self.assertFalse(joined.outcome.notna().any() or joined.movement.notna().any())
        pins = joined[joined.queue]
        np.testing.assert_allclose(pins[['x_x','y_x']],pins[['ax','ay']],atol=1.e-8)
        self.assertFalse(self.road.mid.transfer)
        prev = a.set_index('frame')[['ax','ay']].diff().loc[change.frame]
        np.testing.assert_allclose(prev,flow.loc[change.frame,['dx','dy']],atol=1.e-6)

    def test_matched_marks(self):
        m = pd.read_csv(dest/'midpoints.csv').dropna(subset=['hold','move'])
        self.assertEqual(len(m),16)
        self.assertGreater((m.hold>m.move).sum(),len(m)/2)
        self.assertLess(m.move.median(),m.hold.median())
        data = pd.read_csv(dest/'anchor-checks.csv')
        for _,q in data.groupby('group'):
            raw = q[q.method.eq('measured')]
            body = q[q.method.eq('minimax')]
            for m in ['offset','step_error']:
                self.assertLess(body[m].abs().mean(),raw[m].abs().mean())
                self.assertLess(body[m].abs().max(),raw[m].abs().max())


class OtherFilms(unittest.TestCase):
    def test_visible_spans(self):
        display = LaneFilm()
        table = display.base.status
        self.assertEqual((len(table),table.supported.sum()),(247,178))
        for f in display.base.data.clip.frames:
            q = table[table.source_frame.eq(f)&table.supported]
            names = {}
            for z in q.itertuples():
                tags = list(map(int,z.ids.split()))
                pts = along(display.base.data.lanes[z.lane],[z.tail_m,z.head_m])
                for j,xy in enumerate(transform(display.base.world,pts)):
                    names[z.lane,j,tags[0 if j==0 else -1]] = xy
            for dt in (0,1,stride-1):
                tips = {key[:3]:v[2:4] for key,v,_ in display.tips(f,dt)}
                self.assertEqual(set(tips),set(names))
                if not dt:
                    for key,xy in names.items():
                        np.testing.assert_allclose(tips[key],xy,atol=1.e-8)
            for tag,_,pt,_,_,_ in display.heads.heads(f,0):
                if (f,tag) in display.gold:
                    orig = display.base.data.by_frame[f]
                    ref = orig[orig.track_id.eq(tag)][['x','y']].values
                    np.testing.assert_allclose(pt,transform(display.base.map,ref)[0],atol=1.e-8)
        outer = table[table.lane.eq('outer')&table.vehicles.eq(9)]
        self.assertEqual(outer[outer.supported].source_frame.tolist(),[11942,11954])

    def test_cases_have_the_same_samples(self):
        _,_,study = cases(src)
        schedule = pd.read_csv(src/'chapters.csv')
        self.assertEqual(len(study),len(schedule))
        for scene,chapter in zip(study,schedule.itertuples(),strict=True):
            show = Chapter(scene,len(study))
            self.assertEqual(show.frames,list(range(chapter.first,chapter.last+1,stride)))
            for (_,cue,_),df in zip(show.focus,scene[-2:],strict=True):
                present = set(df.source_frame)
                for f in show.frames:
                    if f not in present:
                        self.assertTrue(all(cue.current(f,dt) is None for dt in range(stride)))
                    else:
                        point = df[df.source_frame.eq(f)][['x','y']].values[0]
                        np.testing.assert_allclose(cue.current(f,0)[0],point)
                        if f+stride not in present:
                            np.testing.assert_allclose(cue.current(f,stride-1)[0],point)


if __name__=='__main__':
    cv2.setNumThreads(2)
    unittest.main()
