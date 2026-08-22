"""Offline checks for the eastbound evidence. Never invokes inference."""
import json
import unittest

import cv2
import numpy as np
import pandas as pd

from east_approach import INBOUND, OUTBOUND, base, dest, junction, section, stride
from east_replay import run, schedule
from east_span import bracket
from east_evidence import supported


class OldWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = pd.read_csv(dest/'observations.csv')
        cls.pieces = pd.read_csv(dest/'runs.csv').set_index('run')
        cls.earlier = pd.read_csv(junction/'transitions.csv')

    def test_no_crossing_or_lane_filter(self):
        k = pd.read_csv(base/'positions.csv',low_memory=False)
        cols = 'source_frame track_id piece x y lon lat'.split()
        q = k[k.link.eq(INBOUND)]
        self.assertTrue(q.direction.eq('E').all())
        self.assertTrue(q.travel.eq('in').all())
        ordered = lambda table: table[cols].sort_values(cols[:2]).reset_index(drop=True)
        pd.testing.assert_frame_equal(ordered(self.w), ordered(q),atol=1e-7,rtol=0)
        self.assertEqual(self.w.source_frame.nunique(), k.source_frame.nunique())
        self.assertEqual(self.w.measured_lane.notna().sum(), q.measured_lane.notna().sum())

    def test_actual_selection(self):
        w = self.w
        main = w.piece.isin(self.earlier.piece)
        prior = w.track_id.isin(self.earlier.track_id)
        self.assertTrue(w.in_crossing_view.eq(main).all())
        self.assertTrue(w.other_piece_of_crossing_id.eq(prior & ~main).all())
        report = pd.read_csv(dest/'coverage.csv').set_index('region')
        self.assertEqual(report.loc['all','samples'],len(w))
        self.assertEqual(report.loc['all','ids'],w.track_id.nunique())
        self.assertEqual(report.loc['all','other'],(~prior).sum())
        left = section(INBOUND).x
        upstream = w.x.between(left.min(),(left.min()+left.max())/2)
        self.assertEqual(report.loc['upstream','samples'],upstream.sum())
        self.assertEqual(report.loc['upstream','ids'],w[upstream].track_id.nunique())
        self.assertEqual((main & upstream).sum(), report.loc['upstream','in_previous_continuous'])

    def test_exported_runs_never_bridge(self):
        features = json.loads((dest/'approach.geojson').read_text())['features']
        self.assertEqual(len(features),len(self.pieces))
        self.assertEqual({i['properties']['run'] for i in features},set(self.pieces.index))
        for item in features:
            props = item['properties']
            g = self.w[self.w.run.eq(props['run'])]
            self.assertEqual(g.track_id.unique().tolist(),[props['track_id']])
            self.assertEqual(g.piece.nunique(),1)
            self.assertEqual(len(g),props['samples'])
            self.assertEqual(g.source_frame.tolist(),list(range(props['first'],props['last']+1,stride)))
            line = item['geometry']
            self.assertEqual(line['type'],'Point' if len(g)==1 else 'LineString')
            np.testing.assert_allclose(np.atleast_2d(line['coordinates']),g[['lon','lat']],rtol=0,atol=1e-8)

    def test_approach_length(self):
        bounds = section(INBOUND).x
        for idx, r in self.pieces.iterrows():
            u = self.w[self.w.run.eq(idx)]
            self.assertEqual(r.spans_probes,
                u.x.iloc[0]<=bounds.min() and u.x.iloc[-1]>=bounds.max())


class ExtendedWindow(unittest.TestCase):
    def test_admission_not_conditioned_on_an_exit(self):
        clip, = schedule()
        raw = pd.read_csv(run/f'input-{clip}.csv')
        k = raw[~raw.class_name.isin(['person','bicycle'])].sort_values(['track_id','source_frame'])
        probe = section(INBOUND).iloc[0]
        low,high = sorted([probe.edge_y,probe.median_y])
        prev = k.shift()
        passing = (prev.track_id.eq(k.track_id)&k.source_frame.sub(prev.source_frame).eq(stride)
                   &prev.x.le(probe.x)&k.x.ge(probe.x)&k.x.gt(prev.x)
                   &prev.y.between(low,high)&k.y.between(low,high))
        first = prev[passing].groupby('track_id').source_frame.min()
        entrants = pd.read_csv(dest/'entrants.csv').set_index('track_id')
        self.assertTrue(entrants.index.is_unique)
        self.assertEqual(entrants.upstream.to_dict(),first.to_dict())
        records = pd.read_csv(dest/'entrant-points.csv')
        cols = ['source_frame','track_id','piece','x','y']
        actual = k[k.source_frame.ge(k.track_id.map(first))]
        pd.testing.assert_frame_equal(records[cols],actual[cols].reset_index(drop=True),atol=1.e-7,rtol=0)
        self.assertEqual(entrants.observed.to_dict(),records.groupby('track_id').size().to_dict())
        self.assertTrue(entrants.at_eof.eq(entrants['last'].eq(raw.source_frame.max())).all())
        self.assertTrue(entrants.loc[entrants.outcome.eq('at cutoff'),'at_eof'].all())
        stop = section(INBOUND).x.max()
        incomplete = entrants[entrants.outcome.eq('ends early')]
        self.assertTrue(not incomplete.at_eof.any() and
                        records.groupby('track_id').x.max().loc[incomplete.index].lt(stop).all())
        pieces = json.loads((dest/'entrants.geojson').read_text())['features']
        self.assertEqual(len(pieces),records.piece.nunique())
        for obj in pieces:
            attrs = obj['properties']
            g = records[records.piece.eq(attrs['piece'])]
            self.assertEqual(g.source_frame.tolist(),list(range(attrs['first'],attrs['last']+1,stride)))
            self.assertEqual(g.track_id.unique().tolist(),[attrs['track_id']])
            self.assertEqual(len(np.atleast_2d(obj['geometry']['coordinates'])),len(g))

    def test_no_recovery_without_a_rejected_control(self):
        proposals = pd.DataFrame(dict(case=[1,1],source_frame=[0,0],
                                      trial=['actual','swapped'],accepted=[True,False]))
        self.assertEqual(len(list(supported(proposals))),1)
        self.assertFalse(list(supported(proposals.iloc[:1])))
        self.assertFalse(list(supported(proposals.assign(accepted=True))))
        self.assertFalse(list(supported(proposals.assign(accepted=False))))
        self.assertFalse(list(supported(proposals.assign(source_frame=[0,6]))))

    def test_redetections_are_separate_from_baseline(self):
        clip, = schedule()
        raw = pd.read_csv(run/f'input-{clip}.csv')
        checked = pd.read_csv(dest/'gap-check'/'results.csv')
        boxes = pd.read_csv(dest/'gap-check'/'proposals.csv')
        evidence = pd.read_csv(dest/'evidence.csv')
        features = json.loads((dest/'evidence.geojson').read_text())['features']
        self.assertEqual(sum(a['properties']['samples'] for a in features),len(evidence))
        for tag,g in evidence.groupby('track_id'):
            self.assertTrue(g.source_frame.diff().dropna().eq(stride).all())
            prior = raw[raw.track_id.eq(tag)&raw.source_frame.isin(g.source_frame)]
            actual = g[g.source.eq('tracker')]
            self.assertEqual(actual.source_frame.tolist(),prior.source_frame.tolist())
            np.testing.assert_allclose(actual[['x','y']],prior[['x','y']],atol=1.e-7,rtol=0)
            for r in g[g.source.eq('redetection')].itertuples():
                self.assertTrue(pd.isna(r.piece))
                self.assertNotIn(r.source_frame,prior.source_frame.tolist())
                pick, = [z for z in supported(checked) if z.track_id==tag and z.source_frame==r.source_frame]
                self.assertTrue(pick.mismatch<=8 and pick.competitor_px>16 and pick.score>=.35)
                match = boxes[(boxes['case']==pick.case)&boxes.source_frame.eq(r.source_frame)]
                self.assertTrue(((np.hypot(match.x-r.x,match.y-r.y)<1.e-5)&(match.score>=.35)).any())
                self.assertTrue(any(a['geometry']['type']=='Point' and
                    a['properties']['first']==r.source_frame and a['properties']['source']=='redetection'
                    for a in features))

    def test_bracket_needs_true_neighbours(self):
        probe = pd.Series(dict(x=5.,edge_y=1.,median_y=3.))
        pts = pd.DataFrame(dict(x=[4.,6.],y=[2.,2.],source_frame=[20,20+stride]))
        self.assertEqual(bracket(pts,probe),20)
        self.assertIsNone(bracket(pts.assign(x=[6.,4.]),probe))
        self.assertIsNone(bracket(pts.assign(y=[4.,2.]),probe))
        self.assertIsNone(bracket(pts.assign(source_frame=[20,20+2*stride]),probe))

    def test_three_replays_cover_their_source_samples(self):
        def movie(name,count):
            video = cv2.VideoCapture(str(dest/f'{name}.mp4'))
            try:
                self.assertTrue(video.isOpened())
                self.assertAlmostEqual(video.get(cv2.CAP_PROP_FPS),30000/(1001*stride),places=4)
                self.assertEqual((int(video.get(3)),int(video.get(4))),(1600,960))
                n = 0
                while video.grab():
                    n += 1
                self.assertEqual(n,count)
            finally:
                video.release()
        movie('approach',pd.read_csv(dest/'observations.csv').source_frame.nunique())
        entrants = pd.read_csv(dest/'entrants.csv')
        movie('entries',(entrants['last'].max()-entrants.upstream.min())//stride+1)
        for idx,g in pd.read_csv(dest/'evidence.csv').groupby('track_id'):
            movie(f'follow-{idx}',int(g.in_sections.sum()))

    def test_crossings(self):
        same = pd.read_csv(dest/'prefix.csv')
        self.assertTrue(same.matched.eq(same.rows).all() and same.max_px.le(.01).all())
        seq = schedule()
        clip, = seq
        raw = pd.read_csv(run/f'input-{clip}.csv')
        times = pd.read_csv(run/'alignment.csv')
        self.assertEqual(times.source_frame.tolist(),seq[clip])
        self.assertTrue(times.residual_px.le(1).all())
        self.assertTrue(times.inliers.ge(250).all())
        self.assertFalse(raw.duplicated(['source_frame','track_id']).any())
        crosses = pd.read_csv(dest/'movements.csv')
        shapes = json.loads((dest/'movements.geojson').read_text())['features']
        self.assertEqual(len(shapes),len(crosses))
        left = section(INBOUND).iloc[0]
        right = section(OUTBOUND).iloc[-1]
        for r,shape in zip(crosses.itertuples(),shapes,strict=True):
            g = raw[raw.piece.eq(r.piece)]
            self.assertEqual(g.track_id.unique().tolist(),[r.track_id])
            self.assertEqual(g.source_frame.tolist(),list(range(r.first,r.last+1,stride)))
            self.assertEqual(shape['properties']['track_id'],r.track_id)
            self.assertEqual(len(shape['geometry']['coordinates']),len(g))
            self.assertEqual(r.n,len(g))
            self.assertLess(r.entry,r.exit)
            if r.both_sections:
                self.assertTrue(r.spans_x)
                self.assertEqual(r.destination,OUTBOUND)
                self.assertLess(r.upstream,r.entry)
                self.assertGreaterEqual(r.downstream,r.exit)
                for stamp,mark in [(r.upstream,left),(r.downstream,right)]:
                    pair = g[g.source_frame.between(stamp,stamp+stride)]
                    self.assertEqual(len(pair),2)
                    self.assertLessEqual(pair.x.iloc[0],mark.x)
                    self.assertGreaterEqual(pair.x.iloc[1],mark.x)
                    self.assertTrue(pair.y.between(mark.edge_y,mark.median_y).all())


if __name__=='__main__':
    unittest.main()
