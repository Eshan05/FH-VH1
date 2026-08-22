"""Contract and artifact checks for this local, frozen L4 replay."""
import os
os.environ.setdefault('OPENCV_FFMPEG_THREADS','2')
import json
import unittest
import numpy as np
import pandas as pd
import cv2

from junction_paths import original
from approach_views import cal,ll,TO_EN,transform
from junction_views import dest,base,out,FPS,PPM,WINDOWS
from junction_gates import layout,qualified,cross_sections,traffic,A
from junction_transfer import extra,stress,returns,schedule,challenge,turns
from junction_routes import original_lines,rank,samples,ordered_cost,new_lines
from junction_novel import arm
from junction_boxes import collapse,trial
from junction_holes import here,other,LIMIT


class Gates(unittest.TestCase):
    def test_collapse_only_matching_boxes(self):
        rows = np.array([[1,1,40,30,.4,6],[1,1,40,30,.5,2],[1,1,40.01,30,.45,6],
                         [2,2,20,20,.6,0],[2,2,20,20,.5,3],
                         [3,3,12,18,.4,3],[3,3,12,18,.6,2]])
        reduced,log = collapse(rows)
        np.testing.assert_array_equal(reduced,rows[1:])
        self.assertEqual(len(log),1)
        np.testing.assert_array_equal(collapse(reduced)[0],reduced)

    def test_four_motion_observations(self):
        zone = layout()['NW-E']
        q = pd.DataFrame(dict(x=np.linspace(zone['lo']+15,zone['hi']-15,4),
                              y=zone['rim']+18,piece=1,source_frame=[0,6,12,18]))
        g = cross_sections(q)
        self.assertEqual(len(qualified(g,6)),1)
        self.assertEqual(qualified(g,6).iloc[0].end,'in')
        for bad in [g.iloc[:3],g.assign(piece=[1,1,2,2]),
                    g.assign(source_frame=[0,6,18,24]),
                    g.assign(lateral=['outer','outer','','outer']),
                    g.assign(lateral=['outer','outer','median','median']),
                    g.assign(along=[0,0,0,0]),g.assign(along=[100,80,60,40]),
                    g.assign(along=[0,18,14,26]),g.assign(across=[0,130,180,250])]:
            self.assertTrue(qualified(bad,6).empty)

    def test_station_order(self):
        v = np.array([[0.,0.],[150.,80.],[350.,40.]])
        test = samples(v,17)
        ref = samples(v,161)
        self.assertLess(ordered_cost(test,ref),1.e-6)
        self.assertGreater(ordered_cost(test[::-1],ref),PPM)
        # A forced nearest answer and a uniquely supported result are different.
        self.assertFalse(rank(test,{'one':[ref],'near':[ref+[1.,0.]]})['resolved'])
        self.assertFalse(rank(test,{'bad':[ref+200.],'worse':[ref+400.]})['resolved'])


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k,cls.stride,cls.old = original()
        cls.transitions = pd.read_csv(dest/'transitions.csv')
        cls.frames = pd.read_csv(dest/'samples.csv')
        cls.ends = pd.read_csv(dest/'endpoints.csv')
        cls.layer = json.loads((dest/'junction.geojson').read_text())

    def test_counts_and_guards(self):
        keys = ['track_id','piece','path_id','origin','destination','movement','entry_frame','exit_frame']
        pd.testing.assert_frame_equal(self.old[keys],self.transitions[keys])
        e = self.ends
        self.assertFalse(e.duplicated(['piece','end']).any())
        self.assertEqual(len(e),2*len(self.old))
        new = e.pivot(index='piece',columns='end',values='age_s')
        for flag,present in [('at_gates',new.eq(0)),('recent',new.le(1)),('both',new.notna())]:
            self.assertEqual(set(self.transitions[self.transitions[flag]].piece),set(new.index[present.all(axis=1)]))
        self.assertTrue(self.transitions[self.transitions.baseline_both].both.all())
        self.assertTrue(e[e.label.isna()].reason.ne('stable').all())
        self.assertTrue(e[e.label.isna()][['stamp','first','last','age_s']].isna().all().all())
        tests = pd.read_csv(dest/'comparison.csv')
        self.assertTrue(tests.events.eq(len(self.old)).all())
        baseline = tests[tests.method.eq('primary')].iloc[0]
        self.assertEqual(baseline.both,int(self.transitions.baseline_both.sum()))
        self.assertEqual(int(self.transitions.both.sum()),tests[tests.method=='consensus'].iloc[0].both)

    def test_evidence_ages_and_arms(self):
        p = self.frames
        for r in self.ends.dropna(subset=['label']).itertuples():
            q = p[p.piece.eq(r.piece)&p.source_frame.between(r.first,r.last)]
            self.assertEqual(len(q),4)
            self.assertTrue((q.link.eq(r.link)&q.travel.eq(r.end)).all())
            self.assertTrue(q.evidence.eq(r.label).all())
            self.assertGreaterEqual((r.last-r.first)/FPS,.6)
            self.assertEqual(r.stamp,r.last if r.end=='in' else r.first)
            self.assertAlmostEqual(r.age_s,abs(r.stamp-r.gate)/FPS,places=5)
            self.assertTrue(r.last<=r.gate if r.end=='in' else r.first>=r.gate)
            if r.basis in ('mouth','approach side'):
                votes = qualified(cross_sections(q),self.stride)
                self.assertEqual(len(votes),1)
                v = votes.iloc[0]
                self.assertEqual((r.end,r.link,r.label),(v.end,v.link,v.label))
            else:
                self.assertTrue(q.source_side.eq(r.label).all())
        self.assertTrue(p[p.phase.eq('traversal')][['measured_lane','evidence','evidence_basis']].isna().all().all())

    def test_map_and_identity(self):
        self.assertEqual(self.layer['calibration'],cal)
        self.assertEqual(self.layer['calibration'],json.loads((out/'network.geojson').read_text())['calibration'])
        q = self.frames
        both = q.merge(self.k,on=['source_frame','track_id','piece','path_id'],validate='one_to_one')
        self.assertEqual(len(both),len(q))
        for var in ('x','y','lon','lat'):
            np.testing.assert_allclose(both[var+'_x'],both[var+'_y'],atol=1e-8,rtol=0)
        for role,expected in [('observed crossing',len(self.old)),('with approaches',len(self.old)),
                              ('stable evidence',int(self.ends.label.notna().sum()))]:
            features = [f for f in self.layer['features'] if f['properties']['role']==role]
            self.assertEqual(len(features),expected)
            for feat in features:
                v = feat['properties']
                z = q[q.piece.eq(v['piece'])&q.source_frame.between(v['first_frame'],v['last_frame'])]
                self.assertTrue(z.source_frame.diff().dropna().eq(self.stride).all())
                self.assertEqual(len(z),v['n'])
                np.testing.assert_allclose(z[['lon','lat']],feat['geometry']['coordinates'],rtol=0,atol=2e-8)

    def test_excluded_candidates(self):
        mv = pd.read_csv(out/'movements.csv')
        skipped = mv[mv.model.eq('road')&~mv.counted]
        x = pd.read_csv(dest/'excluded.csv')
        self.assertEqual(set(x.track_id),set(skipped.track_id))
        self.assertFalse(set(x.track_id)&set(self.frames.track_id))
        self.assertFalse(x[x.reason=='gap']['query'].any())
        z = pd.read_csv(dest/'shapes.csv')
        self.assertFalse(z[(z['set']=='control')&(z.method=='direction')&z.cut.eq(0)].resolved.any())

    def test_image_checks(self):
        h = pd.read_csv(dest/'patch-check.csv')
        self.assertFalse(h.duplicated(['piece','source_frame']).any())
        self.assertTrue(h.next_frame.sub(h.source_frame).eq(self.stride).all())
        for event in self.transitions.itertuples():
            z = h[h.piece.eq(event.piece)]
            self.assertEqual(len(z),event.motion_intervals)
            self.assertEqual(set(z.source_frame),
                             set(range(event.entry_frame-3*self.stride,event.exit_frame+3*self.stride,self.stride)))
            q = self.frames[self.frames.piece.eq(event.piece)].set_index('source_frame')
            actual = q.loc[z.next_frame,['x','y']].values-q.loc[z.source_frame,['x','y']].values
            np.testing.assert_allclose(actual,z[['dx','dy']],atol=.00002)
        err = np.hypot(h.dx-h.flow_dx,h.dy-h.flow_dy)
        np.testing.assert_allclose(err,h.disagreement_px,equal_nan=True,atol=.00003)
        self.assertEqual(len(pd.read_csv(dest/'inspection-frames.csv')),5*len(self.old))

    def test_transfer_disjoint(self):
        used = set(self.k.source_frame)|set(pd.read_csv(base/'alignment.csv').source_frame)
        used.update(pd.read_csv(base/'transfer'/'alignment.csv').source_frame)
        self.assertFalse(used&set(pd.read_csv(extra/'alignment.csv').source_frame))
        for folder,clips in [(extra,schedule()),(stress,challenge),(returns,turns)]:
            t = pd.read_csv(folder/'alignment.csv')
            self.assertTrue((t.inliers.ge(250)&t.residual_px.le(1)).all())
            self.assertEqual(sorted(t.source_frame),sorted(f for seq in clips.values() for f in seq))
            for sec,seq in clips.items():
                k = pd.read_csv(folder/f'input-{sec}.csv')
                self.assertEqual(set(seq),set(k.source_frame))
                self.assertFalse(k.duplicated(['track_id','source_frame']).any())
                self.assertTrue(k.groupby('piece').source_frame.diff().dropna().eq(self.stride).all())

    def test_visual_scores(self):
        t = pd.read_csv(extra/'picks.csv')
        p = pd.read_csv(extra/'scores.csv')
        for keys,v in t.groupby(['clip','method','tolerance']):
            c,m,tol = keys
            q = p[(p['clip']==c)&(p.method==m)&(p.tolerance==tol)&(p.arm=='all')].iloc[0]
            self.assertFalse(v.dropna(subset=['track_id']).duplicated(['source_frame','track_id']).any())
            self.assertTrue(v.error_px.dropna().le(tol).all())
            clear = v[~v.mark.isin(['p','?'])]
            self.assertEqual(len(clear),q.clear)
            for tag in ['agree','withheld','missing','wrong arm','opposite']:
                self.assertEqual(int(clear.result.eq(tag).sum()),q[tag])
            self.assertEqual(v.result.eq('on unclear').sum(),q.on_unclear)
            self.assertEqual(v.result.eq('on parked').sum(),q.on_parked)

    def test_no_query_in_gallery(self):
        s = pd.read_csv(dest/'shapes.csv')
        main = s[s['set'].eq('main')]
        self.assertFalse(main.track_id.eq(main.exemplar).any())
        self.assertTrue(main[main.cut.ne(0)].seen.lt(main[main.cut.ne(0)].total).all())
        refs = [*original_lines(),*new_lines(),*new_lines(stress),*new_lines(returns)]
        v = pd.read_csv(dest/'extension-test.csv')
        self.assertFalse(v.duplicated(['sample','clip','piece','library','cut']).any())
        self.assertTrue(v[v['sample']!='unsupported'].groupby(['sample','clip','piece']).size().eq(6).all())
        for r in refs:
            a = v[(v['clip']==r.clip)&(v.piece==r.piece)]
            self.assertEqual(len(a),6)
            self.assertTrue(a.expected.eq(r.name).all())
        for z in (s,pd.read_csv(stress/'shapes.csv',dtype={'clip':str})):
            v0 = v[(v.library=='six')&(v['sample'].replace({'unsupported':'control'}).isin(z['set'].unique()))]
            d0 = z[z.method=='direction']
            h = v0.merge(d0,on=['clip','track_id','cut'],validate='one_to_one')
            self.assertEqual(len(h),len(v0))
            self.assertEqual(len(h),len(d0))
            for key in ('nearest','resolved','expected'):
                self.assertTrue(h[key+'_x'].eq(h[key+'_y']).all())

    def test_additional_map(self):
        t = pd.read_csv(dest/'additional.csv')
        extra_map = json.loads((dest/'additional.geojson').read_text())
        self.assertEqual(extra_map['calibration'],cal)
        self.assertEqual(len(extra_map['features']),len(t))
        obs = pd.read_csv(dest/'additional-samples.csv')
        self.assertFalse(obs.duplicated(['clip','piece','source_frame']).any())
        self.assertTrue(obs.groupby(['clip','piece']).source_frame.diff().dropna().eq(self.stride).all())
        self.assertTrue(t.sampled_images.eq('consistent').all())
        self.assertTrue(t[t.passes_return_test.eq(True)].apply(lambda r:arm(r.origin)==arm(r.destination),axis=1).all())
        self.assertTrue(t[t.same_arm].past_link_widths.gt(.5).all())

    def test_side_coverage_outside_survey(self):
        table = pd.read_csv(dest/'additional.csv')
        expected = table[table.origin.eq(A)|table.destination.eq(A)]
        checked = pd.read_csv(dest/'opening-transfer.csv')
        key = ['clip','track_id','piece']
        both = expected.merge(checked,on=key,validate='one_to_one')
        self.assertEqual(len(both),len(checked))
        self.assertEqual(len(both),len(expected))
        good = both.dropna(subset=['consensus'])
        self.assertTrue(good.consensus.eq(good.texture).all() and good.consensus.eq(good.motion).all())
        flow = traffic()
        for i,q in both.groupby('omitted'):
            for j,(start,stop) in enumerate(WINDOWS):
                if j!=i:
                    self.assertFalse((q.source_frame/FPS).between(start,stop).any())
            mid = np.quantile(flow.x[flow.window!=i],[.05,.95]).mean()
            np.testing.assert_allclose(q.flow_mid,mid,atol=.000001,rtol=0)

    def test_gate_envelopes(self):
        data = self.frames.dropna(subset=['gate_end'])
        for e in self.ends.itertuples():
            p = data[data.piece.eq(e.piece)&data.gate_end.eq(e.end)]
            step = -self.stride if e.end=='in' else self.stride
            self.assertEqual(set(p.source_frame),set(range(e.gate,e.gate+4*step,step)))
            self.assertTrue(p.link.eq(e.link).all())
            h = p.dropna(subset=['opening_min'])
            self.assertTrue(h.opening_min.le(h.opening_max).all() and h.split_min.le(h.split_max).all())
            record, = [f['properties'] for f in self.layer['features']
                       if f['properties']['role']=='observed crossing' and f['properties']['piece']==e.piece]
            self.assertEqual(len(h),record[e.end+'_opening_samples'])
            if len(h)<4:
                self.assertIsNone(record[e.end+'_opening_min'])
                self.assertIsNone(record[e.end+'_opening_max'])
            else:
                self.assertAlmostEqual(h.opening_min.min(),record[e.end+'_opening_min'])
                self.assertAlmostEqual(h.opening_max.max(),record[e.end+'_opening_max'])
        self.assertTrue(self.frames[self.frames.gate_end.isna()].opening_min.isna().all())

    def test_variant_observations(self):
        before = pd.read_csv(dest/'additional-samples.csv')
        delta = pd.read_csv(trial/'crossings.csv',dtype={'entry_frame':'Int64','exit_frame':'Int64'})
        self.assertTrue(delta.status.isin(['same','new']).all())
        paired = delta[delta.status.eq('same')]
        self.assertEqual(len(paired),before.groupby(['clip','piece']).ngroups)
        keys = ['source_frame','track_id']
        for c,g in before.groupby('clip'):
            new = pd.read_csv(trial/f'input-{c}.csv')
            lookup = paired[paired['clip'].eq(c)].set_index('old_id').new_id
            q = g.assign(track_id=g.track_id.map(lookup)).merge(new,on=keys,validate='one_to_one')
            self.assertEqual(len(q),len(g))
            np.testing.assert_allclose(q[['x_x','y_x']],q[['x_y','y_y']],rtol=0,atol=.000001)
        more, = delta[delta.status.eq('new')].itertuples()
        self.assertTrue(more.passes_return_test)
        a = pd.read_csv(trial/f'input-{more.clip}.csv')
        h = a[a.track_id.eq(more.new_id)&a.source_frame.between(more.entry_frame,more.exit_frame)]
        self.assertEqual(list(h.source_frame),list(range(more.entry_frame,more.exit_frame+1,self.stride)))
        self.assertEqual(h.piece.nunique(),1)
        u = pd.read_csv(dest/'extension-test.csv')
        p = pd.concat([u[u.expected.eq(more.expected)],pd.read_csv(trial/'tested.csv')])
        m = p[p.cut.eq(.2)]
        self.assertFalse(m[m.library=='six'].resolved.any())
        self.assertTrue((m[m.library=='extended'].resolved&m[m.library=='extended'].correct).all())

    def test_gap_trials(self):
        for folder in (here,other):
            t = pd.read_csv(folder/'results.csv')
            cases = pd.read_csv(folder/'cases.csv')
            raw = pd.read_csv(folder/'proposals.csv')
            crops = pd.read_csv(folder/'crops.csv')
            self.assertEqual(crops.detections.sum(),len(raw))
            self.assertFalse(t.duplicated(['case','trial','source_frame']).any())
            self.assertEqual(len(t),cases.missing.sum())
            self.assertEqual(len(crops),len(t[t.trial=='actual'])*2)
            for row in cases.itertuples():
                z = t[t.case.eq(row.case)&t.trial.eq(row.trial)]
                self.assertEqual(set(z.source_frame),set(range(row.first+self.stride,row.last,self.stride)))
                self.assertTrue(z.accepted.eq(z.isolated.all()).all())
                self.assertEqual(row.track_id==row.next_id,row.trial=='actual')
            good = t[t.accepted]
            self.assertTrue(good.trial.eq('actual').all())
            self.assertTrue(good.score.ge(.35).all())
            self.assertTrue(good.competitor_px.gt(2*LIMIT).all())
            self.assertTrue(good.before.ge(4).all() and good.after.ge(4).all())
            self.assertTrue(good.mismatch.le(LIMIT).all())
            self.assertTrue(good[good['sample']=='hidden'].heldout_error_px.le(LIMIT).all())
            # Accepted coordinates must come from detector output at that frame,
            # not the midpoint of a gap or an optical prediction.
            for r in good.itertuples():
                d = raw[raw.case.eq(r.case)&raw.source_frame.eq(r.source_frame)]
                self.assertTrue(((np.hypot(d.x-r.x,d.y-r.y)<.000002)&(abs(d.score-r.score)<.000001)).any())
        reg = pd.read_csv(other/'frames.csv')
        self.assertFalse(set(reg.source_frame)&set(self.k.source_frame))
        self.assertTrue((reg.inliers.ge(250)&reg.error.le(1)).all())
        self.assertEqual(cases['case'].nunique(),2*len(pd.read_csv(dest/'additional.csv')))

    def test_supplement_not_imputation(self):
        decisions = pd.read_csv(dest/'exclusion-audit.csv')
        raw = pd.read_csv(here/'results.csv')
        g = raw[raw['sample'].eq('gap')&raw.trial.eq('actual')&raw.accepted]
        frames = pd.read_csv(dest/'supplement.csv')
        self.assertFalse(set(self.frames.track_id)&set(frames.track_id))
        self.assertFalse(decisions.originally_counted.any())
        self.assertEqual(set(frames.track_id),set(decisions[decisions.additional_passage].track_id))
        new = frames[frames.source=='redetected']
        self.assertTrue(new.piece.isna().all())
        self.assertEqual(set(new.source_frame),set(g.source_frame))
        features = json.loads((dest/'supplement.geojson').read_text())['features']
        for f in features:
            props = f['properties']
            obs = frames[frames.track_id==props['track_id']]
            if f['geometry']['type']=='Point':
                sample = new[new.source_frame.eq(props['source_frame'])]
                self.assertEqual(len(sample),1)
                expected = ll(transform(TO_EN,sample[['x','y']]))[0]
            else:
                self.assertEqual(list(obs.source_frame),list(range(
                    props['entry_frame'],props['exit_frame']+1,self.stride)))
                expected = ll(transform(TO_EN,obs[['x','y']]))
            np.testing.assert_allclose(expected,f['geometry']['coordinates'],rtol=0,atol=2e-8)
        exits = pd.read_csv(dest/'exit.csv')
        new_exit = exits[exits.direction.eq('out')&exits['clip'].ne('main')]
        self.assertGreater(len(new_exit),0)
        self.assertTrue(exits[exits.direction.eq('in')].movement.isna().all())
        self.assertTrue(new_exit.movement.eq(exits[exits['clip']=='main'].movement.item()).all())
        self.assertTrue(new_exit.compared_to_original.abs().le(45).all())

    def test_playback(self):
        for name in ('junction','close-ups','time-transfer','u-turns','side-b','box-pair',
                     'gaps','right-turns','highlights'):
            with self.subTest(video=name):
                excerpt = name=='highlights'
                if excerpt:
                    count = (115-38)+(131-51)+(302-229)
                else:
                    seq = pd.read_csv(dest/f'{name}.csv')
                    self.assertEqual(list(seq.offset),list(seq.frames.cumsum()-seq.frames))
                    self.assertTrue((seq['last']-seq['first']).eq((seq.frames-1)*2).all())
                    count = seq.frames.sum()
                cap = cv2.VideoCapture(str(dest/f'{name}.mp4'))
                self.assertTrue(cap.isOpened())
                try:
                    self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),FPS/2,places=3)
                    prev,changes,n = None,0,0
                    while True:
                        ok,im = cap.read()
                        if not ok:
                            break
                        self.assertEqual(im.shape[:2],(432,768) if excerpt else (900,1600))
                        probe = im[55:-60:16,::16]
                        self.assertGreater(float(probe.std()),10)
                        if prev is not None and np.any(probe!=prev):
                            changes += 1
                        prev = probe
                        n += 1
                    self.assertEqual(n,count)
                    self.assertGreater(changes,.95*n)
                finally:
                    cap.release()


if __name__=='__main__':
    cv2.setNumThreads(2)
    unittest.main()
