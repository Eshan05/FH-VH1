"""Offline regression checks for road evidence, exports, and rendered motion."""
import json
import unittest
from collections import Counter

from approach_views import np,pd,cv2,base,out,en,cal,transform,S,REPLAY,PULSE,FIND,FPS
from approach_assign import classify,directed
from approach_audit import match,TOL
from approach_modes import modes
from approach_hold import candidates,PREVIOUS,FRESH
from approach_context import TEST
from approach_paths import load,changes


class Rules(unittest.TestCase):
    def test_dual_peak_control_and_abstentions(self):
        self.assertTrue(modes([.25,.75]*30)['support'])
        for r in [[.4]*60,[.25,.75]*3,[.3,.5]*30,[.2,.5,.8]*30]:
            self.assertFalse(modes(r)['support'])
        u = np.array([np.nan,-.2,.02,.21,.47,.50,.56,.74,.99])
        self.assertEqual(classify(u,.5).tolist(),['','','','median','','','','outer',''])

    def test_forward_only(self):
        q = pd.DataFrame({'x':[30,20,10,0],'y':[20,21,22,23],'source_frame':[6,12,18,24]})
        self.assertTrue(directed(q,-1,50))
        self.assertFalse(directed(q,1,50))
        self.assertFalse(directed(q,-1,80))
        self.assertFalse(directed(q.assign(y=[0,1,2,16]),-1,50))
        self.assertFalse(directed(q.assign(x=[30,10,16,0]),-1,50))
        self.assertFalse(directed(q.iloc[:3],-1,20))

    def test_ambiguous_interior_not_discontinuous_path(self):
        def track(d):
            return pd.DataFrame(dict(piece=1,path_id=1,track_id=9,link='a',map_part=1,
                                interior=True,basis='streams',class_name='car',
                                source_frame=6*np.arange(len(d)),delta=d,
                                section_m=np.arange(len(d),dtype=float),
                                where=np.where(np.abs(d)<.08,'',np.where(np.array(d)>0,'outer','median'))))
        k = track([-.2]*4+[-.03,.02]+[.21]*4)
        e = changes(k,6).iloc[0]
        self.assertEqual((e.status,e.bracket_lo,e.bracket_hi),('sustained',24,30))
        self.assertTrue(changes(k.iloc[:-1],6).empty)
        self.assertTrue(changes(k.drop(4),6).empty)
        for field,value in [('interior',False),('piece',2),('map_part',2),('link','b')]:
            v = k.copy()
            v.loc[4,field] = value
            self.assertTrue(changes(v,6).empty)
        self.assertEqual(changes(k.assign(section_m=0),6).iloc[0].status,'no advance')
        for mid,expected in [([-.01,.02,-.01,.04],'recrossing'),([.01]*21,'long ambiguity')]:
            self.assertEqual(changes(track([-.2]*4+mid+[.2]*4),6).iloc[0].status,expected)

    def test_unique_match_and_duplicate_class_boxes(self):
        t = pd.DataFrame({'x':[10,100],'y':[20,30],'source_frame':[1,2]})
        picks = pd.DataFrame({'x':[10,11,100,101+TOL],'y':[20,20,30,30],'source_frame':[1,1,1,2]})
        self.assertEqual(match(picks,t).match.tolist(),[0,-1,-1,-1])
        raw = np.array([[5,6,11,10,.4,2],[5,6,11,10,.7,6],[25,6,31,10,.9,3]])
        np.testing.assert_allclose(candidates(raw),[[8,8,.7]])


class Layers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k,cls.stride = load()
        cls.map = json.loads((base/'approaches.geojson').read_text())

    def test_calibration_and_time_split(self):
        self.assertEqual(self.map['calibration'],cal)
        self.assertEqual(cal,json.loads((out/'network.geojson').read_text())['calibration'])
        sets = [set(pd.read_csv(f).source_frame) for f in (PREVIOUS,FRESH,TEST)]
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))
        self.assertFalse(set.union(*sets).intersection(FIND))
        pulse = set(pd.read_csv(PULSE).source_frame)
        self.assertFalse((pulse|set(self.k.source_frame)).intersection(FIND))
        a = pd.read_csv(base/'alignment.csv')
        self.assertTrue(a.source_frame.is_unique)
        self.assertEqual(set(a.source_frame),set(FIND)|pulse)
        self.assertTrue(a.inliers.ge(250).all() and a.residual_px.le(1.).all())

    def test_preserve_l3_and_primary_lane(self):
        key = ['source_frame','track_id']
        old = pd.read_csv(REPLAY).set_index(key).sort_index()
        new = self.k.set_index(key).sort_index()
        self.assertTrue(old.index.is_unique and new.index.is_unique)
        same = ('path_id piece class_name class_status motion lane candidate_lane station_m '
                'speed_kmh speed_basis slow queue_member movement lon lat').split()
        pd.testing.assert_frame_equal(old[same],new[same],check_exact=True)
        self.assertTrue(old.state.equals(new.original_state))
        changed = new.link_basis.eq('surface and motion')
        self.assertTrue(old.loc[changed,'state'].eq('outside').all())
        self.assertTrue(new.loc[changed,'state'].eq('corridor').all())
        self.assertTrue(old.loc[~changed,'state'].equals(new.loc[~changed,'state']))
        self.assertTrue(old.loc[~changed,'link'].fillna('').equals(new.loc[~changed,'link']))
        self.assertFalse((new.lane.notna()&new.extension.notna()).any())
        self.assertTrue(new.measured_lane.equals(new.lane.fillna(new.extension)))
        self.assertFalse(new[new.measured_lane.notna()].side.notna().any())
        self.assertFalse(new[new.basis.eq('geometry')].stream.notna().any())
        sides = new[new.side.notna()]
        streams = new[new.stream.notna()]
        self.assertTrue(sides.side.eq(sides.geometric).all())
        self.assertTrue(streams.stream.eq(streams.occupancy).all())
        valid = new[new['where'].ne('')&new.delta.notna()]
        self.assertTrue(valid['where'].eq('outer').eq(valid.delta.gt(0)).all())

    def test_every_position_inside_its_polygon_and_matching_path(self):
        k = self.k
        expected = set(zip(k.loc[k['where'].ne(''),'piece'],k.loc[k['where'].ne(''),'source_frame']))
        segments,areas = [],[]
        source = k.set_index(['piece','source_frame'])
        self.assertTrue(source.index.is_unique)
        for obj in self.map['features']:
            a = obj['properties']
            typ = obj['geometry']['type']
            coords = obj['geometry']['coordinates']
            if typ=='Polygon' and a['role'] in ['lane','paint extension','unmarked band']:
                ring = en(coords[0]).astype('float32')
                np.testing.assert_array_equal(ring[0],ring[-1])
                self.assertGreater(cv2.contourArea(ring,oriented=True),0)
                side = a.get('lane',a.get('side'))
                q = k[k.link.eq(a['link'])&k.map_part.eq(a.get('part',1))&k['where'].eq(side)]
                self.assertEqual((len(q),q.track_id.nunique()),(a['samples'],a['tracks']))
                for p in en(q[['lon','lat']]):
                    self.assertGreater(cv2.pointPolygonTest(ring,tuple(p),True),0)
                areas.extend(zip(q.piece,q.source_frame))
            if a['role'] not in ['assigned path','assigned centre','lateral observation']:
                continue
            if a['role']=='lateral observation':
                frames = range(a['start'],a['finish']+1,self.stride)
            else:
                frames = range(a['first_frame'],a['last_frame']+1,self.stride)
            keys = [(a['piece'],f) for f in frames]
            d = source.loc[keys]
            xy = coords if typ=='LineString' else [coords]
            np.testing.assert_allclose(d[['lon','lat']],xy,rtol=0,atol=1e-8)
            self.assertTrue(d.track_id.eq(a['track_id']).all() and d.link.eq(a['link']).all())
            if a['role']=='lateral observation':
                self.assertTrue(d.interior.all())
            else:
                self.assertTrue(d['where'].eq(a['side']).all())
                self.assertTrue(d.map_part.eq(a['part']).all())
                segments.extend(keys)
        self.assertEqual(Counter(areas),Counter(expected))
        self.assertEqual(Counter(segments),Counter(expected))

    def test_counts_and_gate_context(self):
        k = self.k
        tab = pd.read_csv(base/'counts.csv').set_index(['source_frame','link','basis','label'])
        self.assertEqual(len(tab),k.source_frame.nunique()*k[k.basis.ne('')].groupby(['link','basis']).ngroups*3)
        counts = k[k.basis.ne('')].copy()
        counts['label'] = counts['where'].replace('','unassigned')
        vals = counts.groupby(tab.index.names).size()
        np.testing.assert_array_equal(tab.observations,vals.reindex(tab.index,fill_value=0))
        trips = pd.read_csv(base/'gate-context.csv')
        prev = pd.read_csv(out/'movements.csv').query("model=='road' and counted")
        keys = 'path_id track_id entry_frame exit_frame movement origin destination'.split()
        pd.testing.assert_frame_equal(trips[keys],prev[keys].reset_index(drop=True))
        for r in trips.itertuples():
            for side,name,key,sign in [('in',r.origin,r.entry_frame,-1),('out',r.destination,r.exit_frame,1)]:
                t = getattr(r,side+'_stamp')
                if pd.isna(t):
                    self.assertTrue(pd.isna(getattr(r,side+'_label')))
                    continue
                seq = k[k.piece.eq(r.piece)&k.source_frame.between(min(t,key),max(t,key))]
                self.assertTrue(seq.link.eq(name).all())
                self.assertEqual(len(seq),abs(t-key)//self.stride+1)
                self.assertEqual(seq.loc[seq.source_frame.eq(t),'where'].item(),getattr(r,side+'_label'))
                self.assertAlmostEqual((t-key)*sign/FPS,getattr(r,side+'_age_s'),places=4)

    def test_secondary_evidence(self):
        fringe = pd.read_csv(base/'fringe.csv')
        m = fringe.merge(self.k,on=['source_frame','track_id','link','piece'],validate='1:1')
        self.assertEqual(len(fringe),len(m))
        self.assertTrue(m.reason.eq('road edge').all() and m['where'].eq('').all())
        q = pd.read_csv(base/'supplement.csv')
        t = pd.read_csv(base/'earlier-riders.csv')
        self.assertTrue(set(t.track_id).isdisjoint(q.track_id))
        self.assertTrue(q.groupby('track_id').source_frame.diff().dropna().eq(self.stride).all())
        a = pd.read_csv(base/'alignment.csv')
        for f,g in q.groupby('source_frame'):
            o = t[t.source_frame.eq(f)][['x','y']].values
            self.assertGreater(np.linalg.norm(g[['x','y']].values[:,None]-o[None,:],axis=2).min(),2*TOL)
            boxes = np.load(base/f'pulse-inputs/{f}.npy')
            raw = candidates(boxes)
            mat = a.loc[a.source_frame.eq(f),[f'h{i}' for i in range(9)]].values.reshape(3,3)
            uv = transform(S@np.array(cal['pixel_to_local_en'])@mat,raw[:,:2])
            for row in g.itertuples():
                self.assertLess(np.linalg.norm(uv-[row.x,row.y],axis=1).min(),.001)
        tables = {'directional context':m, 'separate tracklet':q,
                  'recovered link':self.k[self.k.link_basis.eq('surface and motion')]}
        keys = ['track_id','source_frame']
        wanted = {name:data.set_index(keys) for name,data in tables.items()}
        self.assertTrue(all(t.index.is_unique for t in wanted.values()))
        actual = {name:[] for name in tables}
        for layer in json.loads((base/'context.geojson').read_text())['features']:
            p = layer['properties']
            roles = p['role']
            stamps = [(p['track_id'],f) for f in range(p['first_frame'],p['last_frame']+1,self.stride)]
            pts = np.array(layer['geometry']['coordinates']).reshape(-1,2)
            xy = transform(S,en(pts))
            np.testing.assert_allclose(xy,wanted[roles].loc[stamps,['x','y']],rtol=0,atol=.02)
            actual[roles].extend(stamps)
        for name,d in wanted.items():
            self.assertEqual(Counter(d.index),Counter(actual[name]))

    def test_human_checks_and_optical_support(self):
        df = pd.read_csv(base/'context-check.csv')
        p = pd.read_csv(base/'context-inspection.csv')
        for r in df.itertuples():
            labels = p[(p['set']==r.layer)&(p.phase==r.phase)&p.mark.isin(['m','o'])]
            tab = labels[r.method+'_result'].value_counts()
            self.assertEqual(len(labels),r.clear)
            for name in ('agree','withheld','missing','opposite','wrong_link'):
                self.assertEqual(tab.get(name.replace('_',' '),0),getattr(r,name))
        self.assertFalse(df[['opposite','wrong_link','on_parked']].to_numpy().any())
        self.assertEqual(len(pd.read_csv(base/'cap-review.csv').query("result=='conflict'")),0)
        steps = pd.read_csv(base/'verify-flow.csv')
        self.assertTrue(steps.end.sub(steps.start).eq(self.stride).all())
        flow = pd.read_csv(base/'verify-flows.csv')
        self.assertEqual(flow.steps.sum(),len(steps))
        self.assertEqual(flow.supported.sum(),steps.dx.count())
        self.assertEqual(flow.matched.sum(),steps.dx.fillna(steps.patch_dx).count())
        self.assertTrue((flow.after_px*flow.combined_end_px).dropna().gt(0).all())
        marks = pd.read_csv(base/'verify-marks.csv')
        self.assertTrue(set(marks.frame).isdisjoint(self.k.source_frame))
        changeset = pd.read_csv(base/'changes.csv')
        self.assertEqual(len(marks),3*len(changeset))
        for e in changeset.itertuples():
            pts = marks[marks.track_id.eq(e.track_id)].sort_values('col')
            before,middle,after = pts.offset_px
            self.assertEqual(e.before=='outer',before>0)
            self.assertEqual(e.after=='outer',after>0)
            self.assertLess(abs(middle),4.)
            self.assertLess(e.bracket_lo,pts.frame.iloc[1])
            self.assertGreater(e.bracket_hi,pts.frame.iloc[1])


class TimeTransfer(unittest.TestCase):
    def test_independent_windows_and_raw_inputs(self):
        from approach_transfer import HERE,schedule,MARKS,INDICES
        table = pd.read_csv(HERE/'alignment.csv').set_index('source_frame')
        self.assertTrue(table.index.is_unique)
        stamps = pd.read_csv(MARKS)
        self.assertEqual(set(table.index),set(np.concatenate(list(schedule().values()))))
        self.assertTrue(table.inliers.ge(250).all() and table.residual_px.le(1.).all())
        for sec,frames in schedule().items():
            self.assertEqual(len(frames),25)
            self.assertEqual(set(stamps.source_frame)&set(frames),{frames[i] for i in INDICES})
            z = pd.read_csv(HERE/f'{sec}-support.csv')
            self.assertEqual(set(z.source_frame),set(frames))
            self.assertFalse(z.duplicated(['source_frame','track_id']).any())
            self.assertFalse(z.loc[z.link.notna(),'class_name'].isin(['person','bicycle']).any())
            self.assertTrue(z[z.measured_lane.notna()].basis.str.startswith('paint').all())
            self.assertTrue(z[z.fringe.notna()]['where'].isna().all())
            self.assertTrue(z[z.track_id.ge(20000)].groupby('track_id').source_frame.diff().dropna().eq(6).all())
            for f in frames:
                d = np.load(HERE/f'{f}.npy')
                self.assertEqual(d.shape[1],6)
                self.assertTrue(np.isfinite(d).all())
                mat = table.loc[f,[f'h{i}' for i in range(9)]].values.reshape(3,3)
                coords = transform(S@np.array(cal['pixel_to_local_en'])@mat,(d[:,:2]+d[:,2:4])/2)
                for row in z[z.source_frame.eq(f)&z.track_id.ge(10000)].itertuples():
                    kinds = d[:,5]==3 if row.track_id<20000 else np.isin(d[:,5],[2,4,5,6,7])
                    self.assertLess(np.linalg.norm(coords[kinds]-[row.x,row.y],axis=1).min(),.001)

    def test_transfer_denominators(self):
        from approach_transfer import HERE,MARKS
        marks = pd.read_csv(MARKS)
        p = pd.read_csv(HERE/'checks.csv')
        self.assertEqual(len(p),len(marks)*3)
        self.assertFalse(p.duplicated(['label_id','set']).any())
        self.assertFalse(p.dropna(subset=['track_id']).duplicated(['track_id','source_frame','set']).any())
        scores = pd.read_csv(HERE/'scores.csv')
        for row in scores.itertuples():
            g = p[p['set'].eq(row.method)&p['clip'].eq(row.clip)]
            g = g[g.expected_link.eq('NW-E').eq(row.type=='painted')]
            clear = g[g.mark.isin(['m','o'])]
            self.assertEqual(len(clear),row.clear)
            tab = clear.side_result.value_counts()
            for key in ['agree','withheld','missing','opposite']:
                self.assertEqual(tab.get(key,0),getattr(row,key))
            self.assertEqual(tab.get('wrong link',0),row.link_error)
            self.assertEqual((g.side_result=='parked pick').sum(),row.on_parked)
            self.assertEqual((g.side_result=='ambiguous pick').sum(),row.on_ambiguous)
        self.assertFalse(scores[['link_error','opposite','on_parked']].to_numpy().any())
        lim = pd.read_csv(HERE/'sensitivity.csv')
        for k,q in lim.groupby(['clip','method']):
            d = scores[scores['clip'].eq(k[0])&scores.method.eq(k[1])]
            self.assertTrue(q[['agree','withheld','missing','opposite','link_error']].sum(axis=1).eq(d.clear.sum()).all())
            self.assertEqual(q.loc[q.tolerance_px.eq(TOL),'agree'].item(),d.agree.sum())


class Movies(unittest.TestCase):
    def test_complete_decodes(self):
        clips = [('carriageways',1600,1000,150,6,{i:'carriageways-'+str(9890+6*i) for i in (0,59,111,149)}),
                 ('trajectories',1560,912,360,2,{j*120+t+60:f'turn-{j+1}-{t}' for j in range(3) for t in (-50,0,47)}),
                 ('edge-replay',1600,880,200,6,{25:'edge-3746',49:'edge-3890',125:'edge-10340',199:'edge-10784'}),
                 ('time-transfer',1600,1000,50,6,{j*25+i:'transfer/review-'+str(f+6*i)
                                 for j,f in enumerate([5604,9500]) for i in (4,12,20)}),
                 ('highlights',832,520,195,2,{})]
        for name,w,h,n,div,refs in clips:
            with self.subTest(clip=name):
                cap = cv2.VideoCapture(str(base/(name+'.mp4')))
                try:
                    self.assertTrue(cap.isOpened())
                    self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS),FPS/div,places=3)
                    i = 0
                    previous = None
                    moving = []
                    while True:
                        ok,img = cap.read()
                        if not ok:
                            break
                        self.assertEqual(img.shape,(h,w,3))
                        thumb = cv2.resize(img,(160,90),interpolation=cv2.INTER_AREA)
                        self.assertGreater(thumb.std(),20.)
                        if previous is not None:
                            moving.append(cv2.absdiff(thumb,previous).mean())
                        previous = thumb
                        if i in refs:
                            ref = cv2.imread(str(base/(refs[i]+'.jpg')))
                            self.assertLess(cv2.absdiff(img,ref).mean(),7.)
                        i+=1
                    self.assertEqual(i,n)
                    # The second chapter in highlights repeats a 5 Hz source
                    # three times per frame on the half-speed 15 Hz timeline.
                    if name=='highlights':
                        self.assertGreater(np.median(moving[122::3]),.4)
                        moving = moving[:119]
                    self.assertGreater(np.percentile(moving,5),.4)
                finally:
                    cap.release()


if __name__=='__main__':
    cv2.setNumThreads(2)
    unittest.main(verbosity=2)
