"""Regression suites for road, junction, continuity and playback studies."""

import json
import unittest
import os
from collections import Counter
from approach_views import np, pd, cv2, base, out, en, cal, transform, S, REPLAY, PULSE, FIND, FPS, ll, TO_EN
from approach_rules import classify, directed, match, TOL, modes, candidates, PREVIOUS, FRESH
from approach_routes import TEST, load, changes
from continuity_base import out as continuity_out, clips, primary, stride, check, control, qualified, assign_pieces, exclusive
from continuity_render import crosswalk
from continuity_evidence import result_trial as current, inverse, traffic_trial as linked, reviewed_trial as reviewed
from continuity_match import relabel
from junction_evidence import matches, extra, stress, returns, schedule as junction_schedule, challenge, turns, original_lines, rank, samples, ordered_cost, new_lines, arm, collapse, trial, here, other, LIMIT
from east_routes import section, INBOUND, OUTBOUND, dest, junction, run, schedule, bracket, supported
from junction_geometry import original, dest as junction_dest, PPM, WINDOWS, layout, qualified as junction_qualified, cross_sections, traffic, A
from html.parser import HTMLParser
from types import SimpleNamespace
from network_evidence import BASE, DEST, control as network_control, inputs as network_inputs, read, Evidence as network_Evidence, endpoints, extension
from network_queues import aligned, beside_line
from network_base import B, KEY as NETWORK_KEY, arms, branch_offsets, recover, signed, geometry
from network_media import highlighted
from network_reports import context_keys, envelope, prefix
from road_metrics import distance, along, FPS as ROAD_FLOW_FPS, subsection, station, turn, sections, gate_runs, movements, consecutive_groups, velocity, slow_vehicles
from playback_review import Road, src, dest as playback_dest, positions, sub, matrices, select, review, LaneFilm, cases, Chapter
from road_base import root, src as road_flow_src, T, stabilization

# --- check_approach ---
# Offline regression checks for road evidence, exports, and rendered motion.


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


def run_check_approach():
    cv2.setNumThreads(2)
    unittest.main(defaultTest=['Rules', 'Layers', 'TimeTransfer', 'Movies'], verbosity=2)


# --- check_continuity ---
# Offline integrity tests against the retained measurements, not model reruns.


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
        proof = csv(continuity_out/'measured'/'provenance.csv')
        proof = proof[proof['pass']].rename(columns={'detected':'box'})
        proof = pd.concat([proof,csv(current/'provenance.csv')],ignore_index=True)
        keys = ['clip','stage','case','source_frame']
        paired = fresh.merge(proof[keys+['box','view']],on=keys,validate='one_to_one')
        self.assertEqual(len(paired),len(fresh))
        self.assertEqual(len(paired),len(proof))
        for stage,q in paired.groupby('stage'):
            if stage=='views':
                pred = csv(continuity_out/'views/detections.csv')
                images = csv(continuity_out/'views/crops.csv')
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
            p = csv(continuity_out/stage/'proposals.csv')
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
        q = csv(continuity_out/'views/decisions.csv')
        vote = q[q['mode']=='vote']
        self.assertFalse(vote.loc[vote.trial.eq('swapped'),'accepted'].any())
        table = csv(continuity_out/'views/quality.csv')
        accepted = table[table.retain]
        self.assertTrue((accepted.votes.ge(2)&accepted.distance.le(6)&accepted.score.ge(.35)).all())
        self.assertTrue(accepted[accepted['sample']=='hidden'].error.le(6).all())
        new = inputs(current,self.main)
        prev = inputs(linked,self.main)
        base = new[~new.stage.eq('views')].sort_values(KEY).reset_index(drop=True)
        cols = KEY+['source','observed_id','x','y']
        pd.testing.assert_frame_equal(base[cols],prev[cols],check_dtype=False,atol=1e-7,rtol=0)
        self.assertEqual(len(new)-len(prev),accepted['sample'].eq('gap').sum())
        self.assertTrue(csv(continuity_out/'views/visibility.csv').strong.eq(False).all())

    def test_physical_separation_of_added_points(self):
        for c in self.clips:
            t = inputs(current,c)
            for p in t[t.source.eq('detector')].itertuples():
                others = t[t.source_frame.eq(p.source_frame)&t.track_id.ne(p.track_id)]
                self.assertFalse(np.hypot(others.x-p.x,others.y-p.y).le(24).any())

    def test_suppression_requires_a_live_alternative(self):
        suppressed = csv(reviewed/'alternates.csv')
        for c in self.clips:
            original = inputs(continuity_out/'measured',c).set_index(KEY)
            actual = inputs(reviewed,c).set_index(KEY)
            decisions = suppressed[suppressed['clip']==c.name].set_index(KEY)
            self.assertEqual(set(original.index)-set(actual.index),set(decisions.index))
            kept = zip(decisions.keep,decisions.index.get_level_values('source_frame'))
            self.assertTrue(set(kept)<=set(actual.index))
            np.testing.assert_allclose(original.loc[actual.index,['x','y']],actual[['x','y']],atol=1e-7,rtol=0)
        self.assertEqual(len(suppressed),csv(reviewed/'footprints.csv').shared.sum())

    def test_negative_controls_include_failed_methods(self):
        rider = csv(continuity_out/'challenge'/'decisions.csv')
        swaps = rider[rider.kind=='swap']
        self.assertGreater(swaps.motion.sum(),0)
        self.assertFalse(swaps.guarded.any())
        stops = csv(continuity_out/'stops'/'links.csv')
        self.assertTrue(((stops.kind=='other')&(stops.status=='supported')).any())
        arrive = csv(continuity_out/'arrival'/'decisions.csv')
        self.assertFalse(arrive.loc[arrive.kind=='other','accepted'].any())
        failed = csv(continuity_out/'dwell'/'decisions.csv')
        self.assertTrue(failed.loc[failed.kind.eq('swap'),'verified'].any())
        self.assertFalse(failed.selected.any())
        dep = csv(continuity_out/'departure'/'decisions.csv')
        self.assertTrue(dep[dep.kind.eq('hidden')].linked.any())
        alt = dep[dep.kind.isin(['swap','moving rival'])]
        self.assertTrue((alt.separation.le(16)&alt.arrived&alt.departed).any())
        self.assertFalse(alt[['linked','series','selected']].any().any())
        paired = pd.concat([csv(continuity_out/'neighbours'/f'{i}.csv') for i in ['tests','pack-check']])
        self.assertTrue(paired.loc[paired.kind.eq('same'),'corroborated'].any())
        self.assertFalse(paired.loc[paired.kind.isin(['rival','swap']),'corroborated'].any())
        for stage in ['gaps','bridge','reobserve']:
            q = csv(continuity_out/stage/'retile-12-decisions.csv')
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
        from continuity_physical import checks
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


def run_check_continuity():
    unittest.main(defaultTest=['Evidence', 'Geography', 'SlowTraffic', 'Footage'], )


# --- check_east ---
# Offline checks for the eastbound evidence. Never invokes inference.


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


def run_check_east():
    unittest.main(defaultTest=['OldWindow', 'ExtendedWindow'], )


# --- check_junction ---
# Contract and artifact checks for this local, frozen L4 replay.

os.environ.setdefault('OPENCV_FFMPEG_THREADS','2')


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
        self.assertEqual(len(junction_qualified(g,6)),1)
        self.assertEqual(junction_qualified(g,6).iloc[0].end,'in')
        for bad in [g.iloc[:3],g.assign(piece=[1,1,2,2]),
                    g.assign(source_frame=[0,6,18,24]),
                    g.assign(lateral=['outer','outer','','outer']),
                    g.assign(lateral=['outer','outer','median','median']),
                    g.assign(along=[0,0,0,0]),g.assign(along=[100,80,60,40]),
                    g.assign(along=[0,18,14,26]),g.assign(across=[0,130,180,250])]:
            self.assertTrue(junction_qualified(bad,6).empty)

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
        cls.transitions = pd.read_csv(junction_dest/'transitions.csv')
        cls.frames = pd.read_csv(junction_dest/'samples.csv')
        cls.ends = pd.read_csv(junction_dest/'endpoints.csv')
        cls.layer = json.loads((junction_dest/'junction.geojson').read_text())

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
        tests = pd.read_csv(junction_dest/'comparison.csv')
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
                votes = junction_qualified(cross_sections(q),self.stride)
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
        x = pd.read_csv(junction_dest/'excluded.csv')
        self.assertEqual(set(x.track_id),set(skipped.track_id))
        self.assertFalse(set(x.track_id)&set(self.frames.track_id))
        self.assertFalse(x[x.reason=='gap']['query'].any())
        z = pd.read_csv(junction_dest/'shapes.csv')
        self.assertFalse(z[(z['set']=='control')&(z.method=='direction')&z.cut.eq(0)].resolved.any())

    def test_image_checks(self):
        h = pd.read_csv(junction_dest/'patch-check.csv')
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
        self.assertEqual(len(pd.read_csv(junction_dest/'inspection-frames.csv')),5*len(self.old))

    def test_transfer_disjoint(self):
        used = set(self.k.source_frame)|set(pd.read_csv(base/'alignment.csv').source_frame)
        used.update(pd.read_csv(base/'transfer'/'alignment.csv').source_frame)
        self.assertFalse(used&set(pd.read_csv(extra/'alignment.csv').source_frame))
        for folder,clips in [(extra,junction_schedule()),(stress,challenge),(returns,turns)]:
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
        s = pd.read_csv(junction_dest/'shapes.csv')
        main = s[s['set'].eq('main')]
        self.assertFalse(main.track_id.eq(main.exemplar).any())
        self.assertTrue(main[main.cut.ne(0)].seen.lt(main[main.cut.ne(0)].total).all())
        refs = [*original_lines(),*new_lines(),*new_lines(stress),*new_lines(returns)]
        v = pd.read_csv(junction_dest/'extension-test.csv')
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
        t = pd.read_csv(junction_dest/'additional.csv')
        extra_map = json.loads((junction_dest/'additional.geojson').read_text())
        self.assertEqual(extra_map['calibration'],cal)
        self.assertEqual(len(extra_map['features']),len(t))
        obs = pd.read_csv(junction_dest/'additional-samples.csv')
        self.assertFalse(obs.duplicated(['clip','piece','source_frame']).any())
        self.assertTrue(obs.groupby(['clip','piece']).source_frame.diff().dropna().eq(self.stride).all())
        self.assertTrue(t.sampled_images.eq('consistent').all())
        self.assertTrue(t[t.passes_return_test.eq(True)].apply(lambda r:arm(r.origin)==arm(r.destination),axis=1).all())
        self.assertTrue(t[t.same_arm].past_link_widths.gt(.5).all())

    def test_side_coverage_outside_survey(self):
        table = pd.read_csv(junction_dest/'additional.csv')
        expected = table[table.origin.eq(A)|table.destination.eq(A)]
        checked = pd.read_csv(junction_dest/'opening-transfer.csv')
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
        before = pd.read_csv(junction_dest/'additional-samples.csv')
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
        u = pd.read_csv(junction_dest/'extension-test.csv')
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
        self.assertEqual(cases['case'].nunique(),2*len(pd.read_csv(junction_dest/'additional.csv')))

    def test_supplement_not_imputation(self):
        decisions = pd.read_csv(junction_dest/'exclusion-audit.csv')
        raw = pd.read_csv(here/'results.csv')
        g = raw[raw['sample'].eq('gap')&raw.trial.eq('actual')&raw.accepted]
        frames = pd.read_csv(junction_dest/'supplement.csv')
        self.assertFalse(set(self.frames.track_id)&set(frames.track_id))
        self.assertFalse(decisions.originally_counted.any())
        self.assertEqual(set(frames.track_id),set(decisions[decisions.additional_passage].track_id))
        new = frames[frames.source=='redetected']
        self.assertTrue(new.piece.isna().all())
        self.assertEqual(set(new.source_frame),set(g.source_frame))
        features = json.loads((junction_dest/'supplement.geojson').read_text())['features']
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
        exits = pd.read_csv(junction_dest/'exit.csv')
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
                    seq = pd.read_csv(junction_dest/f'{name}.csv')
                    self.assertEqual(list(seq.offset),list(seq.frames.cumsum()-seq.frames))
                    self.assertTrue((seq['last']-seq['first']).eq((seq.frames-1)*2).all())
                    count = seq.frames.sum()
                cap = cv2.VideoCapture(str(junction_dest/f'{name}.mp4'))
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


def run_check_junction():
    cv2.setNumThreads(2)
    unittest.main(defaultTest=['Gates', 'Export'], )


# --- check_network ---
# Read-only output and counterexample tests. No detector, downloads or rerender.


MAIN=DEST/str(primary)
MAP=MAIN/"map"


def geo(path):
    return json.loads(path.read_bytes())["features"]


def contents(folder,name):
    return pd.read_csv(folder/f"{name}.csv",low_memory=False)


class Viewer(HTMLParser):
    """Collect the shipped local data, not a fresh copy produced by the packer."""
    facts=None
    active=False

    def handle_starttag(self,tag,attrs):
        self.active=tag=="script" and dict(attrs).get("id")=="facts"

    def handle_data(self,data):
        if self.active:
            self.facts=json.loads(data)

    def handle_endtag(self,tag):
        if tag=="script":
            self.active=False


class Guards(unittest.TestCase):
    def test_backdating_requires_slow_unbroken_approach(self):
        from network_queues import slow_approach, DWELL_S, FPS, stride
        n=int(np.ceil(DWELL_S*FPS/stride))
        k=pd.DataFrame(dict(source_frame=np.arange(n+1)*stride,band="a",
                            piece=1,east=np.linspace(0,1,n+1),north=0.))
        self.assertEqual(slow_approach(k).tolist(),[False]*n+[True])
        for col,value in [("east",-5),("band","b"),("piece",2),("source_frame",-stride)]:
            changed=k.copy()
            changed.loc[0,col]=value
            self.assertFalse(slow_approach(changed).any())

    def test_body_offset_requires_two_agreeing_views(self):
        from network_reports import bracket_edges, stride
        data=pd.DataFrame(dict(source_frame=[0,stride,2*stride],piece=[1]*3,
                               band=["a"]*3,rear_m=[2.,np.nan,2.1]))
        self.assertAlmostEqual(bracket_edges(data,"rear").iloc[1],2.05)
        for col,value in [("piece",2),("band","b"),("rear_m",3.),
                          ("rear_m",np.nan),("source_frame",4*stride)]:
            changed=data.copy()
            changed.loc[2,col]=value
            self.assertTrue(np.isnan(bracket_edges(changed,"rear").iloc[1]))

    def test_isolated_detection_has_two_real_anchors(self):
        t=pd.DataFrame(dict(clip=0,track_id=[1,2,1],class_name="car",source_frame=[0,stride,2*stride],
                            x=[0.,90.,12.],y=[0.,0.,0.]))
        d=t.assign(path_id=1,source=["original","redetected","original"],score=[1.,.8,1.])
        d.loc[1,"x"]=6.
        self.assertEqual(len(recover(t,d)),4)
        for col,value in (("x",30.),("score",.34)):
            bad=d.copy()
            bad.loc[1,col]=value
            self.assertEqual(len(recover(t,bad)),3)
        self.assertEqual(len(recover(t.iloc[:2],d)),2)
        for i,col,value in [(1,"x",27.),(0,"y",3.),(2,"track_id",3),(2,"class_name","motorcycle")]:
            bad=t.copy()
            bad.loc[i,col]=value
            self.assertEqual(len(recover(bad,d)),3)

    def test_ends_must_agree_with_overlap_and_image(self):
        k,_=read(MAIN)
        a=next(arms(k,branch_offsets(network_inputs())))
        e=network_Evidence(a,primary)
        base=pd.read_csv(BASE/f"input-{primary}.csv",low_memory=False)
        # Re-run the masked tail control, not a comparison against proposed coordinates.
        test,log=extension(base,e,hide=3)
        self.assertGreater(len(test),0)
        self.assertLess(test.hidden_error.max(),10)
        self.assertLess(int(log.accepted.gt(0).sum()),len(log))
        accepted={(r.track_id,r.step) for r in test.itertuples()}
        tid,step,ctx,_=next(q for q in endpoints(base,a,3) if q[:2] in accepted)
        real,_=e.propose(ctx,step,{},3)
        self.assertGreaterEqual(len(real),2)
        missing=[*ctx[:-1],ctx[-1]._replace(x=ctx[-1].x+1000)]
        self.assertEqual(e.propose(missing,step,{},3),([],"overlap"))
        opposite=[*ctx[:-1],ctx[-1]._replace(class_name="impossible family")]
        self.assertEqual(e.propose(opposite,step,{},3),([],"class"))
        first=real[0][0]
        self.assertEqual(e.propose(ctx,step,{first.source_frame:[first]},3),([],"occupied"))
        e.flow.clear()
        self.assertTrue(extension(base,e)[0].empty)

    def test_opposite_time_is_not_motion_support(self):
        np.testing.assert_array_equal(signed(np.array([24,-24,1,24,24,24]),np.array([0,0,0,50,0,0]),
                            np.array([24,24,3,24,44,24]),np.array([3,3,4,3,3,2])),[1,-1,0,0,0,0])

    def test_guard_against_reversed_or_missing_approach(self):
        k,_=read(MAIN)
        q=contents(MAP,"partial").iloc[0]
        poly=envelope(list(arms(k,branch_offsets(network_inputs()))))
        g=k[k.piece==q.piece].copy()
        self.assertIsNotNone(prefix(g,poly))
        without=g[g.source_frame!=q.gate+(stride if q.flow=="in" else -stride)]
        self.assertIsNone(prefix(without,poly))
        g["gate_flow"]="out" if q.flow=="in" else "in"
        self.assertIsNone(prefix(g,poly))

    def test_offset_filter_keeps_real_blockers(self):
        def item(x,y,slow=False,kind="motorcycle",band=""):
            return SimpleNamespace(station_m=x,east=x,north=y,slow=slow,
                                   motor_family=kind,band=band)
        a,b=item(0,0,True,band="lane"),item(6,0,True,band="lane")
        bike=item(3,1.6)
        self.assertEqual(list(beside_line([a,bike,b],1.25)),[a,b])
        for mid in [item(3,.5),item(3,2,kind="large"),item(3,2,band="lane")]:
            self.assertEqual(list(beside_line([a,mid,b],1.25)),[a,mid,b])
        for end in [item(12,0,True),item(6,0,False)]:
            self.assertEqual(list(beside_line([a,bike,end],1.25)),[a,bike,end])

    def test_abreast_is_not_a_queue(self):
        def item(s,x,slow=True,body=False):
            return SimpleNamespace(station_m=s,east=s,north=x,slow=slow,body=body)
        a,b,c=item(0,0),item(.2,1),item(5,0)
        self.assertFalse(list(aligned([a,b],True)))
        self.assertEqual(list(aligned([a,b,c],True)),[[[a,b],[c]]])
        self.assertFalse(list(aligned([a,item(2,0,False),c],True)))
        self.assertFalse(list(aligned([a,item(12,0)],True)))


class Outputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=network_inputs()
        cls.old=contents(BASE,"movements")
        cls.k,cls.info=read(MAIN)
        cls.samples=pd.read_csv(MAP/"samples.csv.gz",low_memory=False)

    def test_preserved_data_and_crossing_brackets(self):
        for c,source in self.t.items():
            k,j=read(DEST/str(c))
            network_control(source,k,self.old[self.old["clip"]==c],j)
            self.assertTrue(k.groupby("piece").source_frame.diff().dropna().eq(stride).all())
            extra=contents(DEST/str(c),"extensions")
            self.assertTrue(extra.score.ge(.35).all() if "score" in extra else extra.confidence.ge(.35).all())
            self.assertTrue(extra.image_error.le(8).all())
            self.assertTrue(extra.merge(source,on=NETWORK_KEY).empty)
            self.assertEqual(k.track_id.nunique(),source.track_id.nunique())
            for r in extra.itertuples():
                z=k[(k.source_frame==r.source_frame)&(k.track_id!=r.track_id)]
                self.assertTrue((np.hypot(z.x-r.x,z.y-r.y)>24).all())
        add=self.info[~self.info.original_crossing]
        self.assertEqual(set(add.track_id),{100,10021,10069})
        self.assertEqual(add[add.destination.eq(B)].origin.to_list(),[A])
        self.assertEqual(set(add[add.redetected.eq(1)].track_id),{100,10021})
        t=recover(self.t[primary],pd.read_csv(junction/"supplement.csv"))
        fresh=t[t.stage.eq("junction supplement")]
        self.assertEqual(len(fresh),2)
        self.assertEqual(len(fresh.merge(self.k,on=NETWORK_KEY+["x","y"])),2)

    def test_holdout_and_motion(self):
        votes=branch_offsets(self.t)
        self.assertNotIn(primary,votes["clip"].values)
        for c,t in self.t.items():
            legs=list(arms(t,votes))
            self.assertEqual({a.name for a in legs},{A,B})
            other=votes.copy()
            other.loc[other["clip"]==c,"offset"]+=1000
            np.testing.assert_array_equal(legs[1].axis,list(arms(t,other))[1].axis)
        k=self.k
        failures=k[k.support.eq("conflict")]
        self.assertTrue(failures.map_link.eq("").all())
        self.assertTrue(k.loc[k.motion_state.eq("low motion"),"observed_flow"].eq("").all())
        self.assertTrue(k.loc[k.motion_basis.eq("short"),"heading_deg"].isna().all())
        self.assertTrue(k.loc[k.axis_motion.ne("")&k.support.eq("main"),"axis_motion"]
                        .eq(k.loc[k.axis_motion.ne("")&k.support.eq("main"),"direction"]).all())
        self.assertTrue(k.loc[k.support.eq("main"),"road"].ne("").all())
        old=contents(BASE/"map","positions")
        conflict=old[old.state.eq("direction conflict")]
        self.assertEqual(len(conflict.merge(failures,on=NETWORK_KEY)),len(conflict))

    def test_each_sample_projects_and_serializes_once(self):
        for c in self.t:
            folder=DEST/str(c)/"map"
            k=pd.read_csv(folder/"samples.csv.gz",low_memory=False)
            xy=k[["x","y"]].to_numpy()
            np.testing.assert_allclose(transform(S,en(k[["lon","lat"]].values)),xy,atol=.025,rtol=0)
            np.testing.assert_allclose(transform(TO_EN,xy),k[["east","north"]],atol=1e-7,rtol=0)
            for name in ("traces","assignments"):
                count=0
                for item in geo(folder/f"{name}.geojson"):
                    prop=item["properties"]
                    z=item["geometry"]
                    coords=np.asarray(z["coordinates"]).reshape(-1,2)
                    n=len(coords)
                    self.assertEqual(n,prop["samples"])
                    part=k.iloc[count:count+n]
                    self.assertTrue(part.piece.eq(prop["piece"]).all())
                    self.assertEqual(prop["first"],part.source_frame.iloc[0])
                    self.assertEqual(prop["last"],part.source_frame.iloc[-1])
                    np.testing.assert_allclose(coords,part[["lon","lat"]].values,atol=1e-8,rtol=0)
                    if name=="assignments":
                        self.assertTrue(part.support.eq(prop["support"]).all())
                        self.assertTrue(part.band.fillna("").eq(prop["band"]).all())
                    count+=n
                self.assertEqual(count,len(k))

    def test_route_representatives_are_observed_not_mean_paths(self):
        for c in self.t:
            folder=DEST/str(c)/"map"
            lines=geo(folder/"crossings.geojson")
            geo_id={a["properties"]["piece"]:a for a in lines}
            full=geo(folder/"journeys.geojson")
            self.assertEqual(len(full),len(lines))
            for a in full:
                p=a["properties"]
                g=geo_id[p["piece"]]
                i=(p["gate_in"]-p["first"])//stride
                j=(p["gate_out"]-p["first"])//stride
                self.assertEqual(g["geometry"]["coordinates"],a["geometry"]["coordinates"][i:j+1])
            used=[]
            for a in geo(folder/"desire-lines.geojson"):
                p=a["properties"]
                self.assertEqual(a["geometry"],geo_id[p["piece"]]["geometry"])
                self.assertEqual(p["crossings"],len(p["track_ids"]))
                self.assertEqual(p["singleton"],p["crossings"]==1)
                used.extend(p["track_ids"])
            self.assertCountEqual(used,[a["properties"]["track_id"] for a in lines])

    def test_open_context_has_one_gate_and_no_completions(self):
        for c in self.t:
            folder=DEST/str(c)/"map"
            k,j=read(folder.parent)
            keys=context_keys(folder)
            z=k[pd.MultiIndex.from_frame(k[["source_frame","track_id"]]).isin(list(keys))]
            self.assertEqual(len(z),len(keys))
            self.assertTrue(z.support.eq("unassigned").all())
            self.assertFalse(z.piece.isin(j.piece).any())
            self.assertFalse(z.map_link.ne("").any())
            checks=contents(folder,"censor-checks")
            self.assertEqual(len(checks),2*len(j))
            hit=checks.dropna(subset=["predicted"])
            self.assertTrue(hit.predicted.eq(hit.target).all() and hit.direction.eq(hit.role).all())

    def test_movie_counts_only_current_assignments(self):
        film=highlighted(self.k,self.info)
        samples=self.samples
        assigned=samples[samples.map_link.notna()]
        expected=set(zip(assigned.source_frame,assigned.track_id))
        active={(f,row[0]) for f,points in film.rows.items() for row in points if row[5]}
        self.assertSetEqual(active,expected)
        self.assertEqual(film.counts,assigned.groupby("source_frame").size().to_dict())
        present={(f,row[0]) for f,points in film.rows.items() for row in points}
        self.assertTrue(set(context_keys(MAP)).issubset(present-active))

    def test_browsable_tracks_include_unmatched_and_never_bridge_gaps(self):
        viewer=Viewer()
        viewer.feed((DEST/"index.html").read_text(encoding="utf-8"))
        viewer.close()
        data=viewer.facts
        self.assertEqual(data["stride"],stride)
        self.assertCountEqual((u["piece"] for u in data["users"]),self.samples.piece.unique())
        got=[]
        for u in data["users"]:
            for i,p in enumerate(u["p"]):
                link=data["code"]["map_link"][p[2]]
                if link:
                    self.assertTrue(u["lo"]<=i<=u["hi"])
                got.append((u["id"],u["piece"],u["first"]+i*stride,link,p[10],p[11]))
        names=["track_id","piece","source_frame","map_link","lon","lat"]
        ref=self.samples[names].fillna({"map_link":""}).sort_values(names[:3]).reset_index(drop=True)
        got=pd.DataFrame(got,columns=names).sort_values(names[:3]).reset_index(drop=True)
        pd.testing.assert_frame_equal(got,ref,check_dtype=False,atol=1.e-8,rtol=0)

    def test_bands_and_zero_times(self):
        for c in self.t:
            folder=DEST/str(c)/"map"
            samples=pd.read_csv(folder/"samples.csv.gz",low_memory=False)
            self.assertFalse(samples.loc[samples.support.ne("main"),"band"].notna().any())
            self.assertTrue((samples[["lane","stream","road_side"]].notna().sum(axis=1)
                             ==samples.band.notna().astype(int)).all())
            times=contents(folder,"bands")
            self.assertEqual(len(times),samples.source_frame.nunique()*len(geometry()))
            self.assertTrue(times.loc[times.speed_n==0,"median_kmh"].isna().all())
            self.assertTrue(times.queued.le(times.slow).all())
            self.assertEqual(times.queued.sum(),samples.queue.sum())
            ref=samples.groupby(["source_frame","band"])
            table=times.set_index(["source_frame","band"])
            self.assertFalse(table.index.has_duplicates)
            self.assertEqual(times.centres.sum(),ref.size().sum())
            self.assertTrue(table.loc[ref.size().index,"centres"].eq(ref.size()).all())
            np.testing.assert_allclose(table.loc[ref.size().index,"median_kmh"],ref.speed_kmh.median(),equal_nan=True)
            road=contents(folder,"roads")
            self.assertEqual(road.centres.sum(),int(samples.support.isin(["main","side motion"]).sum()))
        bands=self.samples[self.samples.band.notna()]
        self.assertTrue(bands.stable_height.eq(bands.same_1m.eq("same")&bands.same_2m.eq("same")).all())
        self.assertGreater(int((~bands.stable_height).sum()),0)

    def test_mixed_membership_and_lengths(self):
        m=self.samples
        car=m[m.track_id.eq(328)]
        self.assertTrue(car.body.all() and not car.old_body.any() and car.slow.any())
        self.assertEqual(set(m.loc[m.queue,"motor_family"]),{"large","tricycle","motorcycle"})
        self.assertTrue(m.loc[m.queue,"slow"].all())
        self.assertTrue(m.loc[m.queue,"speed_kmh"].le(5).all())
        q=contents(MAP,"queues")
        checked=contents(MAP,"body-comparison")
        self.assertEqual((len(checked),checked.visible_m.count()),(247,178))
        for g in q.itertuples():
            users=m[m.source_frame.eq(g.source_frame)&m.band.eq(g.band)&m.queue].sort_values("station_m")
            z=users[users.track_id.isin(list(map(int,g.ids.split())))]
            self.assertEqual(len(z),g.vehicles)
            self.assertEqual(g.ids," ".join(map(str,z.track_id.tolist())))
            self.assertGreaterEqual(g.rows,2)
            self.assertAlmostEqual(g.span_m,z.station_m.max()-z.station_m.min())
            if not np.isfinite(g.visible_m):
                continue
            if g.body_status!="direct":
                snapshot=checked[(checked.source_frame==g.source_frame)&(checked.ids==g.ids)&(checked.band==g.band)]
                self.assertEqual(len(snapshot),1)
                self.assertAlmostEqual(g.visible_m,snapshot.visible_m.iloc[0])
            else:
                self.assertEqual(g.test,"direct")
            self.assertFalse(g.motion_dispute)
            self.assertGreater(g.visible_m,g.span_m)
        for layer in ["queues","body-comparison"]:
            for shape in geo(MAP/f"{layer}.geojson"):
                actual=distance(en(shape["geometry"]["coordinates"]))[-1]
                self.assertAlmostEqual(actual,shape["properties"]["span_m"],delta=.005)
        self.assertEqual(q.vehicles.sum(),m.queue.sum())

    def test_early_entries_are_brackets_not_guesses(self):
        t=contents(MAP,"entry-checks")
        exact=t[t.status=="adjacent"]
        self.assertTrue(exact.entry.eq("counted").all())
        self.assertEqual(set(exact.track_id),set(contents(BASE,"entries").track_id))
        missing=t[t.status=="interval"]
        self.assertTrue(missing.entry.eq("gap at line").all())
        self.assertTrue((missing.after-missing.before).eq(stride*(missing.missing+1)).all())
        self.assertTrue(t[t.entry.eq("first past line")].status.isna().all())
        q=t.dropna(subset=["before"]).merge(self.k,left_on=["track_id","before"],right_on=NETWORK_KEY)
        self.assertTrue(q.observed_motion.isin(["E","low motion"]).all())


def run_check_network():
    unittest.main(defaultTest=['Viewer', 'Guards', 'Outputs'], )


# --- check_playback ---
# Read-only replay checks on the retained Baner Road source window.


class PositionEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k = positions()
        cls.anchors = pd.read_csv(playback_dest/'anchor-arc.csv')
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
        flow = pd.read_csv(playback_dest/'body-masked.csv').set_index('frame')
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
        m = pd.read_csv(playback_dest/'midpoints.csv').dropna(subset=['hold','move'])
        self.assertEqual(len(m),16)
        self.assertGreater((m.hold>m.move).sum(),len(m)/2)
        self.assertLess(m.move.median(),m.hold.median())
        data = pd.read_csv(playback_dest/'anchor-checks.csv')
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


def run_check_playback():
    cv2.setNumThreads(2)
    unittest.main(defaultTest=['PositionEvidence', 'OtherFilms'], )


# --- check_road_flow ---
# Focused offline checks: analytic fixtures, exported observations and encoded footage.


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
        k = pd.DataFrame({'path_id':5,'source_frame':frames,'east':frames/ROAD_FLOW_FPS*2,'north':frames/ROAD_FLOW_FPS*3})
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
        raw = pd.read_csv(road_flow_src/'tracks.csv').set_index(identity)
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
                self.assertAlmostEqual(cap.get(cv2.CAP_PROP_FPS), ROAD_FLOW_FPS/step,places=4)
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


def run_check_road_flow():
    unittest.main(defaultTest=['RoadMeasures', 'Replay'], verbosity=2)


if __name__ == "__main__":
    from study_cli import dispatch

    dispatch({
        "check_approach": run_check_approach,
        "check_continuity": run_check_continuity,
        "check_east": run_check_east,
        "check_junction": run_check_junction,
        "check_network": run_check_network,
        "check_playback": run_check_playback,
        "check_road_flow": run_check_road_flow,
    })
