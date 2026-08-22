"""Read-only output and counterexample tests. No detector, downloads or rerender."""
from html.parser import HTMLParser
import json
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from approach_views import S,TO_EN,en,transform
from network_build import BASE,DEST,control,inputs,primary,read
from network_groups import aligned, beside_line
from network_links import A,B,KEY,arms,branch_offsets,junction,recover,stride
from network_motion import signed
from network_movie import highlighted
from network_partial import context_keys,envelope,prefix
from network_sections import geometry
from network_tail import Evidence,endpoints,extension
from road_metrics import distance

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
        from network_groups import slow_approach, DWELL_S, FPS, stride
        n=int(np.ceil(DWELL_S*FPS/stride))
        k=pd.DataFrame(dict(source_frame=np.arange(n+1)*stride,band="a",
                            piece=1,east=np.linspace(0,1,n+1),north=0.))
        self.assertEqual(slow_approach(k).tolist(),[False]*n+[True])
        for col,value in [("east",-5),("band","b"),("piece",2),("source_frame",-stride)]:
            changed=k.copy()
            changed.loc[0,col]=value
            self.assertFalse(slow_approach(changed).any())

    def test_body_offset_requires_two_agreeing_views(self):
        from network_body import bracket_edges, stride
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
        a=next(arms(k,branch_offsets(inputs())))
        e=Evidence(a,primary)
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
        poly=envelope(list(arms(k,branch_offsets(inputs()))))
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
        cls.t=inputs()
        cls.old=contents(BASE,"movements")
        cls.k,cls.info=read(MAIN)
        cls.samples=pd.read_csv(MAP/"samples.csv.gz",low_memory=False)

    def test_preserved_data_and_crossing_brackets(self):
        for c,source in self.t.items():
            k,j=read(DEST/str(c))
            control(source,k,self.old[self.old["clip"]==c],j)
            self.assertTrue(k.groupby("piece").source_frame.diff().dropna().eq(stride).all())
            extra=contents(DEST/str(c),"extensions")
            self.assertTrue(extra.score.ge(.35).all() if "score" in extra else extra.confidence.ge(.35).all())
            self.assertTrue(extra.image_error.le(8).all())
            self.assertTrue(extra.merge(source,on=KEY).empty)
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
        self.assertEqual(len(fresh.merge(self.k,on=KEY+["x","y"])),2)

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
        self.assertEqual(len(conflict.merge(failures,on=KEY)),len(conflict))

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
        q=t.dropna(subset=["before"]).merge(self.k,left_on=["track_id","before"],right_on=KEY)
        self.assertTrue(q.observed_motion.isin(["E","low motion"]).all())


if __name__=="__main__":
    unittest.main()
