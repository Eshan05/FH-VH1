"""Slow groups on actual section arcs. Candidate centres and visible ends stay separate."""
import numpy as np
import pandas as pd

from network_build import BASE, primary
from network_flow import family
from network_links import FPS, stride
from network_sections import geometry
from road_metrics import DWELL_S, MAX_GAP, MIN_GAP, SLOW_KMH

OFFLINE_CLEARANCE = 1.25
COLUMNS = ("source_frame band ids vehicles rows small_members abreast tail_m head_m "
           "span_m near_start near_end height_sensitive").split()


def eligibility(k, *, retrospective=False):
    """A bad frame may not veto a whole ID. Do not pool across a discontinuity."""
    raw = k.class_name.map(family)
    k["motor_family"] = ""
    k["majority_fraction"] = 0.
    for kind in ("large","motorcycle","tricycle"):
        fraction = raw.eq(kind).groupby(k.piece).transform("mean")
        pick = fraction.gt(.5)
        k.loc[pick,"motor_family"] = kind
        k.loc[pick,"majority_fraction"] = fraction[pick]
    k["old_body"] = raw.eq("large").groupby(k.track_id).transform("all")
    k["body"] = k.motor_family.eq("large")
    k["motor"] = k.motor_family.ne("")
    s = k.groupby(["piece","envelope"]).station_m
    progress = s.transform("max")-s.transform("min")
    k["mobile"] = progress.gt(k.envelope.map({key:b.width for key,b in geometry().items()}))
    can = k.mobile & k.band.ne("") & k.speed_kmh.le(SLOW_KMH)
    reset = ~can | k.piece.ne(k.piece.shift()) | k.band.ne(k.band.shift())
    samples = can.groupby(reset.cumsum()).cumsum()
    k["slow"] = can & ((samples-1)*stride/FPS>=DWELL_S) & k.motor
    if retrospective:
        # Offline only: mark the onset after observing a full uninterrupted dwell.
        run = (reset | k.source_frame.diff().ne(stride)).cumsum()
        duration = (can.groupby(run).transform("sum")-1)*stride/FPS
        elapsed = can.groupby(run).cumsum().sub(1)*stride/FPS
        k["slow"] = can & k.motor & duration.ge(DWELL_S) & (
            elapsed.ge(DWELL_S) | slow_approach(k))
    k["stable_height"] = k.same_1m.eq("same")&k.same_2m.eq("same")


def slow_approach(k):
    """A centred speed can look slow while a vehicle is still braking."""
    n = int(np.ceil(DWELL_S*FPS/stride))
    cut = (k.piece.ne(k.piece.shift()) | k.band.ne(k.band.shift())
           | k.source_frame.diff().ne(stride)).cumsum()
    delta = k.groupby(cut)[["east","north"]].diff(n)
    return np.hypot(delta.east,delta.north).le(SLOW_KMH*n*stride/(3.6*FPS))


def abreast(row,p):
    # Do not infer a longer line from side-by-side small vehicles. Reject
    # near-identical positions, pairs of cars and an arbitrarily wide row.
    if p.station_m-row[0].station_m>=MIN_GAP:
        return False
    for v in row:
        along = p.station_m-v.station_m
        d2 = (p.east-v.east)**2+(p.north-v.north)**2
        if (v.body and p.body) or d2-along**2 < .75**2:
            return False
    return True


def aligned(obs,peers,*,stagger=False):
    rows = []
    for p in obs:
        if rows and p.slow:
            gap = p.station_m-rows[-1][-1].station_m
            if MIN_GAP<=gap<=MAX_GAP:
                rows.append([p])
                continue
            if peers and gap<MIN_GAP and abreast(rows[-1],p):
                rows[-1].append(p)
                continue
            if stagger and gap<MIN_GAP and p.bike and rows[-1][-1].body:
                v=rows[-1][-1]
                lateral2=(p.east-v.east)**2+(p.north-v.north)**2-gap**2
                if lateral2>=.75**2 and len(rows[-1])==2 and rows[-1][0].bike:
                    # Two separated riders can flank the same longer vehicle.
                    first=rows[-1][0]
                    if np.hypot(first.east-p.east,first.north-p.north)>=2.0:
                        rows[-1].append(p)
                        continue
        if len(rows)>=2:
            yield rows
        rows = [[p]] if p.slow else []
    if len(rows)>=2:
        yield rows


def beside_line(obs, clearance):
    """Skip only isolated, unassigned two-wheelers outside the line of slow centres."""
    for i,p in enumerate(obs):
        if 0 < i < len(obs)-1 and not p.band and p.motor_family=="motorcycle":
            a,b = obs[i-1],obs[i+1]
            if a.slow and b.slow and MIN_GAP <= b.station_m-a.station_m <= MAX_GAP:
                u,v = b.east-a.east,b.north-a.north
                distance = abs(u*(p.north-a.north)-v*(p.east-a.east))
                if distance > clearance*np.hypot(u,v):
                    continue
        yield p


def groups(k,which="motor",peers=True,*,clearance=None):
    # Unassigned observations inside the envelope are blockers, not members.
    # Even an unknown family blocks a mixed queue spanning its location.
    hit = k.envelope.ne("")
    if which!="motor":
        hit &= k[which]
    rows = []
    fields = ("source_frame envelope track_id east north station_m body slow stable_height").split()
    if clearance is not None:
        if clearance <= 0:
            raise ValueError("Expected positive lateral clearance")
        fields.extend(["band","motor_family"])
    z = k.loc[hit,fields].sort_values(["source_frame","envelope","station_m","track_id"])
    for (f,key),g in z.groupby(["source_frame","envelope"],sort=False):
        if g.slow.sum()<2:
            continue
        observations = g.itertuples()
        if clearance is not None:
            observations = beside_line(list(observations),clearance)
        for chain in aligned(observations,peers):
            q = [p for row in chain for p in row]
            tail,head = q[0].station_m,q[-1].station_m
            if head-tail<3:
                continue
            rows.append([f,key," ".join(str(p.track_id) for p in q),len(q),len(chain),
                         sum(not p.body for p in q),len(q)-len(chain),tail,head,head-tail,
                         tail<MAX_GAP,geometry()[key].length-head<MAX_GAP,
                         sum(not p.stable_height for p in q)])
    return pd.DataFrame(rows,columns=COLUMNS)


def checked_groups():
    """Exact group membership only. No carried-forward, imputed or scaled body ends."""
    q = pd.read_csv(BASE/"bodies"/"checked.csv")
    main = {v.side:key for key,v in geometry().items() if v.basis=="paint"}
    q["band"] = q.lane.map(main)
    return q.rename(columns={"tail_m":"body_tail_m","head_m":"body_head_m",
                             "status":"body_status","supported":"body_supported"})


def visible(q,clip):
    key = ["source_frame","band","ids"]
    data = checked_groups()
    if clip!=primary:
        data = data.iloc[:0]
    ref = data[key+["centre_m","body_tail_m","body_head_m","visible_m","body_status"]]
    result=q.merge(ref,on=key,how="left",validate="1:1")
    match=result.centre_m.notna()
    if not np.allclose(result.loc[match,"centre_m"], result.loc[match,"span_m"],atol=.001):
        raise ValueError("Control stations differ")
    result["body_status"]=result.body_status.fillna("centres only")
    return result.drop(columns="centre_m")


def annotate(k, q):
    index = pd.MultiIndex.from_frame(k[["source_frame","track_id"]])
    k["queue"] = False
    for row in q.itertuples():
        ids = [int(i) for i in row.ids.split()]
        keys = [(row.source_frame, i) for i in ids]
        ix = index.get_indexer(keys)
        if (len(set(ids))!=row.vehicles or (ix<0).any() or k.loc[ix,"queue"].any()
                or not k.loc[ix,"band"].eq(row.band).all() or not k.loc[ix,"slow"].all()):
            raise ValueError("Invalid membership")
        k.loc[ix,"queue"] = True


def section_times(k,q):
    z = k[k.band.ne("")].copy()
    z["trailing"] = z.speed_basis.eq("trailing")
    z["small"] = z.motor & ~z.body
    index = pd.MultiIndex.from_product([sorted(k.source_frame.unique()),list(geometry())],
                                       names=["source_frame","band"])
    p = z.groupby(index.names).agg(centres=("track_id","size"),speed_n=("speed_kmh","count"),
               median_kmh=("speed_kmh","median"),trailing=("trailing","sum"),
               small=("small","sum"),stable_height=("stable_height","sum"),
               slow=("slow","sum"),queued=("queue","sum")).reindex(index)
    g = q.groupby(index.names).agg(groups=("ids","size"),max_span_m=("span_m","max"),
                                   max_visible_m=("visible_m","max"))
    p = p.join(g)
    for col in ("centres","speed_n","trailing","small","stable_height","slow","queued","groups"):
        p[col] = p[col].fillna(0).astype(int)
    return p.reset_index()


def compare(k, *, clearance=None):
    opts = [("whole ID", "old_body",False),("piece majority","body",False),
            ("all single file","motor",False),("mixed","motor",True)]
    trials = []
    for name,kind,peers in opts:
        q=groups(k,kind,peers,clearance=clearance if peers else None)
        for level,g in q.groupby(q.band.map({i:b.basis for i,b in geometry().items()})):
            trials.append(dict(mode=name,level=level,snapshots=len(g),frames=g.source_frame.nunique(),
                 with_small=int(g.small_members.gt(0).sum()),with_peers=int(g.abreast.gt(0).sum()),
                 member_samples=int(g.vehicles.sum()),max_span_m=g.span_m.max()))
    return q,pd.DataFrame(trials)


if __name__=="__main__":
    from network_build import read,DEST
    from network_sections import attach_sections,height_control
    k,_=read(DEST/str(primary))
    attach_sections(k)
    for h in (1,2):
        k[f"same_{h}m"]=height_control(k,h)
    eligibility(k)
    q,tests=compare(k)
    mixed=visible(q,primary)
    annotate(k,mixed)
    print(tests.round(1).to_string(index=False))
    print(mixed.groupby(["band","body_status"]).size())
    print(k[k.body & ~k.old_body].groupby("track_id").agg({"source_frame":"size","slow":"sum","queue":"sum"}))
    print(mixed[mixed.small_members>0].nlargest(5,"span_m").round(1).to_string(index=False))
