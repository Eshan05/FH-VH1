"""Conservative continuation at a free track end. No interpolation, gap filling or ID joins."""
from collections import defaultdict

import numpy as np
import pandas as pd

from network_flow import CACHE, centres, family
from network_links import (KEY, arms, assign_pieces, branch_offsets, inputs, stride,
                           width_prior)

CLEARANCE = 24
HIT = 10
HISTORY = 4


def within(a, b):
    return np.hypot(a.x-b.x,a.y-b.y)


class Evidence:
    def __init__(self, arm, clip):
        self.arm = arm
        c = centres(arm.name,clip)
        c["s"],c["r"] = arm.local(c)
        self.crops = defaultdict(list)
        for r in c[c.r.abs()<arm.half].itertuples():
            self.crops[r.source_frame].append(r)
        d = pd.read_csv(CACHE/f"flow-{arm.name}-{clip}.csv")
        self.flow = {(v.source_frame,v.box,v.sign): v for v in d.itertuples()}

    def anchor(self, r, kind):
        hits = [c for c in self.crops[r.source_frame] if c.family == kind and within(c,r)<=HIT]
        return hits[0] if len(hits)==1 else None

    def verify(self, a, b, step):
        """Look up both directions of the raw-image test on the proposed centres."""
        residual = []
        for p,q,sign in ((a,b,step),(b,a,-step)):
            r = self.flow.get((p.source_frame,p.box,sign))
            if r is None:
                continue
            for dx,dy in ((r.dx,r.dy),(r.u,r.v)):
                if np.isfinite(dx):
                    residual.append(np.hypot(p.x+dx-q.x,p.y+dy-q.y))
        return min(residual, default=np.inf)

    def propose(self, context, step, occupied, limit=None, check=True):
        kind = family(context[-1].class_name)
        if sum(family(r.class_name)==kind for r in context)<HISTORY-1:
            return [], "class"
        anchors = [self.anchor(r,kind) for r in context]
        a = anchors[-1]
        if a is None or sum(b is not None for b in anchors)<HISTORY-1:
            return [], "overlap"
        xy = [np.array([r.x,r.y]) for r in context]
        result = []
        while limit is None or len(result)<limit:
            f = a.source_frame+step*stride
            velocity = np.median(np.diff(xy[-HISTORY:],axis=0),axis=0)
            x,y = xy[-1]+velocity
            hits = [c for c in self.crops[f] if c.family==kind and np.hypot(c.x-x,c.y-y)<=14]
            if len(hits)!=1:
                return result, "ambiguous" if hits else "no centre"
            b = hits[0]
            if b.s-a.s < -2 or b.s < context[-1].s-2:
                return result, "reverse"
            if any(within(b,c)<=CLEARANCE for c in occupied.get(f,())):
                return result, "occupied"
            error = self.verify(a,b,step)
            if check and error>8:
                return result, "image"
            xy.append(np.array([b.x,b.y]))
            result.append((b,error))
            a = b
        return result,"limit"


def endpoints(t, arm, hide=0):
    """Each direction gets only the piece touching the global end of this ID."""
    z = t.copy()
    z["s"],z["r"] = arm.local(t)
    for step in (-1,1):
        h = z if step==1 else z.iloc[::-1]
        ends = h.groupby("track_id",sort=False).tail(HISTORY+hide)
        for tid,g in ends.groupby("track_id",sort=False):
            if len(g)<HISTORY+hide or g.piece.nunique()!=1:
                continue
            q = list(g.itertuples())
            a,b = q[0],q[HISTORY-1]
            if not (-.55*width_prior()<=b.s<2.5*width_prior() and abs(b.r)<arm.half):
                continue
            if b.s-a.s < .10*width_prior() or abs(b.r-a.r)>1.2*(b.s-a.s):
                continue
            yield tid,step,q[:HISTORY],q[HISTORY:]


def extension(t, evidence, hide=0, check=True):
    occ = defaultdict(list)
    for c in t[["source_frame","x","y","track_id"]].itertuples():
        occ[c.source_frame].append(c)
    plans = []
    candidates = defaultdict(list)
    for tid,sign,ctx,targets in endpoints(t,evidence.arm,hide):
        taken = occ
        if targets:
            taken = {r.source_frame:[p for p in occ[r.source_frame] if p.track_id!=tid] for r in targets}
        seq,stop = evidence.propose(ctx,sign,taken,hide or None,check)
        for p,_ in seq:
            candidates[p.source_frame].append((tid,p))
        plans.append((tid,sign,ctx,targets,seq,stop))

    rows = []
    audit = []
    for tid,sign,ctx,targets,proposed,reason in plans:
        last = ctx[-1]
        ok = []
        for p,error in proposed:
            if any(t!=tid and within(p,b)<=CLEARANCE for t,b in candidates[p.source_frame]):
                reason = "contested"
                break
            ok.append((p,error))
        if len(ok)<2 or ok[-1][0].s-last.s<.075*width_prior():
            ok = []
        for i,(p,error) in enumerate(ok):
            rows.append(dict(clip=last.clip, track_id=tid, source_frame=p.source_frame,
                             x=p.x,y=p.y, class_name=p.kind, detector_class=p.kind,
                             source="detector", stage="arm crop", confidence=p.score,
                             box=p.box, roi_px=p.roi_px, image_error=error,
                             step=sign,anchor_frame=last.source_frame,
                             hidden_error=within(p,targets[i]) if targets else np.nan))
        audit.append(dict(clip=last.clip,track_id=tid,step=sign,anchor=last.source_frame,
                          class_name=last.class_name,offered=len(proposed),accepted=len(ok),stop=reason))
    return pd.DataFrame(rows),pd.DataFrame(audit)


def extend(t, evidence):
    extra, trace = extension(t,evidence)
    if not len(extra):
        return t.copy(),extra,trace
    if not t.merge(extra,how="inner",on=KEY).empty:
        raise ValueError("Would replace observations")
    fields = [c for c in extra if c in t]
    joined = assign_pieces(pd.concat([t,extra[fields]],ignore_index=True))
    if joined.piece.nunique()!=t.piece.nunique():
        raise ValueError("Would join across a gap or add a free ID")
    return joined,extra,trace


if __name__=="__main__":
    tables = inputs()
    votes = branch_offsets(tables)
    for clip,t in tables.items():
        evidence = Evidence(next(arms(t,votes)),clip)
        for hidden in (3,0):
            for enabled in (False,True):
                e,trace = extension(t,evidence,hidden,enabled)
                print(clip,"hide",hidden,"flow",enabled,len(trace),len(e),
                      e.track_id.nunique() if len(e) else 0,
                      int(e.roi_px.lt(0).sum()) if len(e) else 0,
                      round(e.hidden_error.max(),2) if len(e) and hidden else "-")
                if clip==330 and not hidden and enabled:
                    print(trace.groupby("stop").size().to_dict())
                    print(e.groupby("track_id").size().to_dict())
