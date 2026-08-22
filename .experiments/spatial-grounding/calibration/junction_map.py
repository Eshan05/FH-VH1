"""Serialize measured transition lines, observed context runs and timing on the L4 map."""
import json
from approach_views import transform,TO_EN,cal
from junction_views import dest,out,pd,np,FPS,PPM
from junction_paths import original,legs
from junction_gates import layout,A,unresolved,cross_sections
from road_flow import feature
from road_metrics import distance

def observations(ends,k,e,stride):
    in_leg,out_leg = ends.loc['in'],ends.loc['out']
    # Show the older primary context too when a different, closer observation
    # exists. All extensions must still consist entirely of the same piece.
    origin = int(e.in_stamp) if pd.notna(e.in_stamp) else e.entry_frame
    exit = int(e.out_stamp) if pd.notna(e.out_stamp) else e.exit_frame
    lo,hi = origin-3*stride,exit+3*stride
    if pd.notna(in_leg['first']):
        lo = min(lo,int(in_leg['first']))
    if pd.notna(out_leg['last']):
        hi = max(hi,int(out_leg['last']))
    p = k[k.piece.eq(e.piece)&k.source_frame.between(lo,hi)].copy()
    if not np.array_equal(p.source_frame,np.arange(lo,hi+1,stride)):
        raise ValueError('Discontinuous approach')
    p['phase'] = np.select([p.source_frame<e.entry_frame,p.source_frame.eq(e.entry_frame),
                            p.source_frame.eq(e.exit_frame),p.source_frame>e.exit_frame],
                           ['approach','entry','exit','departure'],'traversal')
    p['route'] = e.origin+' > '+e.destination
    p['turn'] = e.movement
    p['path_m'] = distance(p[['x','y']].values)/PPM
    p['evidence'],p['evidence_basis'] = '',''
    for end,r in ends.iterrows():
        if pd.isna(r.label):
            continue
        ok = p.source_frame.between(r['first'],r['last'])
        if not p.link[ok].eq(r.link).all() or not p.travel[ok].eq(end).all():
            raise ValueError('Crossing arms')
        p.loc[ok,'evidence'] = r.label
        p.loc[ok,'evidence_basis'] = r.basis
    fields = ('track_id piece path_id source_frame time_s class_name phase route turn x y lon lat '
              'path_m state link travel where basis measured_lane evidence evidence_basis').split()
    return p[fields].rename(columns={'state':'source_state','where':'source_side',
                                     'basis':'source_basis'})


def line(g,role,**attrs):
    return feature(role,'LineString',transform(TO_EN,g[['x','y']]),
                   first_frame=int(g.source_frame.iloc[0]),last_frame=int(g.source_frame.iloc[-1]),
                   n=len(g),**attrs)


def bands():
    for arm,r in layout().items():
        a,b = r['near'],r['rim']
        l,h = r['lo']*r['sign'],r['hi']*r['sign']
        xy = np.array([[l,a],[h,a],[h,b],[l,b],[l,a]])
        if arm==A:
            xy = xy[:,::-1]
        yield feature('gate reference','Polygon',transform(TO_EN,xy),
                      link=arm,basis='active 5-95%' if arm==A else 'estimated opening')
        low,high = unresolved(r)
        zone = np.array([[l,low],[h,low],[h,high],[l,high],[l,low]])
        if arm==A:
            zone = zone[:,::-1]
        yield feature('unresolved split','Polygon',transform(TO_EN,zone),link=arm)


def gate_ranges(k,stride,events):
    """Keep all four nearest positions, including weak or out-of-opening cases.

    The envelope varies both the frame and the reference geometry. It is not
    a probability interval. Never fill a missed gate sample from an older one.
    """
    rows = []
    seen = cross_sections(k)
    for e,end,gate,arm,leg in legs(k,events,stride):
        r = layout()[arm]
        refs = [(r['near'],r['rim'],.5),*r['compare'],*r.get('surfaces',[])]
        part = leg.iloc[:4]
        if len(part)!=4 or part.source_frame.iloc[0]!=gate:
            raise ValueError('Incomplete context')
        for i in part.index:
            row = dict(source_frame=int(k.at[i,'source_frame']),piece=e.piece,gate_end=end)
            if i in seen.index:
                if seen.at[i,'gate']!=arm:
                    raise ValueError('Different gate')
                pos = seen.at[i,'across']
                points = [(pos-a)/(b-a) for a,b,_ in refs]
                row.update(opening_min=min(points),opening_max=max(points),
                           split_min=seen.at[i,'low'],split_max=seen.at[i,'high'])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    k,stride,events = original()
    bounds = gate_ranges(k,stride,events)
    old = json.loads((out/'network.geojson').read_text())
    references = {'estimated link','lane','painted edge','side approach'}
    items = [z for z in old['features'] if z['properties']['role'] in references]
    items.extend(bands())
    ends = pd.read_csv(dest/'endpoints.csv')
    shapes = pd.read_csv(dest/'shapes.csv')
    shape = shapes[shapes['set'].eq('main')&shapes.method.eq('direction')&shapes.cut.eq(.2)].set_index('piece')
    audit = pd.read_csv(dest/'patch-check.csv')
    audit['interval'] = np.select([
        audit.disagreement_px.le(8),
        audit.disagreement_px.gt(8)&(audit.raw_px.le(8)|audit.fg_px.le(8)),
        audit.disagreement_px.gt(8),
        audit.raw_px.le(8)|audit.fg_px.le(8)],
        ['flow','conflict, patch supports','conflict','patch only'],'no check')
    groups,summary = [],[]
    for e in events.itertuples():
        g = ends[ends.piece.eq(e.piece)&ends.entry_frame.eq(e.entry_frame)].set_index('end')
        p = observations(g,k,e,stride)
        motion = audit[audit.piece.eq(e.piece)&audit.source_frame.between(
            e.entry_frame-3*stride,e.exit_frame+2*stride)]
        p = p.merge(motion[['source_frame','next_frame','interval']],on='source_frame',
                    how='left',validate='one_to_one')
        groups.append(p)
        a,b = g.loc['in'],g.loc['out']
        q = p[p.source_frame.between(e.entry_frame,e.exit_frame)]
        h = shape.loc[e.piece]
        age = g.age_s.max() if g.label.notna().all() else None
        tag = dict(track_id=e.track_id,piece=e.piece,path_id=e.path_id,origin=e.origin,
                   destination=e.destination,movement=e.movement,entry_frame=e.entry_frame,
                   exit_frame=e.exit_frame,stride=stride)
        stats = dict(**tag,seconds=(e.exit_frame-e.entry_frame)/FPS,
                     observed_m=float(q.path_m.iloc[-1]-q.path_m.iloc[0]),
                     baseline_both=pd.notna(e.in_label) and pd.notna(e.out_label),
                     both=age is not None,at_gates=bool(age==0),
                     recent=bool(age is not None and age<=1),shape_nearest=h.nearest,
                     shape_clear=bool(h.resolved),shape_margin_px=float(h.margin_px),
                     motion_intervals=len(motion),
                     motion_conflicts=int(motion.interval.str.startswith('conflict').sum()),
                     motion_unconfirmed=int(motion.interval.isin(['no check','conflict']).sum()))
        for end,r in g.iterrows():
            for key in ['label','basis','age_s','reason','stamp']:
                v = r[key]
                if key=='stamp' and pd.notna(v):
                    v = int(v)
                stats[end+'_'+key] = None if pd.isna(v) else v
            band = bounds[bounds.piece.eq(e.piece)&bounds.gate_end.eq(end)]
            n = int(band.opening_min.notna().sum())
            stats[end+'_opening_samples'] = n
            stats[end+'_opening_min'] = float(band.opening_min.min()) if n==4 else None
            stats[end+'_opening_max'] = float(band.opening_max.max()) if n==4 else None
            if pd.notna(r.label):
                used = p[p.source_frame.between(r['first'],r['last'])]
                items.append(line(used,'stable evidence',**tag,end=end,label=r.label,
                                  basis=r.basis,age_s=float(r.age_s)))
        summary.append(stats)
        items.append(line(q,'observed crossing',**stats))
        items.append(line(p,'with approaches',**tag))
    frame = pd.concat(groups,ignore_index=True)
    frame = frame.merge(bounds,on=['source_frame','piece'],how='left',validate='one_to_one')
    if frame.gate_end.count()!=len(bounds):
        raise ValueError('Missing reference ranges')
    frame['next_frame'] = frame.next_frame.astype('Int64')
    frame.to_csv(dest/'samples.csv',index=False,float_format='%.8f')
    result = pd.DataFrame(summary)
    for field in ['in_stamp','out_stamp']:
        result[field] = result[field].astype('Int64')
    result.to_csv(dest/'transitions.csv',index=False,float_format='%.5f')
    layer = dict(type='FeatureCollection',name='Observed junction transitions',
                 calibration=cal,attribution=old['attribution'],features=items)
    (dest/'junction.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))
    print('Source positions',len(frame),'features',len(items))
    print(result.groupby(['origin','destination'])[
          ['baseline_both','both','recent','at_gates','shape_clear']].sum().to_string())
    print(frame.interval.value_counts().to_dict())


if __name__=='__main__':
    main()
