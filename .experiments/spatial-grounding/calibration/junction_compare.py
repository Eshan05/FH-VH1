"""Check rerun passages by time and geometry. Never assume IDs survive reassociation."""
import json
from approach_transfer import project
from junction_transfer import alignment
from junction_views import out
from junction_boxes import trial,windows,stress,returns,stride,np,pd
from junction_routes import new_lines,original_lines
from junction_novel import compare,return_evidence,cal,line


def prepare():
    changed = pd.read_csv(trial/'tracks.csv')
    for folder,clip,seq in windows():
        orig = pd.read_csv(folder/f'input-{clip}.csv')
        riders = orig[orig.track_id.ge(10000)]
        source = changed[(changed['clip']==clip)&changed.class_name.ne('motorcycle')]
        if source.track_id.max()>=10000:
            raise ValueError('ID collision')
        z = project(source,alignment(folder)).drop(columns='link')
        t = pd.concat([z,riders[z.columns]]).sort_values(['track_id','source_frame']).reset_index(drop=True)
        t['piece'] = (t.track_id.ne(t.track_id.shift())|t.source_frame.diff().ne(stride)).cumsum()
        if t.duplicated(['track_id','source_frame']).any() or set(t.source_frame)!=set(seq):
            raise ValueError('Invalid replay')
        t.to_csv(trial/f'input-{clip}.csv',index=False)


def pair(p,q):
    if p.clip!=q.clip:
        return None
    shared,i,j = np.intersect1d(p.path.source_frame,q.path.source_frame,return_indices=True)
    if len(shared)<.8*max(len(p.path),len(q.path)):
        return None
    err = np.linalg.norm(p.line[i]-q.line[j],axis=1)
    if np.median(err)>8:
        return None
    return dict(common=len(shared),median=float(np.median(err)),maximum=float(np.max(err)))


def matches(old,new):
    seen = set()
    for p in old:
        choices = [(i,m) for i,q in enumerate(new) if (m:=pair(p,q)) is not None]
        if not choices:
            yield p,None,'lost',{}
            continue
        if len(choices)>1 or choices[0][0] in seen:
            raise ValueError('Ambiguous match: check raw images')
        i,m = choices[0]
        seen.add(i)
        q = new[i]
        exact = m['maximum']<1e-5 and m['common']==len(p.line)==len(q.line) and p.name==q.name
        yield p,q,('same' if exact else 'changed'),m
    for i,q in enumerate(new):
        if i not in seen:
            yield None,q,'new',{}


def table():
    # Same periods, gallery and selection as the raw control. Matched passages
    # never enter the novelty gallery, even if the track numbers have changed.
    old,new = [],[]
    for folder in [None,stress,returns]:
        old.extend(new_lines(folder))
        new.extend(new_lines(folder,alternate=trial))
    bank = original_lines()
    extended = bank+[z for z in new_lines(stress) if (return_evidence(z) or {}).get('passes_return_test')]
    rows,probes,features = [],[],[]
    for p,q,status,m in matches(old,new):
        clip = int((p or q).clip)
        row = dict(clip=clip,status=status,old_id=p.track if p else None,new_id=q.track if q else None,
                   old_arm_pair=p.name if p else None,new_arm_pair=q.name if q else None,**m)
        if status=='new' or status=='changed':
            key = dict(clip=clip,track_id=q.track,piece=q.piece,expected=q.name,
                       entry_frame=int(q.path.source_frame.iloc[0]),exit_frame=int(q.path.source_frame.iloc[-1]))
            check = return_evidence(q) or {}
            for mode,library in [('six',bank),('extended',extended)]:
                for result in compare(q,library):
                    probes.append(dict(**key,library=mode,**result))
            features.append(line(q.path,'alternative passage',**key,**check))
            row.update(key,**check)
        rows.append(row)
    r = pd.DataFrame(rows)
    for column in ('old_id','new_id','track_id','piece','entry_frame','exit_frame','peak_frame','common'):
        if column in r:
            r[column] = r[column].astype('Int64')
    r.to_csv(trial/'crossings.csv',index=False,float_format='%.8f')
    z = pd.DataFrame(probes)
    z.to_csv(trial/'tested.csv',index=False,float_format='%.5f')
    old_map = json.loads((out/'network.geojson').read_text())
    layer = dict(type='FeatureCollection',calibration=cal,attribution=old_map['attribution'],
                 name='Alternative input only',features=features)
    (trial/'changes.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))
    print(pd.crosstab(r['clip'],r.status).to_string())
    print(r[r.status!='same'].round(3).to_string(index=False))
    if len(z):
        print(z[z.cut.eq(.2)][['library','track_id','nearest','mean_px','margin_px','resolved']].round(1).to_string(index=False))


if __name__=='__main__':
    prepare()
    table()
