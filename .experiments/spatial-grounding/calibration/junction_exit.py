"""Seek independent heading observations at a one-example branch. No assignment of sides."""
import json
import sys
from junction_paths import original
from junction_boxes import windows,stride
from junction_views import dest,np,pd,cv2,out,images,save,stabilization,transform
from junction_map import line,TO_EN,cal
from junction_transfer import alignment
from junction_video import (W,H,TOP,VH,TEAL,SKY,GOLD,INK,frame_transform,scene,from_frame,
                            dashboard,blend_mat,movie,RATE)
from road_metrics import turn
from approach_edges import width_prior


def unit(x):
    return x/np.linalg.norm(x)


def compass(v):
    return np.degrees(np.arctan2(*v))%360


def axis(p):
    xy = transform(TO_EN,p[['x','y']].values)
    return unit(xy[-1]-xy[0])


def passages(k,path,fraction):
    # Build a search rectangle, NOT an estimate of road width, from the single
    # observed exit. Test other clips for displacement across the same stations.
    a,b = path[['x','y']].values[[0,-1]]
    e = unit(b-a)
    along = (k[['x','y']].values-a)@e
    across = (k[['x','y']].values-a)@np.array([-e[1],e[0]])
    length = np.linalg.norm(b-a)
    ok = (along>=0)&(along<=length)&(abs(across)<=width_prior()*fraction)
    t = k[ok&~k.class_name.isin(['person','bicycle'])].copy()
    t['station'],t['normal'] = along[t.index],across[t.index]
    t = t.sort_values(['piece','source_frame'])
    block = t.piece.ne(t.piece.shift())|t.source_frame.diff().ne(stride)
    for _,g in t.groupby(block.cumsum()):
        if len(g)<4 or g.station.min()>.2*length or g.station.max()<.8*length:
            continue
        ds,dt = g[['station','normal']].values[-1]-g[['station','normal']].values[0]
        if abs(ds)<.6*length or abs(ds)<.7*abs(dt):
            continue
        if (g.station.diff().dropna()*np.sign(ds)<=0).any():
            continue
        yield 'out' if ds>0 else 'in',g


def study():
    k,_,_ = original()
    events = pd.read_csv(out/'movements.csv')
    case, = events[(events.model=='road')&~events.counted&(events.status=='continuous')].itertuples()
    reference = k[k.path_id.eq(case.path_id)]
    path = reference[reference.link.eq(case.destination)&reference.travel.eq('out')]
    if not path.source_frame.diff().dropna().eq(stride).all():
        raise ValueError('Reference fragmented')
    orig = pd.read_csv(out/'headings.csv')
    h, = orig[orig.link.eq(case.origin)&orig.travel.eq('in')].heading_deg
    entry = np.array([np.sin(np.radians(h)),np.cos(np.radians(h))])
    files = [('main','out',path,reference,stabilization())]
    audit = []
    for folder,clip,_ in windows():
        z = pd.read_csv(folder/f'input-{clip}.csv')
        for fraction in (.35,.5,.75):
            for travel,g in passages(z,path,fraction):
                audit.append([clip,g.track_id.iloc[0],travel,fraction,len(g),compass(axis(g)),
                              g.source_frame.iloc[0],g.source_frame.iloc[-1]])
                if fraction==.5:
                    files.append((str(clip),travel,g,z[z.piece==g.piece.iloc[0]],alignment(folder)))
    table = pd.DataFrame(audit,columns='clip track_id travel half_width n course first last'.split())
    table.to_csv(dest/'exit-widths.csv',index=False,float_format='%.5f')
    features,rows = [],[]
    for name,d,g,whole,mats in files:
        u = axis(g)
        cls,angle = turn(entry,u)
        v = dict(clip=name,direction=d,track=int(g.track_id.iloc[0]),course_deg=float(compass(u)),
                 compared_to_original=turn(axis(path),u)[1],movement=cls if d=='out' else None,
                 angle_from_A=angle if d=='out' else None,first=int(g.source_frame.iloc[0]),
                 last=int(g.source_frame.iloc[-1]),observations=len(g))
        rows.append(v)
        features.append(line(g,'branch heading only',**v))
    old = json.loads((out/'network.geojson').read_text())
    layer = dict(type='FeatureCollection',calibration=cal,attribution=old['attribution'],
                 name='Supplementary gate evidence only',features=features)
    (dest/'exit.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))
    summary = pd.DataFrame(rows)
    summary.to_csv(dest/'exit.csv',index=False,float_format='%.5f')
    print(summary.round(1).to_string(index=False))
    print(table.groupby(['half_width','travel']).size().to_dict())
    return files


def video(files,preview):
    enc = None if preview else movie(dest/'side-b.mp4',W,H,RATE)
    rows,count = [],0
    try:
        for clip,d,g,p,mats in files:
            lo,hi = g.source_frame.iloc[[0,-1]]
            q = p[p.source_frame.between(lo-8*stride,hi+4*stride)]
            first,last = q.source_frame.iloc[[0,-1]]
            c = GOLD if clip=='main' else TEAL if d=='out' else SKY
            tr = from_frame(q,c)
            mid = (tr.xy.min(axis=0)+tr.xy.max(axis=0))/2
            mat = frame_transform(*mid,max(610,(np.ptp(tr.xy[:,1])+145)*W/VH))
            start = count
            seq = [(lo+hi)//2] if preview else range(first,last+1,RATE)
            for f,raw in images(seq):
                im = scene(raw,blend_mat(mats,f,first),mat)
                tr.render(im[TOP:TOP+VH],f,mat,True)
                label = ('Original observation' if clip=='main' else
                         'Separate exit' if d=='out' else 'Opposite direction')
                dashboard(im,'Side B    /    '+label,'Source time',f,[
                    ('Track',str(tr.track),c),('Direction','Out of junction' if d=='out' else 'Into junction',c),
                    ('Measured heading',f'{compass(axis(g)):.1f} degrees',INK),
                    ('Exit support','Outbound' if d=='out' else 'Not used',c)])
                if preview:
                    save(dest/f'exit-{clip}-{tr.track}.jpg',im)
                else:
                    enc.stdin.write(im.tobytes())
                count += 1
            rows.append([clip,first,f,start,count-start])
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Exit encoder')
    if not preview:
        pd.DataFrame(rows,columns='clip first last offset frames'.split()).to_csv(dest/'side-b.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    objects = study()
    if '--preview' in sys.argv or '--video' in sys.argv:
        video(objects,'--preview' in sys.argv)
