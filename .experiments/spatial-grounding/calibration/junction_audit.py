"""Keep the four old exclusions separate. Re-detections are labelled in all exports."""
import json
import sys
from junction_paths import original
from junction_holes import here,other,dataset
from junction_map import line,feature,TO_EN,transform,cal
from junction_transfer import stride
from junction_video import (np,pd,cv2,images,stabilization,from_frame,scene,frame_transform,
                            save,movie,dest,TOP,VH,W,H,RATE,TEAL,GOLD,INK,SKY,BG,LIGHT,
                            titles,text,dashboard,pixels)
from junction_views import out,S,T
from junction_novel import compare,original_lines
from junction_routes import Passage


def audit():
    k,dt,_ = original()
    m = pd.read_csv(out/'movements.csv')
    table = pd.read_csv(here/'results.csv')
    table = table[table['sample'].eq('gap')&table.trial.eq('actual')]
    exits = pd.read_csv(dest/'exit.csv')
    gallery = original_lines()
    features,decisions,samples = [],[],[]
    for r in m[m.model.eq('road')&~m.counted].itertuples():
        p = k[k.path_id.eq(r.path_id)&k.source_frame.between(
            r.entry_frame,r.exit_frame)][['source_frame','track_id','path_id','piece','x','y']].copy()
        p['source'] = 'original'
        z = table[table.track_id.eq(r.track_id)]
        why = 'no independent exit'
        if r.status=='gap':
            times = set(range(r.entry_frame,r.exit_frame+1,dt))-set(p.source_frame)
            if times!=set(z.source_frame) or not times:
                raise ValueError('Missing frame list changed')
            allow = z.accepted.all()
            why = 'new detections' if allow else 'weak detections only'
            if allow:
                append = z[['source_frame','track_id','x','y','score']].assign(
                    source='redetected',path_id=r.path_id,piece=np.nan)
                p = pd.concat([p,append],ignore_index=True).sort_values('source_frame')
        else:
            corroboration = exits[exits['clip'].ne('main')&exits.direction.eq('out')]
            allow = len(corroboration)>0 and corroboration.movement.eq(r.movement).all()
            if allow:
                why = 'separate exit heading'
        details = dict(track_id=int(r.track_id),path_id=int(r.path_id),origin=r.origin,
                       destination=r.destination,entry_frame=int(r.entry_frame),exit_frame=int(r.exit_frame),
                       old_status=r.status,additional_basis=why,originally_counted=False)
        vote = {}
        if allow:
            if (p.source_frame.diff().dropna()!=dt).any():
                raise ValueError('Gap in evidence')
            probe = Passage('supplement',-1,r.track_id,r.origin,r.destination,p)
            middle, = [row for row in compare(probe,gallery) if row['cut']==.2]
            vote = dict(nearest=middle['nearest'],shape_clear=bool(middle['resolved']),
                        shape_agrees=bool(middle['correct']))
            features.append(line(p,'supplementary evidence',**details,**vote))
            samples.append(p)
            for item in z.itertuples():
                xy = transform(TO_EN,np.array([[item.x,item.y]]))[0]
                features.append(feature('new source detection','Point',xy,track_id=int(r.track_id),
                                        source_frame=int(item.source_frame),score=float(item.score)))
        decisions.append(dict(**details,additional_passage=bool(allow),**vote))
    data = pd.DataFrame(decisions)
    print(data.to_string(index=False))
    data.to_csv(dest/'exclusion-audit.csv',index=False)
    frames = pd.concat(samples,ignore_index=True)
    frames['piece'] = frames.piece.astype('Int64')
    frames.to_csv(dest/'supplement.csv',index=False,float_format='%.8f')
    layer = dict(type='FeatureCollection',calibration=cal,name='Separate checks, outside original 30',
                 attribution=json.loads((out/'network.geojson').read_text())['attribution'],features=features)
    (dest/'supplement.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))


def panels(folder=here):
    z = pd.read_csv(folder/'results.csv')
    rows = pd.read_csv(folder/'cases.csv')
    if folder==other:
        # Surface every abstention plus the least accurate accepted position.
        actual = z[z.trial.eq('actual')]
        worst = actual[actual.accepted].nlargest(1,'heldout_error_px')
        missed = actual[~actual.accepted|actual.case.isin(worst.case)]
    else:
        missed = z[z['sample'].eq('gap')|z.case.isin(z[z.trial.eq('swapped')&z.whole].case)]
    rows = rows[rows.case.isin(missed.case)&rows.trial.eq('actual')].sort_values('first')
    width,height = 328,214
    board = np.full((len(rows)*(height+34),4*width,3),BG,'uint8')
    labels = []
    mats = dataset(folder)[1] if folder==other else stabilization()
    for i,r in enumerate(rows.itertuples()):
        mid = [(r.x0+r.x1)*.5,(r.y0+r.y1)*.5]
        mat = np.array([[2,0,width/2-2*mid[0]],[0,2,height/2-2*mid[1]],[0,0,1.]])
        times = [r.first,*range(r.first+stride,r.last,stride),r.last]
        if len(times)==3:
            times.append(r.last+stride)
        for j,(f,raw) in enumerate(images(times)):
            x,y = width*j,(height+34)*i
            board[y+34:y+34+height,x:x+width] = cv2.warpPerspective(raw,mat@S@T@mats[f],(width,height))
            hold = r.first<f<r.last
            status = ('Missing' if r.sample=='gap' else 'Masked') if hold else 'Context'
            if hold and folder==other:
                sample = missed[missed.case.eq(r.case)&missed.source_frame.eq(f)].iloc[0]
                status = (f'Kept   {sample.heldout_error_px:.1f} px' if sample.accepted
                          else 'Withheld')
            labels.extend([text(x+9,y+17,f'ID {r.track_id}    {f}',17,INK),
                           text(x+width-10,y+17,status,16,GOLD if hold else LIGHT,'rm')])
    titles(board,labels)
    save(folder/('heldout-issues.jpg' if folder==other else 'gaps.jpg'),board)


def render(preview):
    k,_,_ = original()
    mats = stabilization()
    t = pd.read_csv(here/'results.csv')
    t = t[t['sample'].eq('gap')&t.trial.eq('actual')]
    enc = None if preview else movie(dest/'gaps.mp4',W,H,RATE)
    records,n = [],0
    try:
        for track,g in t.groupby('track_id',sort=False):
            g = g.sort_values('source_frame')
            a,b = g.source_frame.iloc[[0,-1]]
            old = k[k.track_id.eq(track)&k.source_frame.between(a-12*stride,b+12*stride)]
            complete = g.accepted.all()
            if complete:
                raw_points = pd.concat([old[['source_frame','track_id','x','y']],
                                        g[['source_frame','track_id','x','y']]])
                traces = [from_frame(raw_points,TEAL)]
            else:
                traces = [from_frame(q,SKY) for _,q in old.groupby('piece')]
            xy = old[['x','y']].values
            mid = (xy.min(axis=0)+xy.max(axis=0))*.5
            dx,dy = np.ptp(xy,axis=0)
            mat = frame_transform(*mid,max(430,dx+155,(dy+115)*W/VH))
            begin,end = old.source_frame.iloc[[0,-1]]
            start = n
            for f,raw in images(list(g.source_frame) if preview else range(begin,end+1,RATE)):
                im = scene(raw,mats[f],mat)
                view = im[TOP:TOP+VH]
                for tr in traces:
                    tr.render(view,f,mat,True)
                for rec in g.itertuples():
                    if f>=rec.source_frame and (complete or f==rec.source_frame):
                        pixel = pixels(mat,[[rec.x,rec.y]])[0]
                        cv2.circle(view,pixel,12,BG,6,16)
                        cv2.circle(view,pixel,12,GOLD,3,16)
                status = 'New detection' if complete else 'Below threshold'
                dashboard(im,f'Gap check    /    Track {track}','Source frame '+str(f),f,[
                    ('Missing at',' + '.join(str(t) for t in g.source_frame),GOLD),
                    ('Detector score',' + '.join(f'{s:.3f}' for s in g.score),INK),
                    ('Image evidence',status,TEAL if complete else GOLD),
                    ('Supplement only','Supported' if complete else 'Left open',TEAL if complete else GOLD)])
                if preview:
                    save(here/f'frame-{f}.jpg',im)
                else:
                    enc.stdin.write(im.tobytes())
                n += 1
            records.append([track,begin,f,start,n-start])
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError('Gap encoder')
    if not preview:
        pd.DataFrame(records,columns='track_id first last offset frames'.split()).to_csv(dest/'gaps.csv',index=False)


if __name__=='__main__':
    cv2.setNumThreads(2)
    if '--video' in sys.argv:
        render(False)
    elif '--diagnostics' in sys.argv:
        panels(other)
    else:
        audit()
        panels()
        render(True)
