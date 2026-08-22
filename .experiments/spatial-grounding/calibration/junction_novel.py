"""Test same-arm returns as a new movement. Do not retrain from the test cars."""
from pathlib import Path
import json

from junction_routes import (np,pd,dest,out,FPS,original_lines,new_lines,prototypes,
                             oriented,distance,rank,controls,stress,returns)
from junction_gates import layout
from junction_views import INK,BG,cv2,save,titles,text
from junction_map import line,cal
from approach_views import observations,FIND,links


def survey():
    r = layout()['NW-E']
    x,y,w = r['hi'],r['near'],r['width']
    frames = [f for f in FIND if f/FPS<30 or 69<f/FPS<91]
    cards = []
    for f,im in observations(frames):
        h = im[round(y-w):round(y-w)+230,round(x-w):round(x-w)+420].copy()
        h = cv2.copyMakeBorder(h,26,0,0,0,cv2.BORDER_CONSTANT,value=BG)
        titles(h,[text(8,12,str(round(f/FPS)),16,INK)])
        cards.append(h)
    while len(cards)%4:
        cards.append(np.zeros_like(cards[0]))
    grid = np.vstack([np.hstack(cards[j:j+4]) for j in range(0,len(cards),4)])
    save(dest/'reversal-survey.jpg',cv2.resize(grid,None,fx=.73,fy=.73,interpolation=cv2.INTER_AREA))


def arm(key):
    return 'A' if key=='south' else key.split('-')[0]


def return_evidence(z):
    if arm(z.origin)!=arm(z.destination) or z.origin==z.destination:
        return None
    # The calibrated link ends before the physical curb ends. This checks the
    # excursion beyond the mapped section, not clearance from an obstacle.
    a,b = layout()[z.origin],layout()[z.destination]
    x,y = z.line.T
    s = x*a['sign']
    two = [p[:,0]*a['sign'] for label,p,_ in links() if label in (z.origin,z.destination)]
    mapped_end = max(t.max() for t in two)
    peak = int(np.argmax(s))
    reaches = (s[peak]-mapped_end)/a['width']
    good = (0<peak<len(s)-1 and reaches>.5 and s[peak]-max(s[0],s[-1])>.5*a['width']
            and abs(y[-1]-y[0])>.5*a['width']
            and (y[0]-a['near'])*(y[-1]-b['near'])<0)
    return dict(past_link_widths=float(reaches),peak_frame=int(z.path.source_frame.iloc[peak]),
                passes_return_test=bool(good),span_px=float(abs(y[-1]-y[0])))


def compare(z,train):
    # Use identical shape, scale, trimming and rejection for both galleries.
    library = prototypes(train,(z.clip,z.track))
    bank = {name:[oriented(p.line,161)] for name,p in library.items()}
    stations = distance(z.line)
    rel = stations/stations[-1]
    for cut in (0,.2,.35):
        visible = z.line[(rel>=cut)&(rel<=1-cut)]
        if len(visible)<2:
            yield dict(cut=cut,seen=len(visible),nearest='',correct=False,resolved=False)
            continue
        r = rank(oriented(visible),bank)
        yield dict(cut=cut,seen=len(visible),correct=r['nearest']==z.name,**r)


def evaluate():
    existing = original_lines()
    test = list(new_lines())
    pressure = list(new_lines(stress))
    final = list(new_lines(returns))
    old_controls = [c['line'] for c in controls() if c['query']]
    novel = [z for z in pressure if (m:=return_evidence(z)) and m['passes_return_test']]
    if len(novel)<2:
        raise ValueError('No replicated new route')
    records,points,attempts,layer = [],[],[],[]
    marked = pd.read_csv(Path(__file__).with_name('junction_traversals.csv'))
    for label,passages in [('main',existing),('transfer',test),('outbound',pressure),
                           ('returns',final),('unsupported',old_controls)]:
        for z in passages:
            check = return_evidence(z)
            a,b = z.path.source_frame.iloc[[0,-1]].astype(int)
            key = dict(sample=label,clip=z.clip,track_id=z.track,piece=z.piece,expected=z.name)
            for size,train in [('six',existing),('extended',existing+novel)]:
                for trial in compare(z,train):
                    attempts.append(dict(**key,library=size,**trial))
            if label in ('main','unsupported'):
                continue
            status = 'not marked'
            pick = marked[marked['clip'].eq(int(z.clip))&marked.track_id.eq(z.track)]
            if not pick.empty:
                pair = (pick.from_arm.item(),pick.to_arm.item())
                status = 'consistent' if pair==(arm(z.origin),arm(z.destination)) else 'disagrees'
            row = dict(**key,origin=z.origin,destination=z.destination,entry_frame=a,exit_frame=b,
                       sampled_images=status,same_arm=bool(check))
            if check:
                row.update(check)
            records.append(row)
            layer.append(line(z.path,'supplemental passage',**row))
            p = z.path[['source_frame','track_id','piece','x','y']].copy()
            p['clip'],p['expected'],p['sample'] = z.clip,z.name,label
            points.append(p)
    table = pd.DataFrame(records)
    table['peak_frame'] = table.peak_frame.astype('Int64')
    table.to_csv(dest/'additional.csv',index=False,float_format='%.5f')
    pd.concat(points).to_csv(dest/'additional-samples.csv',index=False,float_format='%.7f')
    old = json.loads((out/'network.geojson').read_text())
    data = dict(type='FeatureCollection',calibration=cal,attribution=old['attribution'],
                name='Separate video checks',features=layer)
    (dest/'additional.geojson').write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    q = pd.DataFrame(attempts)
    q.to_csv(dest/'extension-test.csv',index=False,float_format='%.6f')
    q['mistake'] = q.resolved&~q.correct
    print(table[table.same_arm].round(2).to_string(index=False))
    print(q[q.cut.eq(.2)].groupby(['sample','library']).agg(
        n=('piece','size'),first=('correct','sum'),resolved=('resolved','sum'),
        errors=('mistake','sum')).to_string())
    print(q[q.expected.eq(novel[0].name)&q.cut.eq(.2)][
        ['clip','track_id','library','nearest','resolved','mean_px','margin_px']].round(1).to_string(index=False))


if __name__=='__main__':
    survey()
    evaluate()
