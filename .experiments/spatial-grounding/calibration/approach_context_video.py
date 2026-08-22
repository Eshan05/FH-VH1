"""Inspection film for the unmarked approaches; keep diagnostic evidence distinct."""
import json
import sys
from approach_views import (np,pd,base,images,save,cv2,S,T,W,H,TO_EN,transform,
                            matrices,stabilization,FPS,cal)
from approach_paths import load, intervals
from approach_verify import border
from approach_video import BG,INK,DARK,BAR,FILL,SUBTLE,dashed,point
from road_draw import titles,text
from road_flow import feature
from road_draw import movie

WIDTH,HEIGHT = 1600,880
SIDE = 'directional context'
SHORT = 'separate tracklet'
LINK = 'recovered link'


def layers():
    k,stride = load()
    k['kind'] = np.where(k.link_basis.eq('surface and motion'),LINK,'observed')
    k['place'] = k.side.fillna('')
    f = pd.read_csv(base/'fringe.csv')
    k = k.merge(f[['source_frame','track_id','fringe']],on=['source_frame','track_id'],
                how='left',validate='1:1')
    if k.fringe.count()!=len(f):
        raise ValueError('Orphan edge row')
    k.loc[k.fringe.notna(),'kind'] = SIDE
    k.loc[k.fringe.notna(),'place'] = k.fringe[k.fringe.notna()]
    pulse = pd.read_csv(base/'earlier-riders.csv')
    pulse['kind'] = 'observed'
    more = pd.read_csv(base/'supplement.csv')
    more['kind'] = SHORT
    early = pd.concat([pulse,more],ignore_index=True)
    early['place'] = early.side.fillna('')
    early['piece'] = early.track_id
    for table in [k,early]:
        if table.duplicated(['source_frame','track_id']).any():
            raise ValueError('Observation collision')
    return early,k,stride


def context(early,k,stride):
    items = []
    for clip,table in [('earlier',early),('replay',k)]:
        t = table[table.kind.ne('observed')].sort_values(['piece','source_frame'])
        for g in intervals(t,stride,['link','kind','place']):
            r = g.iloc[0]
            tags = dict(clip=clip,link=r.link,track_id=int(r.track_id),side=r.place,
                        first_frame=int(r.source_frame),last_frame=int(g.source_frame.iloc[-1]),
                        stride=stride)
            p = transform(TO_EN,g[['x','y']])
            if len(p)>1:
                items.append(feature(r.kind,'LineString',p,**tags))
            else:
                obj = feature(r.kind,'Point',p,**tags)
                obj['geometry']['coordinates'] = obj['geometry']['coordinates'][0]
                items.append(obj)
    attr = json.loads((base/'approaches.geojson').read_text())['attribution']
    layer = dict(type='FeatureCollection',name='additional observations',calibration=cal,
                 attribution=attr,features=items)
    (base/'context.geojson').write_text(json.dumps(layer,allow_nan=False,separators=(',',':')))


def symbol(im,xy,kind,place):
    if kind in (LINK,SHORT):
        x,y = xy
        cv2.rectangle(im,(x-7,y-7),(x+7,y+7),DARK,4,16)
        cv2.rectangle(im,(x-7,y-7),(x+7,y+7),FILL[place],2,16)
    elif kind==SIDE:
        cv2.circle(im,xy,8,DARK,4,16)
        cv2.circle(im,xy,8,FILL[place],2,16)
    else:
        point(im,xy,place)


def frame(raw,mat,stamp,obs,curves,early,progress):
    im = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    road = cv2.warpPerspective(raw,S@T@mat,(W,H))
    overlay = road.copy()
    for curve in curves:
        dashed(overlay,curve,INK,8,1)
    cv2.addWeighted(overlay,.65,road,.35,0,road)
    for r in obs.itertuples():
        symbol(road,(round(r.x),round(r.y)),r.kind,r.place)
    im[118:343] = road[170:395,:1600]
    im[403:823,:1152] = cv2.resize(road[38:388,W-960:],(1152,420),interpolation=cv2.INTER_CUBIC)
    for y in [70,366,862]:
        cv2.line(im,(0,y),(WIDTH,y),BAR,1)
    labels = [text(24,34,'Unmarked approaches',30,INK,bold=True),
              text(438,35,'Earlier traffic' if early else 'Main replay',23,SUBTLE),
              text(1576,35,f'{stamp/FPS:05.1f} s     /     Frame {stamp}',22,INK,'rm',True),
              text(1196,425,'Centre positions',25,INK,bold=True),
              text(1196,635,'Additional evidence',25,INK,bold=True)]
    def figures(key,desc,y,right):
        q = obs[obs.link.eq(key)]
        title = q.place.ne('').sum()
        labels.extend([text(24,y,desc,21,INK,bold=True),
                       text(right,y,f'{title} of {len(q)} with side evidence',19,SUBTLE,'rm')])
    figures('NW-W','NW outbound   \u2190',94,1574)
    figures('SE-E','SE outbound   \u2192',384,1128)
    figures('SE-W','SE inbound   \u2190',842,1128)
    for j,(where,s) in enumerate([('median','Median side'),('outer','Outer side'),('','Unassigned')]):
        y = 480+40*j
        point(im,(1206,y),where,2)
        labels.append(text(1237,y,s,21,FILL[where]))
    cv2.line(im,(1196,597),(1570,597),BAR,1)
    rows = [(SHORT,'Short tracklet')] if early else [(LINK,'Recovered link'),(SIDE,'Outer edge')]
    for i,(kind,desc) in enumerate(rows):
        y = 688+45*i
        symbol(im,(1207,y),kind,'outer')
        labels.extend([text(1237,y,desc,21,INK),text(1569,y,str(obs.kind.eq(kind).sum()),23,INK,'rm',True)])
    labels.extend([text(1196,784,'Side evidence only',19,SUBTLE),
                   text(1196,812,'Not painted lanes',19,SUBTLE)])
    titles(im,labels)
    cv2.line(im,(0,HEIGHT-5),(round(progress*WIDTH),HEIGHT-5),FILL['median'],3)
    return im


def main(preview):
    e,k,stride = layers()
    context(e,k,stride)
    arms = k[k.basis.isin(['streams','geometry'])].link.unique()
    curves = [np.int32(np.rint(p)) for key,p in border().items() if type(key)==tuple and key[0] in arms]
    mats = {**matrices(),**stabilization()}
    writer = None if preview else movie(base/'edge-replay.mp4',WIDTH,HEIGHT,stride)
    try:
        for table,early in [(e,True),(k,False)]:
            frames = sorted(table.source_frame.unique())
            if not np.all(np.diff(frames)==stride):
                raise ValueError('Timeline gap')
            samples = frames if not preview else [frames[len(frames)//2],frames[-1]]
            groups = dict(tuple(table[table.link.isin(arms)].groupby('source_frame')))
            for f,raw in images(samples):
                pane = frame(raw,mats[f],f,groups[f],curves,early,(frames.index(f)+1)/len(frames))
                if preview:
                    save(base/f'edge-{f}.jpg',pane)
                else:
                    writer.stdin.write(pane.tobytes())
            print('Samples',len(samples),flush=True)
    finally:
        if writer:
            writer.stdin.close()
            if writer.wait():
                raise IOError('Video encoder failed')


if __name__=='__main__':
    cv2.setNumThreads(2)
    main('--preview' in sys.argv)
