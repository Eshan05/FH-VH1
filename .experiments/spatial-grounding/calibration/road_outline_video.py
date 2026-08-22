"""Close-up of a single slow group; original footage, no generated positions."""
import sys
from road_draw import (View, np, pd, cv2, text, titles, line, pixels, movie, images,
                       out, INK, LIGHT, BG, GOLD, T)
from road_metrics import along

W, H = 1280, 760
BODY = (206,242,100)


def guide(view, peak):
    line = view.lanes[peak.lane]
    centre = along(line,[(peak.rear_m+peak.front_m)/2])[0]
    a = line[-1]-line[0]
    a = a/np.linalg.norm(a)
    p = np.eye(3)
    p[:2,:2] = np.array([a, [a[1],-a[0]]]) * W / (peak.visible_span_m+11)
    p[:2,2] = [W/2,241] - p[:2,:2]@centre
    return p


def draw(view,proj,row,sample,raw_frame,raw):
    panel = np.full((H,W,3),BG,np.uint8)
    crop = cv2.warpPerspective(raw,proj@T@view.mats[raw_frame],(W,450))
    arc = view.lanes[row.lane]
    g = view.by_frame[sample].set_index('track_id').loc[list(map(int,row.ids.split()))]
    pts = pixels(proj,g[['east','north']].to_numpy())
    x1,x2 = pts[[0,-1],0]
    # Data update only on source observations, not on the intervening video frames.
    def bracket(lo,hi,y,colour):
        line(crop,np.int32([[lo,y],[hi,y]]),colour,4)
        for x in (lo,hi):
            line(crop,np.int32([[x,y-9],[x,y+9]]),colour,3)
    has_ends = row.status == 'estimated'
    if has_ends:
        rear, front = pixels(proj,along(arc,[row.rear_m,row.front_m]))[:,0]
        bracket(rear,front,76,BODY)
        for i,x in [(0,rear),(-1,front)]:
            y = pts[i,1]
            line(crop,np.int32([[x,92],[x,y-54]]),BODY,1)
            line(crop,np.int32([[x,y-45],[x,y+45]]),BODY,3)
    for x,y in pts:
        cv2.circle(crop,(x,y),8,BG,-1,16)
        cv2.circle(crop,(x,y),5,GOLD,-1,16)
    for x,y in pts[[0,-1]]:
        line(crop,np.int32([[x,y+15],[x,365]]),GOLD,1)
    bracket(x1,x2,383,GOLD)
    panel[78:528] = crop
    support = ''
    if g.speed_basis.eq('trailing').any():
        support = '   /   trailing speed'
    labels = [text(24,38,f'Slow group    /    {row.lane.title()} lane    /    {len(g)} vehicles{support}',27,INK,bold=True),
              text(W-24,38,f'0.5x replay    /    Sample {sample}',22,LIGHT,'rm'),
              text(24,577,'Vehicle centres',23,GOLD,bold=True),
              text(246,577,f'{row.centres_m:.1f} m',31,GOLD,bold=True),
              text(475,577,'Visible body span',23,BODY,bold=True),
              text(727,577,f'{row.visible_span_m:.1f} m' if has_ends else 'Uncertain',31,BODY,bold=True),
              text(W-24,577,f"Road fit: {view.scale['road']:.1f} m",22,LIGHT,'rm')]
    cv2.line(panel,(24,621),(W-24,621),(72,68,64),1)
    labels.append(text(24,658,'Same vehicles at each height, without reapplying the speed threshold',21,LIGHT))
    for x, name in zip([24,452,894],['relative','road','terrain']):
        height = view.scale[name]
        length = row.visible_span_m * height / view.scale['road']
        value = f'{length:.1f} m' if has_ends else 'No estimate'
        labels.append(text(x,709,f'{height:.1f} m height    /    {value}',24,BODY if name=='road' else INK,bold=True))
    titles(panel,labels)
    return panel


def render(preview):
    view = View()
    rows = pd.read_csv(out/'outlines.csv').query("model == 'road'")
    peak = rows.loc[rows.visible_span_m.idxmax()]
    proj = guide(view, peak)
    s = view.stride
    samples = np.arange(peak.source_frame-10*s,peak.source_frame+4*s,s)
    relevant = rows[rows.lane.eq(peak.lane) & rows.source_frame.isin(samples)]
    # Follow the group with the greatest overlap with the peak; never bridge a hole.
    reference = set(peak.ids.split())
    best = {}
    for f,g in relevant.groupby('source_frame'):
        scored = [(len(set(r.ids.split()) & reference),r) for r in g.itertuples()]
        score, chosen = max(scored,key=lambda x:x[0])
        if score:
            best[f] = chosen
    if len(best) != len(samples):
        raise ValueError('The focus group is not present throughout this window')
    frames = [samples[2],peak.source_frame,samples[-1]] if preview else range(samples[0],samples[-1]+s)
    enc = None if preview else movie(out/'visible-span.mp4',W,H,2)
    try:
        for f,raw in images(frames):
            t = f - (f-samples[0])%s
            panel = draw(view,proj,best[t],t,f,raw)
            if preview:
                if not cv2.imwrite(str(out/f'visible-span-{t}.jpg'),panel):
                    raise IOError(t)
            else:
                enc.stdin.write(panel.tobytes())
    finally:
        if enc:
            enc.stdin.close()
            if enc.wait()!=0:
                raise IOError('Encoding failed')
    print(len(frames),'frames',len(samples),'observations')


if __name__ == '__main__':
    cv2.setNumThreads(3)
    render('--preview' in sys.argv)
