"""Independent pavement views and inspection crops at the fixed L4 camera solution."""
import os
os.environ.setdefault('OPENCV_FFMPEG_THREADS', '2')

from road_draw import images, pixels, BG, titles, text, INK, LIGHT
from road_strips import (cv2, np, pd, out, repo, cal, stabilization, model, T, en, ll,
                         strip_matrix, transform, features, lanes)
from road_metrics import FPS

base = out.parent / 'approach-flow'
PPM = 16
S, W, H = strip_matrix(PPM)
TO_EN = np.linalg.inv(S)
# Sample different signal phases outside both the original 30 s replay and pulse120.
WINDOWS = [(5, 55), (60, 110), (135, 185), (195, 245), (260, 310), (365, 395)]
FIND = [int(round(t*FPS)) for start, stop in WINDOWS for t in range(start, stop, 2)]
PULSE = repo / 'artifacts/l3/pulse120/kinematics.csv'
REPLAY = out / 'positions.csv'


def links():
    for f in features:
        if f['properties']['role'] == 'estimated link':
            p = en(f['geometry']['coordinates'][0][:-1])
            a, b = np.split(transform(S @ model, p), 2)
            yield f['properties']['link'], a, b[::-1]


def interp(points, x):
    u, v = points[np.argsort(points[:, 0])].T
    return np.interp(x, u, v, left=np.nan, right=np.nan)


def save(path, im):
    if not cv2.imwrite(str(path), im):
        raise IOError(path)


def reduced(raw):
    return cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), (1920,1080),
                      interpolation=cv2.INTER_AREA)


def register(frames):
    from elevation_video import motion
    ref = reduced(next(images([cal['reference_frame']]))[1])
    mask = np.full_like(ref, 255)
    half = np.diag([.5,.5,1.]) @ np.linalg.inv(S @ T)
    for name, a, b in links():
        cv2.fillPoly(mask, [pixels(half, np.vstack([a, b[::-1]]))], 0)
    mask = cv2.erode(mask, np.ones((41,41),np.uint8))
    fixed = cv2.goodFeaturesToTrack(ref, maxCorners=2500, qualityLevel=.01,
                                   minDistance=9, mask=mask)
    for f, raw in images(frames):
        mat, n, residual = motion(ref, reduced(raw), fixed)
        if n < 250 or residual > 1.:
            raise ValueError(f'{f}: unstable transfer, {n} features, {residual} px')
        yield f, raw, np.linalg.inv(mat), n, residual


def cache():
    dest = base / 'observations'
    dest.mkdir(parents=True, exist_ok=True)
    target = base / 'alignment.csv'
    prev = pd.read_csv(target) if target.exists() else pd.DataFrame(columns=['source_frame'])
    records = prev.to_dict('records')
    found = set(prev.source_frame)
    pulse = set(pd.read_csv(PULSE).source_frame)
    needed = (pulse | set(FIND)) - found
    for i, (f, raw, mat, n, err) in enumerate(register(needed) if needed else ()):
        if f not in pulse:
            im = cv2.warpPerspective(raw, S @ T @ mat, (W, H))
            save(dest / f'{f}.jpg', im)
        records.append(dict(source_frame=f, inliers=n, residual_px=err,
                            **{f'h{k}': z for k,z in enumerate(mat.ravel())}))
        if i % 20 == 0:
            pd.DataFrame(records).to_csv(target, index=False)
            print('Frame', f, n, round(err, 3), flush=True)
    frame = pd.DataFrame(records).sort_values('source_frame')
    frame.to_csv(target, index=False)
    print('Registration:', len(frame), 'min support', frame.inliers.min(),
          'median/max residual', frame.residual_px.median(), frame.residual_px.max())
    if any(not (dest / f'{f}.jpg').exists() for f in FIND):
        raise IOError('Missing registered observation')


def observations(frames=FIND):
    for f in sorted(frames):
        im = cv2.imread(str(base / 'observations' / f'{f}.jpg'))
        if im is None:
            raise FileNotFoundError(f)
        yield f, im


def pavement():
    group = []
    for start, stop in WINDOWS:
        frames = [f for f in FIND if start - .1 <= f/FPS < stop]
        data = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for _, im in observations(frames)])
        # Use a temporal median within each window so parked vehicles cannot vote
        # in proportion to the number of frames in a longer window.
        data.partition(len(data)//2, axis=0)
        gray = data[len(data)//2].copy()
        save(base / f'window-{start}.png', gray)
        group.append(gray)
    save(base / 'surface.png', np.median(group, axis=0).astype('uint8'))


def matrices():
    rows = pd.read_csv(base / 'alignment.csv')
    return {int(r[0]):r[3:].reshape(3,3) for r in rows.to_numpy()}


def sheet(plane, f):
    # Ticks belong to the strip coordinates; no detections or inferred boundaries.
    canvas = np.full((H+36, W, 3), BG, dtype=np.uint8)
    canvas[36:] = plane
    labels = [text(10,18,str(f),18,INK)]
    for x in range(100, W, 100):
        labels.append(text(x,18,str(x),16,LIGHT,'mm'))
        cv2.line(canvas,(x,30),(x,35),INK,1)
    for x in (0, W-1):
        sign = 1 if x==0 else -1
        for y in range(50, H, 50):
            cv2.line(canvas,(x,y+36),(x+sign*7,y+36),INK,1)
            labels.append(text(x+sign*25,y+36,str(y),13,INK,'mm'))
    titles(canvas,labels)
    save(base / f'raw-{f}.jpg',canvas)


def panels():
    earlier = sorted(pd.read_csv(PULSE).source_frame.unique())
    now = sorted(pd.read_csv(REPLAY).source_frame.unique())
    sample = lambda fs, n: [fs[int((i+.5)*len(fs)/n)] for i in range(n)]
    mats = {**matrices(), **stabilization()}
    for f, raw in images(sample(earlier, 3) + sample(now, 6)):
        sheet(cv2.warpPerspective(raw, S @ T @ mats[f], (W,H)), f)


if __name__ == '__main__':
    cv2.setNumThreads(2)
    cache()
    pavement()
    panels()
