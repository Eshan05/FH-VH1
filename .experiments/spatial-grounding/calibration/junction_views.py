"""Rectify the junction outside the carriageway-only strips, with unchanged optics."""
from approach_views import (base, out, S, T, images, matrices, stabilization, np, pd,
                            cv2, PPM, FPS, save, FIND, WINDOWS, transform)
from road_draw import titles, text, INK, LIGHT, BG

dest = base.parent / 'junction-flow'
# Pixel crop in the common rectified view; no classification depends on this crop.
box = (1230, -480, 2430, 580)


def crop(bounds):
    left, top, right, bottom = bounds
    return np.array([[1.,0.,-left],[0.,1.,-top],[0.,0.,1.]]), (right-left,bottom-top)


def plane(raw, mat, bounds=box):
    offset, shape = crop(bounds)
    return cv2.warpPerspective(raw, offset @ S @ T @ mat, shape)


def ticks(im, bounds=box):
    x, y, r, b = bounds
    buf = cv2.copyMakeBorder(im, 32, 0, 48, 0, cv2.BORDER_CONSTANT, value=BG)
    labels = []
    for u in range(50*(x//50+1),r-15,50):
        labels.append(text(48+u-x,14,str(u),14,LIGHT,'mm'))
        cv2.line(buf,(48+u-x,25),(48+u-x,31),INK,1)
    for v in range(50*(y//50+1),b-10,50):
        labels.append(text(20,32+v-y,str(v),14,LIGHT,'mm'))
        cv2.line(buf,(41,32+v-y),(47,32+v-y),INK,1)
    titles(buf,labels)
    return buf


def inspect():
    dest.mkdir(parents=True,exist_ok=True)
    mats = stabilization()
    for f, raw in images([9950,10262,10400,10610]):
        save(dest/f'view-{f}.jpg', ticks(plane(raw,mats[f])))


def surface():
    dest.mkdir(parents=True,exist_ok=True)
    mats = matrices()
    medians = []
    for start, stop in WINDOWS:
        group = [f for f in FIND if start - .1 <= f/FPS < stop]
        samples = [cv2.cvtColor(plane(raw,mats[f]), cv2.COLOR_BGR2GRAY)
                   for f, raw in images(group)]
        values = np.stack(samples)
        half = len(samples)//2
        values.partition(half,axis=0)
        medians.append(values[half].copy())
        save(dest/f'window-{start}.png',medians[-1])
        print(start,len(samples))
    gray = np.median(medians,axis=0).astype(np.uint8)
    save(dest/'surface.png',gray)
    save(dest/'indexed.jpg',ticks(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)))


if __name__=='__main__':
    import sys
    cv2.setNumThreads(2)
    if '--survey' in sys.argv:
        surface()
    else:
        inspect()
