"""Synchronized excerpts of the original and candidate films. No re-tracking."""
from playback import cv2, np, dest, src, stride, movie, titles, text, INK, MINT, LIGHT, BG
from continuity_source import clips
from east_video import clock

W,H = 1568,540
# Source frame cuts and viewports only. These are not inputs to tracking or playback.
SCENES = [
    (10244,10436,564,256,'One coach, changing boxes','The white-centred dot follows the same spot on the vehicle.'),
    (10814,10964,818,420,'Passing the sign','Trails expire by age. The marker can move even when a sign covers part of the roof.'),
    (11474,11678,816,116,'A real observation gap','The three-wheeler loses its green dot by the sign. Nine missing samples stay missing.')
]


def panels(a,b,job,origin,lo,hi,crop,chart,title,note):
    if (lo-origin)%stride or (hi-lo)%stride:
        raise ValueError('Use identical sample times at cuts')
    plate = np.full((H,W,3),BG,'uint8')
    tags = [text(17,28,'Before     /     5 fps',28,INK,bold=True),
            text(803,28,'After     /     29.97 fps',28,MINT,bold=True),
            text(W-18,28,f'{clock(lo)}   to   {clock(hi)}',21,LIGHT,'rm'),
            text(17,494,title,24,INK,bold=True),text(17,524,note,21,LIGHT)]
    titles(plate,tags)
    a.set(1,(lo-origin)//stride)
    b.set(1,lo-origin)
    for i in range(hi-lo):
        if i%stride==0:
            ok,old = a.read()
            if not ok:
                raise IOError('Original stopped')
        ok,new = b.read()
        if not ok:
            raise IOError('Candidate stopped')
        for out,img in [(10,old),(790,new)]:
            plate[59:258,out:out+768] = img[74:273,crop:crop+768]
            plate[269:465,out:out+768] = img[671:867,chart:chart+768]
        job.stdin.write(plate.tobytes())


def render():
    first = next(clips('main')).frames[0]
    a = cv2.VideoCapture(str(src/'road.mp4'))
    b = cv2.VideoCapture(str(dest/'stable.mp4'))
    if not a.isOpened() or not b.isOpened():
        raise FileNotFoundError('Need both road videos')
    job = movie(dest/'compare.mp4',W,H,1)
    try:
        for s in SCENES:
            panels(a,b,job,first,*s)
    finally:
        a.release()
        b.release()
        job.stdin.close()
        if job.wait():
            raise ValueError('Encoder failed')


if __name__=='__main__':
    render()
