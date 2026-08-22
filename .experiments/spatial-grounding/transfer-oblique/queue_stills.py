from pathlib import Path
import cv2,zipfile
root=Path(__file__).parent
dest=root/'queue-stills'
dest.mkdir(exist_ok=True)
c=cv2.VideoCapture(str(root/'members_I.mp4'))
assert c.get(7)==280
with zipfile.ZipFile(dest/'comparisons.zip','w') as z:
    for i,t in enumerate([285,304,315,326,339,352,372,390]):
        c.set(1,35*i+17)
        ok,a=c.read()
        assert ok
        f=dest/f'{t}.png'
        assert cv2.imwrite(str(f),a)
        z.write(f,f.name)
        print(t,f.stat().st_size)
