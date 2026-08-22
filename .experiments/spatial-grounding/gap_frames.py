from pathlib import Path
import cv2,json
for name in ['Intersection']:
    out=Path('gap/Fresh')
    out.mkdir(exist_ok=True,parents=True)
    cap=cv2.VideoCapture(f'../../artifacts/originals/{name}_Merged.MP4')
    for i,file in enumerate(sorted((Path('../tracking/merge')/(name+'120')).glob('*.json'))[25:50]):
        f=json.loads(file.read_text())['source']
        if i==0:cap.set(1,f)
        else:
            for _ in range(5):assert cap.grab()
        assert round(cap.get(1))==f
        ok,im=cap.read()
        assert ok
        cv2.imwrite(str(out/f'{i}.jpg'),cv2.resize(im,(1920,1080),interpolation=cv2.INTER_AREA),[1,95])
        if i==12:cv2.imwrite(str(out/'mid.jpg'),cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA))
    cap.release()

import numpy as np
cv2.imwrite('gap/frames.jpg',np.vstack([cv2.imread(f'gap/Fresh/{i}.jpg')[385:715,700:1270] for i in range(0,25,6)]))
