"""Inputs shared by independent eastbound experiments. No inference on import."""
from dataclasses import dataclass
from pathlib import Path
import sys

from east_replay import dest, run, schedule, stride
from junction_boxes import windows
from junction_transfer import alignment
from east_video import images, S, T, cv2, np, pd, window, save

out = dest/'continuity'
review = out/'inspection'
primary = next(iter(schedule()))
PAD = 120


@dataclass
class Clip:
    name: int
    folder: Path
    frames: list
    mats: dict

    def original(self):
        df = pd.read_csv(self.folder/f'input-{self.name}.csv')
        return df[~df.class_name.isin(['person','bicycle'])].reset_index(drop=True)

    def matrix(self,f):
        return S@T@self.mats[f]

    def boxes(self,f):
        return np.load(self.folder/f'{f}.npy',allow_pickle=False)


def clips(which='all'):
    for folder,number,seq in [(run,primary,schedule()[primary]),*windows()]:
        if which=='other' and number==primary or which=='main' and number!=primary:
            continue
        if isinstance(which,int) and number!=which:
            continue
        if seq!=list(range(seq[0],seq[-1]+1,stride)):
            raise ValueError('Discontinuous source clock')
        mats = alignment(folder)
        yield Clip(number,folder,seq,{f:mats[f] for f in seq})


def view_images(clip):
    # Light, unlabelled review copies for marking by eye only. Do not use
    # JPEGs instead of the original video in motion or appearance trials.
    review.mkdir(exist_ok=True,parents=True)
    frames = [f for f in clip.frames if not (review/f'{f}.jpg').exists()]
    for f,img in images(frames):
        strip = cv2.warpPerspective(img,window(0,-PAD)@clip.matrix(f),(3020,520))
        save(review/f'{f}.jpg',strip)
    print(clip.name,'review frames',len(frames),'of',len(clip.frames),flush=True)


def panel(fs,left,top,w,h,scale=1,cols=1):
    # Left/top are in the same rectified coordinate system as positions.
    dw,dh = round(w*scale),round(h*scale)
    dy,dx = dh+25,dw+46
    board = np.full((((len(fs)+cols-1)//cols)*dy,cols*dx,3),18,'uint8')
    def label(txt,x,y):
        cv2.putText(board,str(txt),(x,y),0,.4,(218,218,219),1,16)
    for i,f in enumerate(fs):
        x0,y0 = i%cols*dx,i//cols*dy
        b = cv2.imread(str(review/f'{f}.jpg'))
        if b is None:
            raise ValueError(f)
        crop = b[top+PAD:top+h+PAD,left:left+w]
        board[y0+25:y0+dy,x0+46:x0+dx] = cv2.resize(crop,(dw,dh),interpolation=cv2.INTER_CUBIC)
        label(f,x0+1,y0+16)
        for x in range(0,w,50 if scale>=.95 else 100):
            u = x0+46+round(x*scale)
            label(left+x,u,y0+15)
            cv2.line(board,(u,y0+17),(u,y0+26),(140,200,250))
            cv2.line(board,(u,y0+dy-4),(u,y0+dy-1),(180,210,250))
        for y in range(0,h,25 if scale>=.95 else 50):
            v = y0+25+round(y*scale)
            label(top+y,x0+4,v+5)
            cv2.line(board,(x0+36,v),(x0+48,v),(185,225,245))
    return board


if __name__=='__main__':
    cv2.setNumThreads(2)
    for clip in clips(sys.argv[1]):
        view_images(clip)
