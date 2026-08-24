from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/"calibration"))
from junction_evidence import collect, replay, cv2
clips={130:list(range(3906,4044,6)),190:list(range(5700,5844,6)),275:list(range(8242,8957,6)),322:list(range(9660,9883,6))}
if __name__=="__main__":
    cv2.setNumThreads(2)
    (replay if "--replay" in sys.argv else collect)(root/"run",clips)
