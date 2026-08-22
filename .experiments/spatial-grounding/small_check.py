import json,math
from pathlib import Path
import pandas as pd
marks=pd.read_csv('margin-flow/positions.csv')
for p in marks[marks.actual=='unmatched'].itertuples():
    src=Path(f'small/{p.frame}.json')
    if not src.exists():continue
    print(p.frame,p.x,p.y)
    for x,s,c,q,a,b,u,v in json.loads(src.read_text()):
        d=math.hypot((a+u)/6-p.x,(b+v)/6-p.y)
        if d<14:print(x,s,c,round(q,2),round(d,1))
