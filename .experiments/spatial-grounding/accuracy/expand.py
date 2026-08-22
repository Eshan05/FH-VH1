from score import root,tracker_boxes,l4_boxes,evaluate,hashlib
from reference import picks,sets
from extension import extra
from functools import partial
import torch
assert hashlib.sha256((root/'extension.py').read_bytes()).hexdigest()=='810f01655c7cbfc40408083d6b5142d2ba18ac12268b7a94fd978cad8929a659'
torch.set_num_threads(2)
expanded={**sets,**extra}
pred=tracker_boxes(partial(picks,expanded))
l4=l4_boxes(pred)
for name,rows in [('added',extra),('expanded',expanded)]:
    dest=root/name
    dest.mkdir(exist_ok=True)
    samples=partial(picks,rows)
    print(name,len([f for s,f,r,g in samples() if s!=5700]),len({(s,t) for s,f,r,g in samples() if s!=5700 for t,*_ in g}))
    evaluate(pred,"",samples,dest)
    evaluate(l4,"l4-",samples,dest)
