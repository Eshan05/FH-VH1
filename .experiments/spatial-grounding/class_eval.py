from pathlib import Path
import json,pandas as pd
from track_classes import classify
root=Path(__file__).resolve().parent
out=root/'class-flow'
ref=json.loads((out/'reference.json').read_text())
before=pd.read_csv(root/'bus-flow/tracks.csv')
after=pd.read_csv(out/'tracks.csv')
keys=['track_id','source_frame']
pd.testing.assert_frame_equal(before.drop(columns=['class_name','slow','queue_candidate']),after[before.columns].drop(columns=['class_name','slow','queue_candidate']))
assert after.class_raw.equals(before.class_name)
assert after.groupby('track_id').class_name.nunique().max()==1
print('queue rows',before.queue_candidate.sum(),after.queue_candidate.sum())
print('changed IDs',after.loc[before.queue_candidate!=after.queue_candidate,'track_id'].unique())
print('switches',before.groupby('track_id').class_name.apply(lambda s:s.ne(s.shift()).sum()-1).sum())
for scene in ref:
    if scene=='Baner':
        decisions=pd.read_csv(out/'decisions.csv')
    else:
        d=pd.read_csv(root.parents[1]/f'artifacts/pybench/trt{scene}120/tracks.csv')
        decisions=classify(d[d.class_name.isin(['car','van','truck','bus','tricycle'])])
    decisions['visual']=decisions.track_id.astype(str).map(ref[scene])
    decisions.to_csv(out/f'{scene}-audit.csv',index=False)
    review=decisions[decisions.visual.notna()&decisions.visual.ne('unclear')]
    print(scene,len(decisions),decisions.decision.value_counts().to_dict(),len(review),'reviewable')
    for col in ['majority','decision']:
        print(col,'right',sum(review[col]==review.visual),'wrong',sum((review[col]!=review.visual)&(review[col]!='unresolved')))
    if scene!='Baner':print(decisions[decisions.decision!='unresolved'][['track_id','decision','visual']])
