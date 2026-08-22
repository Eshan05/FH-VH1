"""Regression for the user-marked late queue, not an independent test set."""
from junction_continuity import Continuity,out,json

def test_boundary():
    state=Continuity()
    tracks=dict(map(json.loads,(out/'junction_full.jsonl').read_text().splitlines()))
    for f,obs in tracks.items():
        g=state.step(f,obs)
        if f==11964:
            members=g['UR in']
            assert {1998,2015,2028,2060,2056,2100}<=members
            assert 2121 not in members
            assert not any(Continuity().step(f,obs).values())
            assert not any(state.step(f+6,[]).values())
            return
    raise AssertionError('missing frame')
if __name__=='__main__':test_boundary()
