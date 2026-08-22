import unittest

import pandas as pd

from scripts.baner_lanes import chains, lane, measure


class BanerTest(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(lane(450, 290), "median")
        self.assertEqual(lane(450, 330), "outer")
        self.assertIsNone(lane(450, 385))
        self.assertIsNone(lane(300, 400))

    def test_chain_breaks(self):
        rows = pd.DataFrame(dict(track_id=[1,2,3], held=[True]*3, x=[330,400,480]))
        self.assertEqual(chains(rows), [1,2,3])
        self.assertEqual(chains(rows.assign(held=[True,False,True])), [])
        self.assertEqual(chains(rows.assign(x=[330,450,580])), [])

    def observations(self, xs):
        return pd.DataFrame(dict(track_id=1, class_name="car", kinematics_valid=True,
            source_frame=range(0,len(xs)*6,6), speed_kmh=0.,
            projection_x=[2400+x/.6 for x in xs], projection_y=445.,
            center_y=430., bottom_y=445.))

    def test_dwell_and_gap(self):
        rows=self.observations([500]*11)
        self.assertEqual(measure(rows).held.tolist(), [False]*10+[True])
        self.assertFalse(measure(rows.drop(5)).held.any())
        rows.loc[0,"speed_kmh"]=3
        self.assertFalse(measure(rows).held.any())

    def test_one_inbound_pass(self):
        rows=self.observations([490,510,490,510,490])
        self.assertEqual(measure(rows).crossing.tolist(), [False,False,True,False,False])

