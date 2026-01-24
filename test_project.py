import unittest
import pandas as pd
import numpy as np
import train as t

s = pd.read_csv("scores.csv", index_col=0)
out = pd.read_csv("submission.csv")


class Checks(unittest.TestCase):
    def test_output(self):
        self.assertFalse(s.empty)

    def test_empty_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([], dtype=int))

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([1, 1]))

    def test_missing_keys(self):
        with self.assertRaises(ValueError):
            t.unique(pd.Series([np.nan]))

    def test_infinite_values(self):
        with self.assertRaises(ValueError):
            t.finite(np.array([np.inf]))

    def test_keys(self):
        self.assertTrue(out.id.tolist()==t.expected_keys())

    def test_row_count(self):
        self.assertTrue(len(out)==20100)

    def test_prefixes(self):
        self.assertTrue(all(out[c].str.startswith("s").all() for c in ("x","y","deg")))

    def test_groups(self):
        self.assertTrue(len(s)==200)

    def test_single(self):
        self.assertTrue(t.score([(0,0,0)])==1)

    def test_angles(self):
        self.assertTrue(set(out.deg.str[1:].astype(float)) <= {0,90})

    def test_bounds(self):
        self.assertTrue(out.x.str[1:].astype(float).abs().max()<100 and out.y.str[1:].astype(float).abs().max()<100)

    def test_best(self):
        self.assertTrue(np.allclose(s.selected,s.min(axis=1)))

    def test_capacity(self):
        self.assertTrue(len(t.place(107,t.mixed_rows(107)))==107)

    def test_separation(self):
        self.assertTrue(all(t.check_clearance(t.rectangles(g.iloc[:,1:].apply(lambda c:c.str[1:].astype(float)).values)) is None for _,g in out.groupby(out.id.str[:3])))

    def test_collision(self):
        self.assertTrue(self.assertRaises(ValueError,t.check_clearance,t.rectangles([(0,0,0)]*2)) is None)
