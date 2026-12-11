import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from features import features

class FeaturesTest(unittest.TestCase):
    def test_shape_and_origin(self):
        points = [SimpleNamespace(x=i, y=2*i) for i in range(33)]
        a = features(points)
        self.assertEqual(a.shape, (66,))
        np.testing.assert_array_equal(a[:4], [0,0,1,2])
    def test_invalid_count(self):
        with self.assertRaises(ValueError):
            features([])
