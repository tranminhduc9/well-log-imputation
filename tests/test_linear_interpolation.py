import unittest

import numpy as np

from src.models.base import ModelConfig
from src.models.linear_interpolation import LinearInterpolation


class LinearInterpolationTests(unittest.TestCase):
    def test_imputes_each_log_within_its_segment(self):
        values = np.array([
            [[np.nan, np.nan, np.nan], [2, np.nan, 4], [np.nan, np.nan, 8],
             [10, np.nan, np.nan], [np.nan, np.nan, 12]],
            [[np.nan, 20, 3], [np.nan, 21, 4], [7, 22, 5], [np.nan, 23, 6], [np.nan, 24, 7]],
        ])
        depth = np.array([[0, 1, 2, 5, 6], [100, 101, 102, 103, 104]])
        model = LinearInterpolation(ModelConfig(seq_len=5, n_features=3))

        result = model.impute({'X': values, 'depth': depth})

        np.testing.assert_array_equal(result[0], [[2, 0, 4], [2, 0, 4], [4, 0, 8],
                                                  [10, 0, 11], [10, 0, 12]])
        np.testing.assert_array_equal(result[1, :, 0], [7, 7, 7, 7, 7])
        np.testing.assert_array_equal(result[~np.isnan(values)], values[~np.isnan(values)])
        self.assertTrue(np.isnan(values[0, 2, 0]))
        self.assertEqual(model.impute(values)[0, 2, 0], 6)
