"""Check local density extrema and filtering."""
import unittest

import numpy as np

from molsim_analysis import DensityProfileResult


class ExtremaTests(unittest.TestCase):
    def result(self, rho):
        profile = np.column_stack((np.arange(len(rho)), rho, np.zeros(len(rho))))
        return DensityProfileResult([profile], ['all'])

    def test_order_limit_and_rows(self):
        result = self.result([0, 3, 1, 5, 0, 2, 0])
        before = result.profiles[0].copy()
        extrema = result.returns_extrema(M=2)
        np.testing.assert_array_equal(extrema['maxima'], before[[1, 3]])
        np.testing.assert_array_equal(extrema['minima'], before[[2, 4]])
        extrema['maxima'][0, 1] = 99
        np.testing.assert_array_equal(result.profiles[0], before)

    def test_prominence_and_missing_extrema(self):
        extrema = self.result([0, 1, 0, 5, 0]).returns_extrema(M=10, prominence=2)
        np.testing.assert_array_equal(extrema['maxima'][:, 0], [3])
        for rows in self.result([1, 1, 1]).returns_extrema().values():
            self.assertEqual(rows.shape, (0, 3))
        for rows in self.result([0, 1, 2]).returns_extrema().values():
            self.assertEqual(rows.shape, (0, 3))

    def test_distance_and_plateau(self):
        extrema = self.result([0, 2, 2, 2, 0]).returns_extrema()
        np.testing.assert_array_equal(extrema['maxima'][:, 0], [2])
        extrema = self.result([0, 2, 0, 3, 0]).returns_extrema(M=3, distance=3)
        np.testing.assert_array_equal(extrema['maxima'][:, 0], [3])

    def test_invalid_inputs(self):
        result = self.result([0, 1, 0])
        for kwargs in ({'M': 0}, {'M': True}, {'M': 1.5}, {'selection': -1},
                       {'selection': 1}, {'prominence': -1}, {'distance': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                result.returns_extrema(**kwargs)
        for rho in ([0, np.nan, 0], [0, -1, 0]):
            with self.assertRaises(ValueError):
                self.result(rho).returns_extrema()


if __name__ == '__main__':
    unittest.main()
