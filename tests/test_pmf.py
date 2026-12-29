"""Check density inversion and its documented edge cases."""

import unittest

import numpy as np

from my_analysis import DensityProfileResult


class PMFTests(unittest.TestCase):
    def setUp(self):
        z = np.arange(5, dtype=float)
        self.profile = np.column_stack((z, [2, 2, 4, 1, 0], [0.2] * 5))
        other = np.column_stack((z, np.ones(5), np.zeros(5)))
        self.result = DensityProfileResult(
            [self.profile, other], ["type 2", "type 3"]
        )

    def test_selected_profile_and_error_propagation(self):
        output = self.result.gives_PMF((-0.5, 1.5), 1.5, 0, 2.0)
        np.testing.assert_allclose(output[:, 0], [2, 3, 4])
        np.testing.assert_allclose(output[:2, 1], [-2*np.log(2), 2*np.log(2)])
        bulk_error = np.sqrt(2 * 0.2**2) / 2
        expected = 2 * np.hypot(np.array([0.2/4, 0.2/1]), bulk_error/2)
        np.testing.assert_allclose(output[:2, 2], expected)
        self.assertTrue(np.isposinf(output[2, 1]))
        self.assertTrue(np.isnan(output[2, 2]))
        np.testing.assert_array_equal(self.result.profiles[0], self.profile)

    def test_flat_density_and_optional_cutoff(self):
        output = self.result.gives_PMF((-0.5, 1.5), selection=1, kT=1)
        self.assertEqual(output.shape, (5, 3))
        np.testing.assert_allclose(output[:, 1:], 0)

    def test_unknown_errors(self):
        self.profile[0, 2] = np.nan
        output = self.result.gives_PMF((-0.5, 1.5), selection=0, kT=1)
        self.assertTrue(np.isnan(output[:, 2]).all())
        self.assertTrue(np.isfinite(output[:4, 1]).all())

    def test_invalid_arguments(self):
        defaults = dict(bulk_like_region=(-0.5, 1.5), selection=0, kT=1)
        for override in (
            {"selection": -1}, {"selection": True}, {"selection": 2},
            {"kT": 0}, {"kT": np.nan}, {"kT": True},
            {"bulk_like_region": (1, 0)}, {"bulk_like_region": (7, 8)},
            {"bulk_like_region": (3.5, 4.5)},
            {"bulk_like_region": None}, {"bulk_like_region": (0, 1, 2)},
            {"split_point": 4}, {"split_point": np.nan},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.result.gives_PMF(**(defaults | override))

    def test_invalid_density(self):
        for density in (-1, np.nan, np.inf):
            with self.subTest(density=density):
                self.profile[2, 1] = density
                with self.assertRaises(ValueError):
                    self.result.gives_PMF((-0.5, 1.5), selection=0, kT=1)


if __name__ == "__main__":
    unittest.main()
