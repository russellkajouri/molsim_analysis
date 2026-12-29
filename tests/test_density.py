"""Check independent bin widths and normalization on a small in-memory box."""

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import MDAnalysis as mda
import numpy as np
from pint import UnitRegistry, DimensionalityError

ureg = UnitRegistry()

from molsim_analysis import Compute


class DensityProfileTests(unittest.TestCase):
    def setUp(self):
        # One carbon atom and two water-like residues, with two and three
        # atoms respectively: residue counting must not count their atoms.
        universe = mda.Universe.empty(
            6, n_residues=3, atom_resindex=[0, 1, 1, 2, 2, 2]
        )
        universe.add_TopologyAttr('types', ['1', '2', '2', '2', '2', '2'])
        universe.add_TopologyAttr('masses', [12., 16., 1., 16., 1., 1.])
        positions = np.zeros((8, 6, 3), dtype=np.float32)
        positions[:, :, 2] = [.5, 1.5, 1.5, 8.5, 8.5, 8.5]
        universe.load_new(positions, order='fac')
        for ts in universe.trajectory:
            ts.dimensions = [20., 30., 10., 90., 90., 90.]
        universe.trajectory[0]
        self.compute = Compute.__new__(Compute)
        self.compute.universe = universe
        self.compute.logger = Mock(spec=logging.Logger)

    def calculate(self, **kwargs):
        return self.compute.density_profile(
            groups=['type 1', 'type 2'], compounds=['atoms', 'residues'],
            **kwargs,
        )

    def test_different_widths_preserve_counts_and_physical_units(self):
        result = self.calculate(dz=[3 * ureg.angstrom, .2 * ureg.nm])
        self.assertEqual([p.shape for p in result.profiles], [(4, 3), (5, 3)])
        # Box is 2 x 3 x 1 nm. Actual bin volumes are 1.5 and 1.2 nm^3.
        np.testing.assert_allclose(result.profiles[0][:, 0], [.125, .375, .625, .875])
        np.testing.assert_allclose(result.profiles[0][:, 1], [1/1.5, 0, 0, 0])
        np.testing.assert_allclose(result.profiles[1][:, 0], [.1, .3, .5, .7, .9])
        np.testing.assert_allclose(result.profiles[1][:, 1], [1/1.2, 0, 0, 0, 1/1.2])
        for gid, expected_count in enumerate((1, 2)):
            integrated = np.sum(result.profiles[gid][:, 1] * self.compute.bin_volumes[gid])
            self.assertAlmostEqual(integrated, expected_count)
            np.testing.assert_array_equal(result.profiles[gid][:, 2], 0)
            self.assertLessEqual(
                np.diff(self.compute.bin_edges[gid]).max(), [.3, .2][gid] + 1e-12
            )

    def test_defaults_and_single_selection(self):
        result = self.calculate()
        self.assertEqual([p.shape for p in result.profiles], [(100, 3), (100, 3)])
        result = self.compute.density_profile(
            groups='type 1', compounds='atoms', dz=[.25 * ureg.nm]
        )
        self.assertEqual(result.profiles[0].shape, (4, 3))

    def test_width_validation(self):
        for width in (0, -.2, np.nan, np.inf):
            with self.subTest(width=width), self.assertRaises(ValueError):
                self.calculate(dz=[.1 * ureg.nm, width * ureg.nm])
        with self.assertRaises(TypeError):
            self.calculate(dz=[.1, .2])
        with self.assertRaises(DimensionalityError):
            self.calculate(dz=[1 * ureg.second, .2 * ureg.nm])
        with self.assertRaises(ValueError):
            self.calculate(dz=[ureg.Quantity([.1, .2], "nm"), .2 * ureg.nm])

    def test_standard_error_uses_each_groups_bin_volume(self):
        # Move the first water residue between the first two bins, giving
        # occupancy [1, 1, 0, 0, 1, 1, 0, 0] in each bin.
        for ts in self.compute.universe.trajectory:
            ts.positions[1:3, 2] = 1.5 if ts.frame % 4 < 2 else 3.5
        with patch('molsim_analysis.density.correlation_time', return_value=0.):
            result = self.calculate(dz=[3 * ureg.angstrom, .2 * ureg.nm], M_factor=1)
        expected = np.sqrt(1/28) / 1.2
        np.testing.assert_allclose(result.profiles[1][:2, 2], expected)
        np.testing.assert_array_equal(result.profiles[0][:, 2], 0)

    def test_save_different_profile_lengths(self):
        result = self.calculate(dz=[3 * ureg.angstrom, .2 * ureg.nm])
        with tempfile.TemporaryDirectory() as directory:
            paths = result.save(Path(directory) / 'density.dat')
            for path, profile in zip(paths, result.profiles):
                np.testing.assert_allclose(np.loadtxt(path), profile)


if __name__ == '__main__':
    unittest.main()
