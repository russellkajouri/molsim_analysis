"""Check umbrella snapshot selection using small, known trajectories."""

import logging
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import MDAnalysis as mda
import numpy as np
from pint import DimensionalityError, UnitRegistry

from molsim_analysis import Compute

ureg = UnitRegistry()


class UmbrellaSnapshotTests(unittest.TestCase):
    def setUp(self):
        universe = mda.Universe.empty(3)
        for name, values in (
            ('masses', [1., 1., 1.]), ('types', ['1', '1', '1']),
            ('angles', []),
            ('dihedrals', []), ('impropers', []),
        ):
            universe.add_TopologyAttr(name, values)
        universe.add_bonds([(1, 2)], types=['1'])
        positions = np.ones((3, 3, 3), dtype=np.float32)
        # Reference z=1; bonded pull-group COM z=2, 3, 4.
        positions[:, 1, 2] = [1.5, 2.5, 3.5]
        positions[:, 2, 2] = [2.5, 3.5, 4.5]
        universe.load_new(
            positions, dimensions=np.tile([20, 20, 20, 90, 90, 90], (3, 1))
        )
        universe.trajectory[1]
        self.compute = Compute.__new__(Compute)
        self.compute.universe = universe
        self.compute.logger = Mock(spec=logging.Logger)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name) / 'snapshots'

    def extract(self, **overrides):
        arguments = dict(
            dz=1 * ureg.angstrom, des_range=(1., 4.),
            pullgroup=self.compute.universe.atoms[1:],
            refgroup=self.compute.universe.atoms[:1],
            sampling_data_address=self.output,
        )
        arguments.update(overrides)
        return self.compute.extract_umbrella_snapshots(**arguments)

    def test_selects_frames_and_writes_readable_snapshots(self):
        frames = self.extract(dz=.1 * ureg.nm, des_range=(4., 1.))
        np.testing.assert_array_equal(frames, [0, 1, 2])
        np.testing.assert_allclose(np.loadtxt(
            self.output / 'position.dat'), [1, 2, 3])
        np.testing.assert_allclose(
            np.loadtxt(self.output / 'selected_positions.dat'), [1, 2, 3]
        )
        for index in range(3):
            snapshot = mda.Universe(
                str(self.output / f'conf_umbrella_window{index}.data'), format='DATA'
            )
            self.assertEqual(snapshot.atoms.n_atoms, 3)
            separation = abs(
                snapshot.atoms[1:].center_of_mass()[2]
                - snapshot.atoms[:1].center_of_mass()[2]
            )
            self.assertAlmostEqual(separation, index + 1)
        self.assertEqual(self.compute.universe.trajectory.frame, 1)

    def test_unwraps_bonded_group_in_later_frames(self):
        universe = self.compute.universe
        # Avoid a tie with frame zero. In frame one, a wrapped molecule has
        # a misleading COM at z=10. Unwrapping places its COM at z=0,
        # giving separation 1 from the reference at z=1.
        universe.trajectory[0].positions[1:, 2] = [5., 6.]
        universe.trajectory[1].positions[1:, 2] = [19.5, .5]
        frames = self.extract(des_range=(1., 2.))
        np.testing.assert_array_equal(frames, [1])
        self.assertAlmostEqual(
            float(np.loadtxt(self.output / 'selected_positions.dat')), 1., places=5
        )

    def test_rejects_invalid_spacing(self):
        for spacing in (None, 1., 0 * ureg.angstrom, -1 * ureg.angstrom,
                        np.nan * ureg.angstrom, np.inf * ureg.angstrom,
                        ureg.Quantity([1, 2], 'angstrom')):
            with self.subTest(spacing=spacing), self.assertRaises(ValueError):
                self.extract(dz=spacing)
        with self.assertRaises(DimensionalityError):
            self.extract(dz=1 * ureg.second)
        self.assertFalse(self.output.exists())

    def test_rejects_invalid_ranges(self):
        for bounds in (None, [1., 4.], (1.,), (1., 1.), (-1., 4.),
                       (np.nan, 4.), (1., np.inf), ('bad', 4.)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.extract(des_range=bounds)
        self.assertFalse(self.output.exists())

    def test_rejects_invalid_groups(self):
        universe = self.compute.universe
        other = mda.Universe.empty(1)
        for name in ('pullgroup', 'refgroup'):
            for group in (None, universe.atoms[:0], other.atoms):
                with self.subTest(name=name, group=group), self.assertRaises(ValueError):
                    self.extract(**{name: group})
        universe.atoms[1:].masses = 0
        with self.assertRaisesRegex(ValueError, 'positive total mass'):
            self.extract()

    def test_surface_can_exclude_all_windows(self):
        with self.assertRaisesRegex(ValueError, 'no windows remain'):
            self.extract(refgroup=self.compute.universe.atoms[1:],
                         des_range=(0., .25))
        self.assertEqual(self.compute.universe.trajectory.frame, 1)
        self.assertFalse(self.output.exists())

    def test_warns_about_duplicate_and_distant_frames(self):
        frames = self.extract(des_range=(1., 6.))
        np.testing.assert_array_equal(frames, [0, 1, 2, 2, 2])
        messages = [call.args[0]
                    for call in self.compute.logger.warning.call_args_list]
        self.assertTrue(
            any('same trajectory frame' in message for message in messages))
        self.assertTrue(any('dz/2' in message for message in messages))
        np.testing.assert_allclose(
            np.loadtxt(self.output / 'selected_positions.dat'), [1, 2, 3, 3, 3]
        )

    def test_restores_frame_when_snapshot_writing_fails(self):
        with patch.object(mda.core.groups.AtomGroup, 'write',
                          side_effect=OSError('snapshot write failed')):
            with self.assertRaisesRegex(OSError, 'snapshot write failed'):
                self.extract()
        self.assertEqual(self.compute.universe.trajectory.frame, 1)


if __name__ == '__main__':
    unittest.main()
