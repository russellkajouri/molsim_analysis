"""Verify pressure conversion against SI constants, independently of Pint."""

import logging
import unittest
from typing import cast
from unittest.mock import Mock, patch

import numpy as np
from pint import DimensionalityError, Quantity

from molsim_analysis import Compute
from molsim_analysis.results import MeanPressureResult

# 1 kcal/mol/A^3 -> J per particle / m^3 -> Pa -> atm.
# These reference constants deliberately do not use the conversion under test.
ATM_PER_KCAL_MOL_A3 = 4184.0 / (6.02214076e23 * 1e-30 * 101325.0)


class MeanPressureTests(unittest.TestCase):
    def setUp(self):
        # Exercise the public wrapper without changing global logging or
        # loading a trajectory: this analysis needs only forces and an area.
        self.compute = Compute.__new__(Compute)
        self.compute.logger = Mock(spec=logging.Logger)
        self.force = np.array([1., 1., 3., 3., 5., 5., 7., 7.])
        # Fix correlation time only, so M=2 means two samples per block.
        # Actual unit conversion, correlations, and block averaging still run.
        tau = patch('molsim_analysis.pressure.correlation_time',
                    return_value=0.)
        tau.start()
        self.addCleanup(tau.stop)
        progress = patch('molsim_analysis.pressure.tqdm',
                         side_effect=lambda x: x)
        progress.start()
        self.addCleanup(progress.stop)

    def calculate(self, top=None, bottom=None, area=None, max_m=2):
        q = self.compute.Q_
        return self.compute.mean_pressure_on_slit_normal(
            top_force=cast(
                Quantity,
                q(self.force, '(kcal / mol) / angstrom')
                if top is None else top,
            ),
            bottom_force=cast(
                Quantity,
                q(-self.force, '(kcal / mol) / angstrom')
                if bottom is None else bottom
            ),
            surface_area=cast(
                Quantity,
                q(100., 'angstrom**2')
                if area is None else area
            ),
            M_factor_max=max_m,
        )

    def test_mean_and_standard_error_in_atm(self):
        result = self.calculate()
        self.assertIsInstance(result, MeanPressureResult)
        np.testing.assert_array_equal(result.mean_wall_force, self.force)
        # Block means [1, 3, 5, 7] have mean 4 and SEM sqrt(5/3).
        expected = [[2., 4. / 100 * ATM_PER_KCAL_MOL_A3,
                     np.sqrt(5. / 3.) / 100 * ATM_PER_KCAL_MOL_A3]]
        np.testing.assert_allclose(result.pressure_by_m, expected, rtol=1e-12)

    def test_equivalent_force_and_area_units(self):
        q = self.compute.Q_
        reference = self.calculate()
        # 1 (kcal/mol)/A = 41.84 (kJ/mol)/nm; 100 A^2 = 1 nm^2.
        converted = self.calculate(
            top=q(self.force * 41.84, '(kJ / mol) / nm'),
            bottom=q(-self.force * 41.84, '(kJ / mol) / nm'),
            area=q(1., 'nm**2'),
        )
        np.testing.assert_allclose(converted.pressure_by_m,
                                   reference.pressure_by_m, rtol=1e-12)

    def test_one_atmosphere_reference_and_wall_average(self):
        q = self.compute.Q_
        area_a2 = 100.
        # Force producing exactly 1 atm on a 100 A^2 wall, derived in SI.
        force = 101325. * (area_a2 * 1e-20) * 6.02214076e23 * 1e-10 / 4184.
        # A non-constant signal keeps the ACF well defined. Top and bottom
        # differ in magnitude to verify (top-bottom)/2 as well as conversion.
        signal = force * np.tile([0.5, 1.5], 4)
        result = self.calculate(
            top=q(1.5 * signal, '(kcal / mol) / angstrom'),
            bottom=q(-0.5 * signal, '(kcal / mol) / angstrom'),
        )
        np.testing.assert_allclose(
            result.pressure_by_m[0], [2, 1, 0], atol=1e-12)

    def test_incomplete_blocks_and_unavailable_errors(self):
        result = self.calculate(max_m=5)
        np.testing.assert_array_equal(result.pressure_by_m[:, 0], [2, 3, 4, 5])
        # All samples contribute to the mean, independently of block size.
        np.testing.assert_allclose(result.pressure_by_m[:3, 1],
                                   4. / 100 * ATM_PER_KCAL_MOL_A3)
        # M=3 uses complete blocks [1, 1, 3] and [3, 5, 5] for the SEM.
        # Their means are 5/3 and 13/3, giving a SEM of 4/3.
        np.testing.assert_allclose(result.pressure_by_m[1, 2],
                                   (4. / 3.) / 100 * ATM_PER_KCAL_MOL_A3)
        self.assertTrue(np.isnan(result.pressure_by_m[-1, 1:]).all())

    def test_rejects_bare_and_incompatible_units(self):
        q = self.compute.Q_
        for kwargs, error in (
            ({'top': self.force}, TypeError),
            ({'bottom': self.force}, TypeError),
            ({'area': 100.}, TypeError),
            ({'top': q(self.force, 'newton')}, DimensionalityError),
            ({'area': q(100., 'angstrom')}, DimensionalityError),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                self.calculate(**kwargs)


if __name__ == '__main__':
    unittest.main()
