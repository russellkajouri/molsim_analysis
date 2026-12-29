"""Implement mean pressure measurement from forces."""

import numpy as np
from maicos.lib.math import correlation, correlation_time
from pint import Quantity
from tqdm import tqdm

from .results import MeanPressureResult


def mean_pressure_on_slit_normal(
    self,
    ftop: Quantity | None = None,
    fbot: Quantity | None = None,
    surface_area: Quantity | None = None,
    M_factor_max: int | None = None,
) -> MeanPressureResult:
    """Calculate the mean normal pressure from top and bottom forces.

    Parameters
    ----------
    ftop, fbot : pint.Quantity
        Top and bottom force time series with units convertible to
        (kcal / mol) / angstrom. For example, use
        ``analysis.Q_(values, "(kcal / mol) / angstrom")``. Equivalent units
        are converted before correlation and block averaging.
    surface_area : pint.Quantity
        Positive, finite scalar wall surface area with units convertible to
        square angstroms. For example, use ``analysis.Q_(10, "nm**2")``.
        Converted to square angstroms before calculating pressure.
    M_factor_max : int
        Maximum block-length multiplier, at least 2.

    Returns
    -------
    MeanPressureResult
        Wall-averaged force time series, force autocorrelations, and pressure
        estimates by block-length multiplier. Pressure and standard error
        are numeric magnitudes in atm.

    Raises
    ------
    TypeError
        If either force input or surface_area is not a Pint quantity.
    pint.DimensionalityError
        If force units cannot be converted to (kcal / mol) / angstrom, or
        surface_area units cannot be converted to square angstroms.
    ValueError
        If force inputs are missing or empty, surface_area is missing or is
        not a positive, finite scalar, or M_factor_max is missing or less than 2.
    """
    if ftop is None or fbot is None:
        raise ValueError("ftop and fbot must be provided")
    for name, forces in (("ftop", ftop), ("fbot", fbot)):
        if not isinstance(forces, Quantity):
            raise TypeError(
                f"{name} must be a Pint quantity with units convertible to "
                "(kcal / mol) / angstrom; use "
                'Compute.Q_(values, "(kcal / mol) / angstrom")'
            )

    if surface_area is None:
        raise ValueError("surface_area must be provided")
    if not isinstance(surface_area, Quantity):
        raise TypeError(
            "surface_area must be a Pint quantity with area units; "
            'use Compute.Q_(value, "angstrom**2")'
        )

    area_angstrom2 = np.asarray(
        surface_area.to("angstrom**2").magnitude, dtype=float
    )

    if (area_angstrom2.ndim != 0
            or not np.isfinite(area_angstrom2)
            or area_angstrom2 <= 0):
        raise ValueError("surface_area must be a positive, finite scalar area")
    area_angstrom2 = float(area_angstrom2)
    if M_factor_max is None or M_factor_max <= 1:
        raise ValueError("Invalid value, minimum value of M_factor is 2")

    # log
    self.logger.info("Mean Pressure Computer was called")
    self.logger.info("MPC, passed arguments are valid")
    # body
    force_unit = "(kcal / mol) / angstrom"
    top_forces = np.asarray(ftop.to(force_unit).magnitude, dtype=float)
    bottom_forces = np.asarray(fbot.to(force_unit).magnitude, dtype=float)

    if top_forces.size == 0 or bottom_forces.size == 0:
        raise ValueError("force inputs must not be empty")
    self.logger.info("MPC, %-20s %d", 'force array length', top_forces.size)

    mean_forces = (top_forces - bottom_forces) * 0.50  # (kcal / mol) / angstrom

    top_forces_acf = np.asarray(
        correlation(top_forces, subtract_mean=True), dtype=float)

    bot_forces_acf = np.asarray(
        correlation(bottom_forces, subtract_mean=True), dtype=float)

    mean_forces_acf = np.asarray(
        correlation(mean_forces, subtract_mean=True), dtype=float)

    mean_forces_tau = correlation_time(mean_forces)
    self.logger.info("MPC, mean force correlation time %.3e", mean_forces_tau)
    eff_number = 1 + 2 * mean_forces_tau  # efficiency number
    m_values = np.arange(2, M_factor_max + 1)
    mean_pressures = np.full(m_values.size, np.nan)
    pressure_errors = np.full(m_values.size, np.nan)

    to_atm = (
        self.Q_(1, "(kcal / mol) / angstrom**3")
        / self.ureg.avogadro_constant
    ).to("atm").magnitude

    for m_id, m in enumerate(tqdm(m_values)):
        blocksize = int(np.ceil(m * eff_number))
        if mean_forces.size // blocksize < 2:
            continue
        # here is time-averaged data
        _, std_force, blocks = self._block_averaging(
            d=mean_forces, blocksize=blocksize
        )

        mean_pressures[m_id] = mean_forces.mean() / area_angstrom2 * to_atm
        pressure_errors[m_id] = (
            std_force / np.sqrt(len(blocks)) / area_angstrom2 * to_atm
        )

    pressure_by_m = np.column_stack(
        (m_values, mean_pressures, pressure_errors)
    )

    self.logger.info("MPC, time to flush data")
    return MeanPressureResult(
        mean_wall_force=mean_forces.copy(),
        top_force_acf=top_forces_acf.copy(),
        bottom_force_acf=bot_forces_acf.copy(),
        mean_wall_force_acf=mean_forces_acf.copy(),
        pressure_by_m=pressure_by_m,
    )
