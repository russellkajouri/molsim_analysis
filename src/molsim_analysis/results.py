"""Analysis results and their file output methods."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pint import Quantity
from scipy.signal import find_peaks


@dataclass
class DensityProfileResult:
    """Hold density profiles and their corresponding atom selections.

    Parameters
    ----------
    profiles : list of numpy.ndarray
        One (nbins, 3) array per selection. Columns contain z bin centers
        in nm, atom or residue number density in nm^-3, and standard error
        in nm^-3. The number of bins may differ between selections.
        Unavailable standard errors are NaN.
    selections : list of str
        MDAnalysis selection strings in the same order as profiles.

    Notes
    -----
    Arrays are stored by reference. Editing them also changes any shared
    arrays in Compute.num_dens_profile.
    """
    profiles: list[NDArray]
    selections: list[str]
    logger: logging.Logger = field(
        default_factory=lambda: logging.getLogger(__name__),
        repr=False,
        compare=False,
    )

    def save(self, filename: str | Path) -> list[Path]:
        """Write profiles to text files without overwriting existing files.

        Parameters
        ----------
        filename : str or pathlib.Path
            Output path for a single selection. Multiple selections insert a
            zero-based index before the suffix, such as density_0.dat and
            density_1.dat. The parent directory must already exist.

        Returns
        -------
        list of pathlib.Path
            Actual output paths, in selection order. Existing filenames are
            avoided by appending an additional numeric suffix.

        Raises
        ------
        ValueError
            If the numbers of profiles and selections differ.
        OSError
            If a file cannot be created or written.

        Notes
        -----
        Each file has a commented header containing the selection and column
        units, followed by whitespace-separated numeric rows. An empty result
        writes no files and returns an empty list. Files are written in order;
        a later failure does not remove files already written.
        """
        if len(self.profiles) != len(self.selections):
            raise ValueError("Each profile must have a selection")
        filename = Path(filename)
        paths = []
        for index, (selection, profile) in enumerate(
            zip(self.selections, self.profiles, strict=True)
        ):
            path = filename
            if len(self.profiles) > 1:
                path = filename.with_name(
                    f"{filename.stem}_{index}{filename.suffix}"
                )
            candidate = path
            counter = 1
            while True:
                try:
                    output = candidate.open("x")
                except FileExistsError:
                    candidate = path.with_name(
                        f"{path.stem}_{counter}{path.suffix}"
                    )
                    counter += 1
                else:
                    break
            with output:
                np.savetxt(
                    output,
                    profile,
                    header=(
                        f"selection: {selection}\n"
                        "z[nm] rho[1/nm^3] err[1/nm^3]"
                    ),
                )
            paths.append(candidate)
            self.logger.info("DPR, saving data ...")
        return paths

    def results_PMF(
        self,
        bulk_like_region: tuple | None = None,
        split_point: float | None = None,
        selection: int | None = None,
        kT: Quantity | None = None,
        save: Path | str | None = None,
        fmt: str | Sequence[str] = "%.10e",
    ) -> tuple[NDArray, float, float]:
        """Compute a density-derived potential of mean force (PMF).

        Parameters
        ----------
        bulk_like_region : tuple of float
            Open interval (z_start, z_end), in nm, whose bin densities
            define the bulk reference as their arithmetic mean.
        split_point : float, optional
            Return only bin centers strictly greater than this position
            in nm. If None, return every bin. The bulk reference always
            uses the full profile, independently of this cutoff.
        selection : int
            Zero-based index of the profile to analyze.
        kT : Quantity
            Positive, finite scalar molar thermal energy (RT), supplied as
            a Pint quantity with units convertible to kcal/mol, such as
            kJ/mol. PMF and error are returned as magnitudes in kcal/mol.
        save: Path | str (optional)
            Path or string of a filename for writing the PMF data

        Returns
        -------
        tuple[numpy.ndarray, float, float]
            Array with columns z in nm, PMF in kcal/mol, and approximate
            standard error in kcal/mol, followed by the bulk mean density
            and its standard error (both in nm^-3).
            PMF = -kT * log(rho / rho_bulk). Zero-density bins have infinite
            PMF and NaN error. Unknown input errors propagate as NaN.

        Raises
        ------
        TypeError
            If kT is not a Pint quantity.
        pint.DimensionalityError
            If kT does not have molar energy dimensions.
        ValueError
            If inputs or profile values are invalid, no bins lie in the
            reference or output region, or the bulk mean is not positive.

        Notes
        -----
        Errors use first-order propagation. The bulk mean error assumes
        independent bin errors; covariance between each density and the
        bulk reference is also neglected, including overlapping bins.
        These approximations can overestimate or underestimate errors for
        correlated density bins. kT is treated as exact. This calculation
        requires an equilibrium density suitable for Boltzmann inversion;
        it does not determine a physical PMF from fixed wall atom counts.
        The stored density profiles are not modified.
        """
        if (
            isinstance(selection, (bool, np.bool_))
            or not isinstance(selection, (int, np.integer))
            or not 0 <= selection < len(self.profiles)
            or selection >= len(self.selections)
        ):
            raise ValueError("selection must be a valid profile index")
        if not isinstance(kT, Quantity):
            raise TypeError(
                "kT must be a Pint quantity with molar energy units")
        kT_value = np.asarray(kT.to("kcal/mol").magnitude)
        if (
            kT_value.ndim != 0
            or kT_value.dtype.kind not in "iuf"
            or not np.isfinite(kT_value)
            or kT_value <= 0
        ):
            raise ValueError("kT must be a positive finite scalar molar energy")
        kT_value = float(kT_value)

        profile = np.asarray(self.profiles[selection], dtype=float)
        if profile.ndim != 2 or profile.shape[1] != 3 or len(profile) == 0:
            raise ValueError("The profile must be a nonempty (nbins, 3) array")
        z, rho, rho_err = profile.T
        if not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0):
            raise ValueError(
                "Bin centers must be finite and strictly increasing")
        if not np.all(np.isfinite(rho)) or np.any(rho < 0):
            raise ValueError("Densities must be finite and nonnegative")
        if np.any(np.isinf(rho_err)) or np.any(rho_err < 0):
            raise ValueError("Density errors must be nonnegative or NaN")

        try:
            bounds = np.asarray(bulk_like_region, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "bulk_like_region must contain two finite bounds") from exc
        if bounds.shape != (2,) or not np.all(np.isfinite(bounds)):
            raise ValueError("bulk_like_region must contain two finite bounds")
        z_start, z_end = bounds
        if z_start >= z_end:
            raise ValueError("Bulk bounds must satisfy z_start < z_end")
        mask = (z > z_start) & (z < z_end)
        n = np.count_nonzero(mask)
        if n == 0:
            raise ValueError("No bins in the selected bulk region")
        mean_rho = rho[mask].mean()
        if mean_rho <= 0:
            raise ValueError("Bulk mean density must be positive")
        err_rho = np.sqrt(np.sum(rho_err[mask] ** 2)) / n

        if split_point is None:
            output_mask = np.ones(len(z), dtype=bool)
        else:
            if (
                isinstance(split_point, (bool, np.bool_))
                or not isinstance(split_point,
                                  (int, float, np.integer, np.floating))
                or not np.isfinite(split_point)
            ):
                raise ValueError("split_point must be a finite position in nm")
            output_mask = z < split_point
        if not np.any(output_mask):
            raise ValueError("No bins above split_point")

        density = rho[output_mask]
        positive = density > 0
        pmf = np.full(density.shape, np.inf)
        pmf_err = np.full(density.shape, np.nan)
        pmf[positive] = -kT_value * (
            np.log(density[positive]) - np.log(mean_rho)
        )
        pmf_err[positive] = kT_value * np.hypot(
            rho_err[output_mask][positive] / density[positive],
            err_rho / mean_rho,
        )

        if save is not None:
            if not isinstance(save, (str, Path)):
                self.logger.warning(
                    f"save command is not valid, execution continued")
            np.savetxt(
                str(save),
                np.column_stack((z[output_mask], pmf, pmf_err)),
                header='z[nm] Delta_W[kcal/mol] err',
                comments=f'mean_num_density[1/nm^3] {mean_rho:.3f}'
                f' +- {err_rho:.3f}',
                fmt=fmt
            )
            self.logger.info(f'DPR, PMF data is dumped {str(save):s}')
        return np.column_stack((z[output_mask], pmf, pmf_err)), \
            mean_rho, err_rho

    def returns_extrema(
        self,
        selection: int = 0,
        M: int = 1,
        *,
        prominence: float | None = None,
        distance: float | None = None,
    ) -> dict[str, NDArray]:
        """Return the first M local maxima and minima in increasing z order.

        Parameters
        ----------
        selection : int, optional
            Zero-based density profile index. Defaults to 0.
        M : int, optional
            Positive maximum number of extrema of each kind. Defaults to 1.
        prominence : float, optional
            Minimum prominence of maxima and minima, in nm^-3. Passed to
            scipy.signal.find_peaks to filter small fluctuations.
        distance : float, optional
            Minimum separation between extrema of the same kind, in bins
            (not nm). Must be at least 1. Passed to find_peaks.

        Returns
        -------
        dict[str, numpy.ndarray]
            Keys "maxima" and "minima" contain copies of profile rows:
            z [nm], density [nm^-3], and standard error [nm^-3]. Each array
            has shape (n, 3), where n <= M. Missing extrema give (0, 3).

        Notes
        -----
        Maxima are found in density; minima are found in its negative.
        Endpoints are excluded. Flat peaks use SciPy's middle-bin rule.
        No smoothing or interpolation is applied. The profile is unchanged.

        Raises
        ------
        ValueError
            If the selection, M, profile, or peak filter is invalid.
        """
        if (
            isinstance(selection, (bool, np.bool_))
            or not isinstance(selection, (int, np.integer))
            or not 0 <= selection < len(self.profiles)
        ):
            raise ValueError("selection must be a valid profile index")
        if isinstance(M, (bool, np.bool_)) or \
                not isinstance(M, (int, np.integer)) or M < 1:
            raise ValueError("M must be a positive integer")
        for name, value, minimum in (
            ("prominence", prominence, 0), ("distance", distance, 1)
        ):
            if value is not None and (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value < minimum
            ):
                raise ValueError(
                    f"{name} must be finite and at least {minimum}")
        profile = np.asarray(self.profiles[selection], dtype=float)
        if profile.ndim != 2 or profile.shape[1] != 3 or len(profile) == 0:
            raise ValueError("The profile must be a nonempty (nbins, 3) array")
        z, rho, _ = profile.T
        if not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0):
            raise ValueError(
                "Bin centers must be finite and strictly increasing")
        if not np.all(np.isfinite(rho)) or np.any(rho < 0):
            raise ValueError("Densities must be finite and nonnegative")
        maxima, _ = find_peaks(rho, prominence=prominence, distance=distance)
        minima, _ = find_peaks(-rho, prominence=prominence, distance=distance)
        self.logger.info("DPR, extrema are ready ...")
        return {
            "maxima": profile[maxima[:M]].copy(),
            "minima": profile[minima[:M]].copy(),
        }


@dataclass
class MeanPressureResult:
    """Hold wall force correlations and block-averaged normal pressures.

    Parameters
    ----------
    mean_wall_force : numpy.ndarray
        One-dimensional force time series, (top - bottom) / 2, in
        (kcal / mol) / angstrom. The average is across walls, not time.
    top_force_acf : numpy.ndarray
        Autocorrelation of the top wall force, indexed by sample lag.
    bottom_force_acf : numpy.ndarray
        Autocorrelation of the bottom wall force, indexed by sample lag.
    mean_wall_force_acf : numpy.ndarray
        Autocorrelation of mean_wall_force, indexed by sample lag.
    pressure_by_m : numpy.ndarray
        Shape (M_factor_max - 1, 3), with columns for the block-length
        multiplier M, mean pressure in atm, and standard error in atm.
        Pressure and error are NaN where fewer than two complete blocks
        are available. Incomplete trailing blocks are discarded.

    Notes
    -----
    Autocorrelation normalization follows maicos.lib.math.correlation.
    Arrays store numeric magnitudes without Pint units attached.
    """

    mean_wall_force: NDArray
    top_force_acf: NDArray
    bottom_force_acf: NDArray
    mean_wall_force_acf: NDArray
    pressure_by_m: NDArray

    def save_auto_correlation_functions(
        self,
        filename: str | Path | None = None,
        acf_range: Literal["half", "full"] = "half",
    ) -> Path:
        """Save force auto-correlations up to a lag cutoff without overwriting.

        Parameters
        ----------
        filename : str or pathlib.Path, optional
            Output path, defaulting to "force_acfs.dat" when None. The parent
            directory must already exist. Existing filenames are avoided by
            appending a numeric suffix before the extension.
        acf_range : {"half", "full"}, optional
            Save through lag N // 2, inclusive, for "half" (the default),
            or all available lags for "full", where N is the ACF length.

        Returns
        -------
        pathlib.Path
            Actual output path.

        Raises
        ------
        ValueError
            If auto-correlations are empty, not one-dimensional, or have
            different lengths, or acf_range is neither "half" nor "full".
        OSError
            If the output file cannot be created or written.

        Notes
        -----
        Columns are zero-based lag in samples, top force ACF, bottom force
        ACF, and mean wall force ACF. Lag is not physical time. ACF values
        retain the normalization produced by maicos.lib.math.correlation.
        The stored ACF arrays are not modified by the export cutoff.
        """
        acfs = [np.asarray(acf, dtype=float) for acf in (
            self.top_force_acf,
            self.bottom_force_acf,
            self.mean_wall_force_acf,
        )]
        if any(acf.ndim != 1 or acf.size == 0 for acf in acfs):
            raise ValueError("Auto-correlations must be nonempty 1D arrays")
        if len({acf.size for acf in acfs}) != 1:
            raise ValueError("Auto-correlations must have the same length")

        n_lags = acfs[0].size
        if not isinstance(acf_range, str) or acf_range not in ("half", "full"):
            raise ValueError('acf_range must be "half" or "full"')
        stop = n_lags // 2 + 1 if acf_range == "half" else n_lags
        data = np.column_stack((np.arange(stop), *(acf[:stop] for acf in acfs)))
        path = Path("force_acfs.dat" if filename is None else filename)
        candidate = path
        counter = 1
        while True:
            try:
                output = candidate.open("x")
            except FileExistsError:
                candidate = path.with_name(
                    f"{path.stem}_{counter}{path.suffix}"
                )
                counter += 1
            else:
                break
        with output:
            np.savetxt(
                output,
                data,
                fmt=["%d", "%.18e", "%.18e", "%.18e"],
                header=(
                    "ACF normalization: maicos.lib.math.correlation\n"
                    "lag[samples] top_force_acf bottom_force_acf "
                    "mean_wall_force_acf"
                ),
            )
        return candidate

    def save_mean_wall_force(
        self,
        filename: str | Path | None = None
    ) -> Path:
        """Save the wall-averaged force time series without overwriting files.

        Parameters
        ----------
        filename : str or pathlib.Path, optional
            Output path, defaulting to "mean_wall_force.dat" when None. The
            parent directory must already exist. Existing filenames are
            avoided by appending a numeric suffix before the extension.

        Returns
        -------
        pathlib.Path
            Actual output path.

        Raises
        ------
        ValueError
            If mean_wall_force is empty, not one-dimensional, or non-finite.
        OSError
            If the output file cannot be created or written.

        Notes
        -----
        Columns are zero-based sample index and mean wall force in
        (kcal / mol) / angstrom. The sample index is not physical time.
        """
        forces = np.asarray(self.mean_wall_force, dtype=float)
        if forces.ndim != 1 or forces.size == 0:
            raise ValueError("mean_wall_force must be a nonempty 1D array")
        if not np.all(np.isfinite(forces)):
            raise ValueError("mean_wall_force must contain only finite values")

        data = np.column_stack((np.arange(forces.size), forces))
        path = Path("mean_wall_force.dat" if filename is None else filename)
        candidate = path
        counter = 1
        while True:
            try:
                output = candidate.open("x")
            except FileExistsError:
                candidate = path.with_name(
                    f"{path.stem}_{counter}{path.suffix}"
                )
                counter += 1
            else:
                break
        with output:
            np.savetxt(
                output,
                data,
                fmt=["%d", "%.18e"],
                header="sample_index mean_wall_force[kcal/(mol*angstrom)]",
            )
        return candidate

    def save_pressure_by_m(
        self,
        filename: str | Path | None = None,
    ) -> Path:
        """Save pressure estimates by block-length multiplier without overwriting.

        Parameters
        ----------
        filename : str or pathlib.Path, optional
            Output path, defaulting to "pressure_by_m.dat" when None. The
            parent directory must already exist. Existing filenames are
            avoided by appending a numeric suffix before the extension.

        Returns
        -------
        pathlib.Path
            Actual output path.

        Raises
        ------
        ValueError
            If pressure_by_m is not a nonempty (n, 3) array, M values are not
            finite integers of at least 2, pressure or error values are
            infinite, or standard errors are negative.
        OSError
            If the output file cannot be created or written.

        Notes
        -----
        Columns are M, mean pressure in atm, and standard error in atm.
        NaN pressure and error values are preserved for unavailable estimates.
        """
        data = np.asarray(self.pressure_by_m, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3 or data.shape[0] == 0:
            raise ValueError("pressure_by_m must be a nonempty (n, 3) array")
        m_values, pressures, errors = data.T
        if (not np.all(np.isfinite(m_values))
                or np.any(m_values < 2)
                or np.any(m_values != np.floor(m_values))):
            raise ValueError("M values must be finite integers of at least 2")
        if np.any(np.isinf(pressures)) or np.any(np.isinf(errors)):
            raise ValueError(
                "Pressure and standard error must be finite or NaN")
        if np.any(errors < 0):
            raise ValueError("Standard errors must be nonnegative or NaN")

        path = Path("pressure_by_m.dat" if filename is None else filename)
        candidate = path
        counter = 1
        while True:
            try:
                output = candidate.open("x")
            except FileExistsError:
                candidate = path.with_name(
                    f"{path.stem}_{counter}{path.suffix}"
                )
                counter += 1
            else:
                break
        with output:
            np.savetxt(
                output,
                data,
                fmt=["%d", "%.18e", "%.18e"],
                header="M mean_pressure[atm] standard_error[atm]",
            )
        return candidate
