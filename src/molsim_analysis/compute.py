"""Load simulation trajectories and expose confinement analysis methods."""

import logging
import sys
import time
from pathlib import Path, PurePath

import MDAnalysis as mda
import numpy as np
from MDAnalysis.core.groups import AtomGroup
from numpy.typing import NDArray
from pint import Quantity, UnitRegistry

from .density import density_profile as _density_profile
from .pressure import (
    mean_pressure_on_slit_normal as _mean_pressure_on_slit_normal,
)
from .results import DensityProfileResult, MeanPressureResult
from .umbrella_snapshots import _extract_umbrella_snapshots


class Compute:
    """Configure logging, load simulation files, and compute observables.

    Construction configures logging only. Call :meth:`read_trajectories` before
    running analysis methods, which use the loaded MDAnalysis Universe stored
    in ``self.universe``. Density calculations return a DensityProfileResult
    and retain profiles on this instance.

    All instances share the Pint unit registry ``ureg``. Use ``Q_(value, unit)``
    to attach units to scalars or arrays, then ``.to(unit)`` to convert them.
    Unit conversion is explicit; loading a trajectory does not change its units.

    Examples
    --------
    >>> analysis = Compute()
    >>> analysis.read_trajectories("system.data", "trajectory.dump")
    """

    ureg = UnitRegistry()
    Q_ = ureg.Quantity

    def __init__(self, logfilename: str = 'log.compute') -> None:
        """Configure file and console logging and write a startup banner.

        Parameters
        ----------
        logfilename : str, optional
            Log output path. Defaults to "log.compute".

        Notes
        -----
        Replaces existing root logging handlers. All enabled records go to
        the file; records below ERROR go to stdout, and ERROR and CRITICAL
        go to stderr. The logging threshold is INFO. No topology or trajectory
        is loaded until read_trajectories() is called.
        """
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.addFilter(lambda record: record.levelno < logging.ERROR)
        stderr_handler = logging.StreamHandler(sys.stderr)
        stderr_handler.setLevel(logging.ERROR)
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s: %(message)s",
            handlers=[
                logging.FileHandler(logfilename),
                stdout_handler,
                stderr_handler,
            ],
            force=True,
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(
            "\n\n"
            "+----------------------------------------------------------+\n"
            "|                         COMPUTE                          |\n"
            "|             Molecular trajectory analysis                |\n"
            "+----------------------------------------------------------+\n"
            "  Started: %s\n"
            "+----------------------------------------------------------+",
            time.asctime(),
        )

    def read_trajectories(
        self,
        datafilename: str | None = None,
        trjfilename: list | str | None = None,
        format: str = "LAMMPSDUMP",
        topology_format: str = "DATA",
        timestep: float = 1.0,
        **kwargs,
    ):
        """Load a topology and one trajectory into ``self.universe``.

        Parameters
        ----------
        datafilename : str, required
            Path to an existing topology file. The default None is rejected.
        trjfilename : str, required
            Path to an existing trajectory file. The default None is rejected.
            Lists are checked for existing paths but are not supported.
        format : str, optional
            MDAnalysis trajectory reader format; defaults to "LAMMPSDUMP".
        topology_format : str, optional
            MDAnalysis topology reader format; defaults to "DATA".
        timestep : float, optional
            Frame spacing passed to the reader as dt, in ps. Defaults to 1.0.
        **kwargs
            Additional keyword arguments passed to MDAnalysis.Universe.

        Returns
        -------
        None
            The loaded Universe and reader settings are stored on this instance.

        Raises
        ------
        ValueError
            If either filename is None, trjfilename is neither a string nor a
            list, or a supplied path does not exist.
        NotImplementedError
            If a list of trajectory files is supplied.

        Notes
        -----
        Uses the logger configured during construction. Paths are resolved
        relative to the current working directory. Stores the topology parent
        directory and basename as prefix and datafile, and the trajectory
        basename as trjfilename. The trjprefix attribute exists only when the
        trajectory and topology parent directories differ.

        A successful call replaces self.universe. Reader errors from
        MDAnalysis propagate to the caller; loading is not transactional, so
        a failed call can leave file metadata changed. Existing analysis
        results are not cleared when a new trajectory is loaded.
        """
        if datafilename is None:
            raise ValueError("Not defined datafile name")

        if trjfilename is None or not isinstance(trjfilename, (str, list)):
            raise ValueError("Not defined properly trajectory filename")

        if not Path(datafilename).exists():
            raise ValueError(f"Not found {datafilename}")

        if isinstance(trjfilename, list):
            for address in trjfilename:
                if not Path(address).exists():
                    raise ValueError(f"Not found {address}")
        else:
            if not Path(trjfilename).exists():
                raise ValueError(f"Not found {trjfilename}")

        self.prefix = PurePath(datafilename).parent
        self.datafile = PurePath(datafilename).name
        if not isinstance(trjfilename, str):
            raise NotImplementedError(
                "this code can not handle multiple trajectory files.")
        else:
            self.trjprefix = PurePath(trjfilename).parent
            self.trjfilename = PurePath(trjfilename).name
            if self.trjprefix == self.prefix:
                del self.trjprefix
        prefix = getattr(self, "trjprefix", None)

        self.format = format
        self.topology_format = topology_format
        self.dt = timestep

        self.logger.info("%-20s %s", "parent dir", str(self.prefix))
        self.logger.info("%-20s %s", "datafile", str(self.datafile))

        if prefix is not None:
            self.logger.info("%-20s %s", "parent trj dir", self.trjprefix)

        self.logger.info("%-20s %s", "trj file", self.trjfilename)

        self.logger = logging.getLogger(__name__)
        self.universe = mda.Universe(
            datafilename, trjfilename,
            topology_format=self.topology_format, format=self.format,
            dt=self.dt, **kwargs
        )
        pass

    def _block_averaging(
        self,
        d: NDArray | None = None,
        blocksize: int | None = None
    ) -> tuple:
        """Split a one-dimensional series into complete blocks and summarize it.

        Parameters
        ----------
        d : numpy.ndarray
            One-dimensional numeric observations in time order.
        blocksize : int
            Positive number of observations per block. At least two complete
            blocks are needed for a finite sample standard deviation.

        Returns
        -------
        mean : float
            Mean of observations in complete blocks.
        block_stddev : float
            Sample standard deviation of block means, using ddof=1.
        blocks : numpy.ndarray
            Array with shape (nblocks, blocksize).

        Raises
        ------
        ValueError
            If d or blocksize is omitted.

        Notes
        -----
        Trailing observations that do not fill a block are discarded.
        """

        if d is None or blocksize is None:
            raise ValueError('bad input ...')

        nblocks = d.size // blocksize
        blocks = d[:nblocks * blocksize].reshape(nblocks, blocksize)
        return (blocks.mean(), blocks.mean(axis=1).std(ddof=1), blocks)

    def density_profile(
        self,
        start: int = 0,
        end: int = np.inf,
        step: int = 1,
        dz: list[Quantity] | None = None,
        groups: list | str | None = None,
        compounds: list | str | None = None,
        M_factor: int = 100,
    ) -> DensityProfileResult:
        """Compute atom or residue number density along the simulation box z axis.

        Parameters
        ----------
        self : Compute
            Analysis instance providing a Universe, logger, and block averaging.
        start : int, optional
            First frame index, inclusive. Defaults to 0.
        end : int, optional
            Final frame index, exclusive. The default np.inf uses all remaining
            frames. Frame indices beyond the trajectory are clipped.
        step : int, optional
            Positive frame stride. Defaults to 1.
        dz : list[pint.Quantity], optional
            Positive, finite scalar Pint lengths converted to nm, one per selection in the same
            order as groups. None uses 0.01 nm for every selection. Each
            profile uses equal bins whose actual width is at most its
            requested width. For example, use [self.Q_(1, "angstrom")].
        M_factor : int, optional
            Positive integer multiplier for the block length used to estimate
            standard errors. Defaults to 100. For each bin, the block length
            in sampled frames is M_factor * max(1, ceil(1 + 2 * tau)), where
            tau is the estimated correlation time in sampled-frame units.
            Larger values produce longer blocks and fewer block averages.
            For nonconstant series, the standard error is NaN if fewer than
            two complete blocks are available.
        groups : str or list of str
            Required MDAnalysis selection string or nonempty list of strings.
            Each selection must contain atoms and defines a separate profile.
        compounds : str or list of str, optional
            Counting mode: "atoms" bins individual atom positions; "residues"
            bins one center of mass per selected residue. A string applies to
            every selection; a list must have one entry per selection, in the
            same order as groups. Defaults to "residues" when None. Use "atoms"
            for fixed carbon walls and "residues" for molecular density.

        Returns
        -------
        DensityProfileResult
            One (nbins, 3) array per selection; nbins may differ between
            selections. Columns contain bin center
            in nm, number density in nm^-3, and standard error in nm^-3.
            Call the result's save() method to write the profiles to files.

        Raises
        ------
        ValueError
            If parameters are invalid, selections are empty, no frames are
            selected, box dimensions are invalid or change, the box is not
            orthogonal, or counted positions are nonfinite.

        Notes
        -----
        Residue mode uses only the selected atoms of each residue and requires
        masses. Atom mode counts each selected atom and does not require masses. Coordinates are assumed to be in
        angstroms and are converted to nm. Residues must already be whole;
        this method does not unwrap or wrap coordinates. Centers outside
        [0, Lz] are excluded with a warning.

        Standard errors use correlation-based block averaging. Unavailable
        estimates are NaN; constant series have zero error for two or more
        frames. Profiles are also stored in self.num_dens_profile. Calls
        update analysis attributes and advance the shared trajectory reader.
        """
        return _density_profile(
            self, start=start, end=end, step=step, dz=dz, groups=groups,
            compounds=compounds, M_factor=M_factor
        )

    def mean_pressure_on_slit_normal(
        self,
        top_force: Quantity | None = None,
        bottom_force: Quantity | None = None,
        surface_area: Quantity | None = None,
        M_factor_max: int | None = None,
    ) -> MeanPressureResult:
        """Compute mean normal slit pressure from top and bottom wall forces.

        Parameters
        ----------
        top_force, bottom_force : pint.Quantity
            Signed wall-normal force time series with units convertible to
            (kcal / mol) / angstrom. The wall-averaged force is computed as
            (top_force - bottom_force) / 2. Construct quantities using
            ``analysis.Q_(values, "(kcal / mol) / angstrom")``.
        surface_area : pint.Quantity
            Positive, finite scalar wall area with units convertible to
            square angstroms, such as ``analysis.Q_(10, "nm**2")``.
        M_factor_max : int
            Maximum block-length multiplier, at least 2. Estimates are
            computed for each integer multiplier from 2 through this value.

        Returns
        -------
        MeanPressureResult
            Wall-averaged force time series, force autocorrelations, and
            pressure estimates by block-length multiplier. The pressure_by_m
            columns are M, mean pressure in atm, and standard error in atm.
            Pressure and error are NaN when fewer than two complete blocks
            are available. The result provides methods to save these arrays.

        Raises
        ------
        TypeError
            If a force input or surface_area is not a Pint quantity.
        pint.DimensionalityError
            If force or area units are incompatible with the expected units.
        ValueError
            If required inputs are missing, force inputs are empty,
            surface_area is not a positive, finite scalar, or M_factor_max
            is less than 2.

        Notes
        -----
        Delegates to the pressure analysis implementation. No loaded Universe
        is required; read_trajectories() need not be called first. Input
        validation and unit conversions are performed by the implementation.
        """
        return _mean_pressure_on_slit_normal(
            self, ftop=top_force, fbot=bottom_force,
            surface_area=surface_area, M_factor_max=M_factor_max
        )

    def extract_umbrella_snapshots(
        self,
        dz: Quantity | None = None,
        des_range: tuple[float, float] | None = None,
        massless: AtomGroup | None = None,
        pullgroup: AtomGroup | None = None,
        refgroup: AtomGroup | None = None,
        sampling_data_address: str | Path = 'sampling_PMF',
    ) -> NDArray[np.int_]:
        """Write umbrella-window snapshots and return selected frame indices.

        Supply a positive scalar length Quantity for ``dz``, a pair of
        nonnegative COM separations in angstrom for ``des_range``, and
        nonempty ``pullgroup`` and ``refgroup`` AtomGroups from the loaded
        Universe. The upper range bound is excluded; the lower bound is
        adjusted to the reference group's upper surface relative to its COM.

        ``sampling_data_address`` is the output directory, created if needed.
        Existing output files are overwritten. ``position.dat`` contains
        target centers and ``selected_positions.dat`` contains actual
        separations. ``massless`` is an optional compatibility argument and
        does not alter topology masses.

        Requires bonds and valid box dimensions for fragment unwrapping.
        Groups must occupy the intended relative periodic image. The original
        trajectory frame is restored after sampling.
        """
        return _extract_umbrella_snapshots(
            self,
            dz=dz,
            des_range=des_range,
            massless=massless,
            pullgroup=pullgroup,
            refgroup=refgroup,
            sampling_data_address=sampling_data_address,
        )
