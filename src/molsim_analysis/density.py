"""Implement z-axis residue density profiles for Compute instances."""

import numpy as np
from maicos.lib.math import correlation_time
from MDAnalysis.lib.log import ProgressBar
from pint import Quantity

from .results import DensityProfileResult


def density_profile(
    self,
    start: int = 0,
    end: int | float = np.inf,
    step: int = 1,
    M_factor: int = 100,
    dz: list[Quantity] | None = None,
    groups: list | str | None = None,
    compounds: list | str | None = None,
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
    M_factor : int, optional
        Positive integer multiplier for the block length used to estimate
        standard errors. Defaults to 100. For each bin, the block length
        in sampled frames is M_factor * max(1, ceil(1 + 2 * tau)), where
        tau is the estimated correlation time in sampled-frame units.
        Larger values produce longer blocks and fewer block averages.
        For nonconstant series, the standard error is NaN if fewer than
        two complete blocks are available.
    dz : list[Quantity], optional
        Positive, finite scalar Pint lengths, converted to nm,
        one per selection in the same order as groups.
        None uses 0.01 nm for every selection. Each profile divides the
        box into equal bins whose actual width is at most its requested
        width. For example, use [ureg.Quantity(1, "angstrom")].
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
        One (nbins, 3) array per selection; nbins may differ between selections.
        Columns contain bin center
        in nm, number density in nm^-3, and standard error in nm^-3.
        Call the result's save() method to write the profiles to files.

    Raises
    ------
    TypeError
        If a supplied bin width is not a Pint quantity.
    pint.DimensionalityError
        If a supplied bin width does not have length units.
    ValueError
        If parameters are invalid, selections are empty, no frames are
        selected, box dimensions are invalid or change, the box is not
        orthogonal, or counted positions are non-finite.

    Notes
    -----
    Residue mode uses only the selected atoms of each residue and
    requires masses. Atom mode counts each selected atom and does not
    require masses. Coordinates are assumed to be in angstroms and are
    converted to nm. Residues must already be whole; this method does
    not unwrap or wrap coordinates. Centers outside [0, Lz] are
    excluded with a warning.

    Standard errors use correlation-based block averaging. Unavailable
    estimates are NaN; constant series have zero error for two or more
    frames. Profiles are also stored in self.num_dens_profile. Calls
    update analysis attributes and advance the shared trajectory reader.
    """
    for name, value, minimum in (("start", start, 0), ("step", step, 1)):
        if isinstance(value, bool) or \
                not isinstance(value, (int, np.integer)) or \
                value < minimum:
            raise ValueError(f"Invalid {name}: {value!r}")

    if end != np.inf and (
        isinstance(end, bool)
        or not isinstance(end, (int, np.integer))
        or end < 0
    ):
        raise ValueError(f"Invalid end: {end!r}")

    if isinstance(groups, str):
        selections = [groups]
    elif isinstance(groups, list) \
            and groups \
            and all(isinstance(g, str) for g in groups):
        selections = groups
    else:
        raise ValueError(
            "groups must be a selection string or a nonempty list of strings")

    if dz is None:
        widths = [0.01] * len(selections)
        self.logger.warning(
            "dz values are not selected, default 0.01 nm each selection")
    elif isinstance(dz, list) and len(dz) == len(selections):
        widths = []
        for width in dz:
            if not isinstance(width, Quantity):
                raise TypeError(
                    "Each dz must be a Pint quantity with length units")
            widths.append(width.to("nm").magnitude)
    else:
        raise ValueError(
            "dz must be None or a list with one width per selection")
    if any(
        isinstance(width, (bool, np.bool_))
        or not isinstance(width, (int, float, np.integer, np.floating))
        or not np.isfinite(width)
        or width <= 0
        for width in widths
    ):
        raise ValueError("Each dz must be a positive finite number in nm")

    if compounds is None:
        counting_modes = ["residues"] * len(selections)
    elif isinstance(compounds, str):
        counting_modes = [compounds] * len(selections)
    elif isinstance(compounds, list) and len(compounds) == len(selections):
        counting_modes = list(compounds)
    else:
        raise ValueError(
            "compounds must be a string or a list matching groups")
    if any(not isinstance(mode, str) or mode not in ("atoms", "residues")
           for mode in counting_modes):
        raise ValueError("Each compound mode must be 'atoms' or 'residues'")

    u = self.universe

    self.groups = [u.select_atoms(selection) for selection in selections]
    for selection, group in zip(selections, self.groups):
        if len(group) == 0:
            raise ValueError(f"Selection contains no atoms: {selection!r}")

    self.start, self.end, self.step = slice(
        start, None if end == np.inf else end, step
    ).indices(len(u.trajectory))
    frames = u.trajectory[self.start: self.end: self.step]
    self.n_frames = len(frames)
    if self.n_frames == 0:
        raise ValueError("No trajectory frames selected")
    self.logger.info("start=%d end=%d step=%d n_frames=%d",
                     self.start, self.end, self.step, self.n_frames)

    u.trajectory[self.start]
    self.box = u.dimensions.copy()
    if not np.all(np.isfinite(self.box)) or np.any(self.box[:3] <= 0):
        raise ValueError("Invalid box dimensions")
    if not np.allclose(self.box[3:], 90):
        raise ValueError("density_profile requires an orthogonal box")
    self.dz = [float(width) for width in widths]
    self.s_area = float(self.box[0] * self.box[1]) * 0.01
    lz_nm = float(self.box[2]) * 0.1
    self.nbins = [int(np.ceil(lz_nm / width)) for width in self.dz]
    self.bin_edges = [np.linspace(0, lz_nm, nbins + 1) for nbins in self.nbins]
    self.bin_volumes = [self.s_area *
                        np.diff(edges) for edges in self.bin_edges]
    self.n_counts = [
        np.zeros((self.n_frames, nbins), dtype=int)
        for nbins in self.nbins
    ]

    for tid, ts in enumerate(ProgressBar(frames)):
        if not np.allclose(ts.dimensions, self.box):
            raise ValueError(
                "density_profile requires fixed box dimensions")
        for gid, group in enumerate(self.groups):
            if counting_modes[gid] == "atoms":
                z_nm = group.positions[:, 2] * 0.1
            else:
                z_nm = group.center_of_mass(compound="residues")[:, 2] * 0.1
            if not np.all(np.isfinite(z_nm)):
                raise ValueError(
                    f"Nonfinite counted positions in group {gid}")
            counts, _ = np.histogram(z_nm, bins=self.bin_edges[gid])
            if counts.sum() != len(z_nm):
                self.logger.warning(
                    "Frame %d group %d: %d counted positions outside histogram range",
                    ts.frame, gid, len(z_nm) - counts.sum(),
                )
            self.n_counts[gid][tid] = counts
    self.logger.info("histogram was computed")

    self.num_dens_profile = []
    for gid, counts in enumerate(self.n_counts):
        edges = self.bin_edges[gid]
        centers = (edges[:-1] + edges[1:]) / 2
        statistics = np.full((self.nbins[gid], 2), np.nan)
        for bin_id, values in enumerate(counts.T):
            statistics[bin_id, 0] = values.mean()
            if np.all(values == values[0]):
                statistics[bin_id,
                           1] = 0.0 if self.n_frames > 1 else np.nan
                continue

            if self.n_frames < 4:
                continue

            tau = np.nan
            for method in ("sokal", "chodera"):
                try:
                    tau = correlation_time(values, method=method)
                except (ValueError, IndexError, UnboundLocalError):
                    tau = np.nan
                if np.isfinite(tau) and tau != -1:
                    break
            if not np.isfinite(tau) or tau == -1:
                self.logger.warning(
                    "Cannot estimate correlation time: group %d bin %d", gid, bin_id)
                continue

            # eff_number is g_factor, 1 + 2 * tau
            eff_number = max(1, int(np.ceil(1 + 2 * tau)))
            blocksize = M_factor * eff_number
            if self.n_frames // blocksize < 2:
                self.logger.warning(
                    "Too few blocks: group %d bin %d", gid, bin_id)
                continue

            _, block_stddev, blocks = self._block_averaging(
                d=values, blocksize=blocksize
            )
            statistics[bin_id, 1] = block_stddev / np.sqrt(len(blocks))
        self.num_dens_profile.append(np.column_stack((
            centers,
            statistics[:, 0] / self.bin_volumes[gid],
            statistics[:, 1] / self.bin_volumes[gid],
        )))

    return DensityProfileResult(
        profiles=self.num_dens_profile, selections=list(selections)
    )
