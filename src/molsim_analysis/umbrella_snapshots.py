"""Select trajectory snapshots for umbrella-sampling windows."""

from pathlib import Path

import numpy as np
from MDAnalysis.core.groups import AtomGroup
from MDAnalysis.lib.log import ProgressBar
from pint import Quantity


def _extract_umbrella_snapshots(
    self,
    dz: Quantity | None = None,
    des_range: tuple[float, float] | None = None,
    massless: AtomGroup | None = None,
    pullgroup: AtomGroup | None = None,
    refgroup: AtomGroup | None = None,
    sampling_data_address: str | Path = 'sampling_PMF',
):
    """Write nearest-frame snapshots and return their trajectory indices.

    ``des_range`` contains COM separations in angstrom. Windows start at
    the larger of its lower bound and the reference group's upper surface
    relative to its COM, and exclude the upper bound. Distances are absolute
    z separations; this assumes that both groups share the intended periodic
    image. Fragment unwrapping requires bonds and valid box dimensions.

    ``massless`` is an optional compatibility argument. It does not change
    topology masses; COM calculations use the masses already in the Universe.
    ``position.dat`` records target centers, while ``selected_positions.dat``
    records actual separations. Existing output files are overwritten.
    """
    if not isinstance(dz, Quantity):
        raise ValueError('dz must be a positive scalar length Quantity')
    dz = np.asarray(dz.to('angstrom').magnitude)
    if dz.ndim != 0 or not np.isfinite(dz) or dz <= 0:
        raise ValueError('dz must be a finite positive scalar length')
    dz = float(dz)

    universe = self.universe
    for name, atoms in (('pullgroup', pullgroup), ('refgroup', refgroup)):
        if not isinstance(atoms, AtomGroup) or atoms.n_atoms == 0:
            raise ValueError(f'{name} must be a nonempty AtomGroup')
        if atoms.universe is not universe:
            raise ValueError(f'{name} must belong to self.universe')
        if not np.isfinite(atoms.masses).all() or atoms.total_mass() <= 0:
            raise ValueError(
                f'{name} must have finite masses and positive total mass')
    if massless is not None:
        if not isinstance(massless, AtomGroup) or massless.universe is not universe:
            raise ValueError('massless must be an AtomGroup from self.universe')

    if not isinstance(des_range, tuple) or len(des_range) != 2:
        raise ValueError(
            'des_range must be a pair of finite distances in angstrom')
    try:
        bounds = np.asarray(des_range, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            'des_range must contain numeric distances in angstrom') from exc
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or np.any(bounds < 0):
        raise ValueError(
            'des_range must contain two finite nonnegative distances')
    lower, upper = sorted(bounds)
    if lower == upper:
        raise ValueError('des_range must have distinct bounds')
    if len(universe.trajectory) == 0:
        raise ValueError('trajectory must contain at least one frame')

    output_dir = Path(sampling_data_address)
    original_frame = universe.trajectory.frame
    try:
        # Read frame zero explicitly so the window grid is independent of the
        # caller's current trajectory position. Unwrap every subsequently read frame.
        universe.trajectory[0]
        universe.atoms.unwrap(compound='fragments')
        com_pullgroup = pullgroup.center_of_mass()
        com_refgroup = refgroup.center_of_mass()
        max_refgroup = refgroup.positions[:, 2].max()
        lower = max(lower, max_refgroup - com_refgroup[2])
        if not np.isfinite(lower) or lower >= upper:
            raise ValueError('no windows remain above the reference surface')
        des_pos = np.arange(lower, upper, dz)
        if des_pos.size == 0:
            raise ValueError('des_range and dz produce no windows')

        self.logger.info('pull COM  %7.3f %7.3f %7.3f', *com_pullgroup)
        self.logger.info('ref  COM  %7.3f %7.3f %7.3f', *com_refgroup)
        self.logger.info('ref max z coordinate %.3f', max_refgroup)
        self.logger.info('n_atoms (ref): %d', refgroup.n_atoms)

        distances = []
        for _ in ProgressBar(universe.trajectory):
            universe.atoms.unwrap(compound='fragments')
            distances.append(abs(refgroup.center_of_mass()[
                             2] - pullgroup.center_of_mass()[2]))
        distances = np.asarray(distances)
        if not np.isfinite(distances).all():
            raise ValueError('trajectory contains nonfinite COM separations')

        frames = np.asarray(
            [np.argmin(np.abs(distances - target)) for target in des_pos],
            dtype=int,
        )
        selected = distances[frames]
        if np.unique(frames).size != frames.size:
            self.logger.warning(
                'Multiple umbrella windows select the same trajectory frame')
        if np.any(np.abs(selected - des_pos) > dz / 2):
            self.logger.warning(
                'Some selected separations differ from target centers by more than dz/2')

        output_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(output_dir / 'position.dat', des_pos, fmt='%12.8f')
        np.savetxt(output_dir / 'selected_positions.dat',
                   selected, fmt='%12.8f')
        for i, index in enumerate(ProgressBar(frames)):
            universe.trajectory[int(index)]
            universe.atoms.unwrap(compound='fragments')
            universe.atoms.write(
                str(output_dir / f'conf_umbrella_window{i}.data'))
        return frames
    finally:
        universe.trajectory[original_frame]
