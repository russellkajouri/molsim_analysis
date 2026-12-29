# molsim-analysis

A tiny Python package for computing a few properties from molecular simulations,
with a focus on fluids in slit confinement. It uses MDAnalysis to read simulation
trajectories and provides simple tools for:

- Number density profiles along the z axis, counting atoms or residue centers of mass.
- Potentials of mean force (PMFs) derived from density profiles.
- Mean pressure normal to a slit, calculated from forces on the top and bottom walls.
- Statistical error estimates using correlation times and block averaging.

Results can be saved as text files for further analysis or plotting.

## Installation

Requires Python 3.10 or newer. From the package directory, run:

```bash
pip install .
```

For optional plotting support:

```bash
pip install '.[plot]'
```

## Example

Load a LAMMPS topology and trajectory, then compute an atomic number density profile:

```python
from molsim_analysis import Compute

analysis = Compute()
analysis.read_trajectories("system.data", "trajectory.dump")

density = analysis.density_profile(
    groups="all",
    compounds="atoms",
    dz=[0.01],  # requested bin width in nm
)
density.save("density.dat")
```

Each profile contains the bin center in nm, number density in nm⁻³, and its
standard error. Density analysis requires a fixed, orthogonal simulation box
and assumes coordinates are in angstroms. For molecular density, use
`compounds="residues"`; this requires masses and whole molecules.

Trajectory formats can be selected through the `format` and `topology_format`
arguments of `read_trajectories()`. The defaults are LAMMPS dump and DATA files.
