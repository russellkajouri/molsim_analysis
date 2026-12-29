<div align="center">

# 🧪 molsim-analysis

**A tiny toolkit for molecular simulation analysis.**

Density profiles · Free-energy profiles · Slit-normal pressure

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Version 0.1.0](https://img.shields.io/badge/version-0.1.0-6C63FF)
![Units with Pint](https://img.shields.io/badge/units-Pint-00897B)

</div>

---

Compute a few useful properties from molecular simulations, with a focus on
fluids in slit confinement. Built on **MDAnalysis**, **NumPy**, **MAICoS**, and
**Pint**, this small package turns trajectories and wall forces into results
you can inspect, save, and plot.

## ✨ What can it compute?

| Property | What you get |
| :--- | :--- |
| **Number density** | Profiles along z, counting atoms or residue centers of mass |
| **Potential of mean force** | Density-derived PMFs relative to a bulk-like reference region |
| **Normal pressure** | Mean slit-normal pressure from top and bottom wall forces |
| **Statistical uncertainty** | Correlation-based block estimates of standard errors |

## 📦 Installation

Requires **Python 3.10 or newer**. From the package directory:

```bash
pip install .
```

For development or optional plotting support:

```bash
pip install -e .       # editable installation
pip install '.[plot]'  # include matplotlib
```

## 🚀 From trajectory to density

Load a LAMMPS topology and trajectory, choose an atom selection, and compute:

```python
from pint import UnitRegistry
from molsim_analysis import Compute

ureg = UnitRegistry()
analysis = Compute()
analysis.read_trajectories("system.data", "trajectory.dump")

density = analysis.density_profile(
    groups="all",
    compounds="atoms",
    dz=[1 * ureg.angstrom],
)

density.save("density.dat")
```

**Your units, converted automatically.** Each `dz` entry is a scalar Pint
quantity with length units: `1 * ureg.angstrom`, `0.1 * ureg.nm`, and
`100 * ureg.pm` describe the same requested width. Omitting `dz` uses
**0.01 nm** for every selection.

### Multiple selections, independent widths

Provide one width and counting mode per selection. Adapt the type IDs to your
own topology:

```python
density = analysis.density_profile(
    groups=["type 1", "type 2"],
    compounds=["atoms", "residues"],
    dz=[1 * ureg.angstrom, 0.02 * ureg.nm],
    start=0,
    step=10,
)
```

Each selection produces an array in `density.profiles`:

| Column | Quantity | Unit |
| :--- | :--- | :--- |
| `0` | Bin center | nm |
| `1` | Number density | nm⁻³ |
| `2` | Standard error | nm⁻³ |

## 🌡️ Density to free energy

For an equilibrium molecular density profile, select a bulk-like reference
region and supply the thermal energy in your preferred energy units:

```python
pmf, bulk_density, bulk_error = density.gives_PMF(
    selection=1,                  # second profile from the example above
    bulk_like_region=(0.8, 1.2),  # nm; choose a region in your own system
    kT=2.494 * ureg.kJ / ureg.mol,  # approximately RT at 300 K
)
```

The returned array contains position in nm, PMF in kcal/mol, and approximate
standard error in kcal/mol. The method also returns the bulk density and its
standard error. `kT` must be a positive scalar Pint molar energy.

## 🧭 Before you compute

- **Box:** density analysis requires fixed, orthogonal box dimensions.
- **Coordinates:** input coordinates are assumed to be in angstroms.
- **Molecules:** residue counting requires masses and whole molecules; coordinates
  are not unwrapped or wrapped automatically.
- **Uncertainty:** standard errors can be `NaN` when too few complete blocks are
  available.
- **Formats:** `read_trajectories()` defaults to LAMMPS `DATA` and `LAMMPSDUMP`.
  Set `topology_format` and `format` to use other MDAnalysis readers.

---

<div align="center">

<sub>Small package. A few useful observables.</sub>

</div>
