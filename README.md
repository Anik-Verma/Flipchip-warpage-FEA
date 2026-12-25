# Flip-Chip Warpage Simulation

A 3D finite element model of how a flip-chip package (silicon die, underfill and organic substrate) warps and
builds up stress as it cools after underfill cure, written in Python with Gmsh and CalculiX. It checks the
solver against beam theory, includes the change in underfill behaviour at its glass transition, and studies
how die thickness and underfill expansion affect warpage and corner stress.

![Warpage of the quarter package](results/uz_contour_tdep.png)

*Quarter of the package after cooling, with deformation magnified 20 times. The substrate shrinks more than
the silicon, so the package bends into a dome.*

## Highlights

| Question | Result |
|----------|--------|
| Does the solver agree with theory? | Bi-material strip curvature is within 0.043% of Timoshenko's formula |
| How much does the package warp? | 101 µm across the substrate, 45 µm across the die (baseline) |
| Does the underfill glass transition matter? | Including it lowers die warpage from 49 to 45 µm |
| What does a thicker die do? | From 0.2 to 0.7 mm: about 29% less die warpage, about 10% more corner shear |
| What does a lower underfill CTE do? | From 40 to 25 ppm/K: 2.5 to 2.8 MPa less corner shear, little change in warpage |

The material properties are assumed values and the model has not been compared with measurements (see
[Limits](#limits)).

## Quick start

Needs Python and the CalculiX solver (it comes with [PrePoMax](https://prepomax.fs.um.si)). Tested on Windows.

```powershell
git clone https://github.com/Anik-Verma/Flipchip-warpage-FEA.git
cd Flipchip-warpage-FEA
pip install -r requirements.txt
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m pytest
python -m src.benchmark
```

## Model

| Part | Size (mm) | E (MPa) | Poisson ratio | CTE (ppm/K) |
|------|-----------|---------|---------------|-------------|
| Substrate | 20 x 20 x 0.80 | 25000 | 0.30 | 16 |
| Underfill, above 120 °C | 10 x 10 x 0.07 | 300 | 0.33 | 100 |
| Underfill, below 120 °C | 10 x 10 x 0.07 | 9000 | 0.33 | 30 |
| Silicon die | 10 x 10 x 0.50 | 130000 | 0.28 | 2.6 |

- Only a quarter of the package is modelled, using its two planes of symmetry.
- The package cools uniformly from 165 to 25 °C. All layers are perfectly bonded and linear elastic.
- The mesh is made of 20-node hexahedral elements (C3D20R).

**Glass transition.** The underfill is soft above 120 °C and stiff below it. A single linear solve would apply
the stiff value to the whole cool-down, so each temperature range is solved separately and the results are
added. The "constant properties" case uses the stiff values throughout.

## Verification

**Beam theory.** A silicon and substrate strip was compared with Timoshenko's bi-material formula.

| Mesh | Elements | Curvature (1/mm) | Error |
|------|----------|------------------|-------|
| coarse | 40 | -0.0021003 | 0.035% |
| medium | 320 | -0.0021005 | 0.045% |
| fine | 2560 | -0.0021005 | 0.043% |

**Mesh convergence.** Package and die warpage change by less than 0.1% between the medium and fine meshes.

**Single element.** A free underfill cube gives the expected thermal strain (-0.00735), and a fully held cube
gives the expected stress (79.41 MPa).

## Corner stress

The sharp corner where the die meets the underfill is a stress singularity: the peak value keeps rising as the
mesh is refined, so it cannot be used as a result. Stresses are instead averaged over a small fixed volume,
0.2 x 0.2 mm in plan, in the upper half of the underfill at the die corner.

![Stress convergence](results/stress_convergence.png)

| Mesh | Peak peel stress (MPa) | Averaged peel stress (MPa) | Averaged shear (MPa) |
|------|------------------------|----------------------------|----------------------|
| S1 | 15.3 | -18.19 | 38.66 |
| S2 | 37.1 | -17.41 | 38.04 |
| S3 | 75.4 | -17.32 | 37.84 |

The averaged values change by about 0.5% from S2 to S3. The averaged peel stress is negative, meaning
compression, so shear is the stress used to compare designs.

## Design study

Twelve cases: four die thicknesses (0.2, 0.35, 0.5, 0.7 mm) and three underfill CTE values below the glass
transition (25, 30, 40 ppm/K), run on the S2 mesh. Two extreme cases were repeated on a finer corner mesh and
differed by less than 1%.

![Main effects](results/main_effects.png)

Die thickness accounts for almost all of the change in die warpage. Shear depends on both: about 61% of its
variation comes from die thickness and 39% from underfill CTE, within the ranges studied.

![Trade-off between warpage and shear](results/pareto.png)

No design is best on both. A lower underfill CTE generally helps shear, while die thickness trades one result
against the other. All values are in [doe.csv](results/doe.csv), and interactions are shown in
[interaction.png](results/interaction.png).

## Reproducing the results

Run the scripts in this order, as later ones read earlier results.

| Script | Output in `results/` |
|--------|----------------------|
| `python -m src.benchmark` | `benchmark.csv` |
| `python -m src.package_model` | `warpage.csv`, `uz_contour.png` |
| `python -m src.tdep_model` | `warpage_tdep.csv`, `uz_contour_tdep.png` |
| `python -m src.stress_extract` | `corner_stress.csv`, `stress_convergence.png` |
| `python -m src.doe` | `doe.csv`, `doe_checks.json`, DOE figures |

Delete `results/doe.csv` after changing the model, otherwise old cases are reused.

## Project layout

```
src/
  timoshenko.py     # bi-material beam formula
  mesh_strip.py     # strip mesh and solver input
  mesh_package.py   # package and corner meshes, solver input
  run_ccx.py        # runs CalculiX and reads its output
  benchmark.py      # strip comparison with theory
  package_model.py  # warpage with constant properties
  tdep_model.py     # temperature-dependent underfill
  stress_extract.py # corner stress averaging
  doe.py            # design study
tests/              # pytest suite
results/            # tables and figures
```

## Limits

- Material properties are assumed, not taken from a supplier datasheet or measurement.
- No experimental validation, such as measured warpage.
- No solder bumps, copper traces or underfill fillet.
- No viscoelasticity or cure shrinkage.
- Substrate properties are constant and the same in all directions.

## Future work

- Use datasheet material values and compare warpage with published measurements.
- Add the underfill fillet and see how it changes the corner stress.
- Add substrate thickness and underfill stiffness to the design study.

## References

- S. Timoshenko, Analysis of bi-metal thermostats, Journal of the Optical Society of America 11 (1925).
- G. Dhondt, CalculiX CrunchiX User's Manual, https://www.dhondt.de/
- Gmsh, https://gmsh.info

## License

MIT. See [LICENSE](LICENSE).
