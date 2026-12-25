# Flip-Chip Warpage and Corner Stress FEA

Thermomechanical finite-element analysis of a quarter-symmetry silicon die /
underfill / organic substrate flip-chip package using Gmsh and CalculiX
(`C3D20R`), including analytical validation, temperature-dependent underfill
superposition, volume-averaged corner interface stress extraction, and a
12-case design of experiments (DOE).

## Method

- **Units:** mm, MPa, K (or °C differences).
- **Geometry (quarter symmetry, `z = 0` at bottom):**
  - Substrate: `10 x 10 x 0.80 mm` (`z = 0` to `0.80 mm`)
  - Underfill: `5 x 5 x 0.07 mm` (`z = 0.80` to `0.87 mm`)
  - Silicon die: `5 x 5 x t_die mm` (`z = 0.87` to `0.87 + t_die`, baseline `t_die = 0.50 mm`)
  - No fillet and no solder bumps.
- **Mesh:** Structured second-order 20-node hexahedra (`C3D20R`) generated with
  Gmsh 5.0.0 and reordered from Gmsh Hexahedron 20 connectivity to CalculiX
  `C3D20R` node ordering (`GMSH_TO_CCX_HEX20`). All layer interfaces share nodes.
- **Boundary conditions & loading:** `ux = 0` on `x = 0`, `uy = 0` on `y = 0`,
  `uz = 0` at `(0, 0, 0)`. Uniform cool-down from `165 °C` to `25 °C`
  (linear static, small deformation, perfect bond).
- **Temperature-dependent underfill (incremental superposition):** To avoid
  applying the stiff below-`Tg` modulus across the entire cool-down, each
  temperature interval is solved linearly with constant properties and
  `*EXPANSION, ZERO=T_start`, then nodal displacements and integration-point
  stresses are summed.
  - Constant properties:
    - Substrate: `E = 25000 MPa`, `nu = 0.30`, `CTE = 16e-6 1/K`
    - Silicon: `E = 130000 MPa`, `nu = 0.28`, `CTE = 2.6e-6 1/K`
  - Assumed underfill properties (not measured data):

    | Interval (°C) | E (MPa) | nu | CTE (1/K) |
    | --- | ---: | ---: | ---: |
    | 165 to 120 | 300 | 0.33 | 100e-6 |
    | 120 to 25 | 9000 | 0.33 | 30e-6 (DOE: 25e-6, 30e-6, 40e-6) |

- **Corner stress extraction:** Integration-point stresses (`*EL PRINT`, `S`,
  component order read from the `.dat` header as `sxx, syy, szz, sxy, sxz, syz`)
  are summed over both intervals and volume-averaged over whole `C3D20R`
  elements (8 equal-weight Gauss points per box element) in the upper half of
  the underfill corner: `x, y in [5 - a, 5]`, `z in [0.835, 0.87]`
  (primary `a = 0.2 mm`; sensitivity `a = 0.1 mm`). Peak integration-point `szz`
  is tracked only to demonstrate mesh divergence at the sharp bimaterial corner
  and is not reported as a design metric.

## Verification

### 1. Bi-Material Strip Benchmark (Timoshenko, 1925)

`src/timoshenko.py` computes the analytical curvature of a free silicon /
substrate strip (`-2.09957120e-03 1/mm` for `dT = -140 K`). `results/benchmark.csv`:

| Level | Elements | Nodes | FEA curvature (1/mm) | Analytical (1/mm) | Error (%) | Solve time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| coarse | 40 | 393 | -2.10031586e-03 | -2.09957120e-03 | -0.0355 | 0.128 |
| medium | 320 | 2117 | -2.10051559e-03 | -2.09957120e-03 | -0.0450 | 0.247 |
| fine | 2560 | 13401 | -2.10047294e-03 | -2.09957120e-03 | -0.0429 | 1.346 |

Medium-to-fine curvature change: `0.0020%`.

### 2. Package Mesh Convergence & Incremental Checks

Constant-property package (`results/warpage.csv`):

| Level | Elements | Nodes | Package warpage (mm) | Die warpage (mm) | Solve time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| coarse | 624 | 3349 | 1.12932000e-01 | 4.90012800e-02 | 0.783 |
| medium | 3584 | 17235 | 1.12694000e-01 | 4.89855800e-02 | 2.881 |
| fine | 11808 | 53595 | 1.12622000e-01 | 4.89846600e-02 | 14.256 |

Medium-to-fine change: package `0.0639%`, die `0.0019%`.

Temperature-dependent package (`results/warpage_tdep.csv`):

| Case | Mesh | Package warpage (mm) | Die warpage (mm) |
| --- | --- | ---: | ---: |
| constant | medium | 1.12694000e-01 | 4.89855800e-02 |
| constant | fine | 1.12622000e-01 | 4.89846600e-02 |
| temperature-dependent | medium | 1.01369000e-01 | 4.50437100e-02 |
| temperature-dependent | fine | 1.01314300e-01 | 4.50402100e-02 |

Medium-to-fine change (temperature-dependent): package `0.0540%`, die `0.0078%`.
Single-element C3D20R cube checks (`tests/test_tdep.py`): free expansion strain
`-0.0073500` in all three axes (`0.0000%` error vs `-0.00735`); fully fixed
stress `+79.4118 MPa` in all three axes (`0.0022%` error vs `+79.41 MPa`).
Cold two-interval vs Step 3A fine: package `0.00036%`, die `0.00001%`.
Split `120 -> 25 °C` interval check: medium `0.00010%`/`0.00021%`, fine
`0.00000%`/`0.00023%`.

### 3. Corner Stress Convergence & Equilibrium

`results/corner_stress.csv`:

| Mesh | a (mm) | szz (MPa) | txz (MPa) | tyz (MPa) | Shear resultant (MPa) | Peak szz (MPa) | Die warpage (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 0.2 | -18.188446 | 27.339568 | 27.339568 | 38.663988 | 15.323360 | 4.50417000e-02 |
| S1 | 0.1 | -27.379116 | 30.964611 | 30.964611 | 43.790574 | 15.323360 | 4.50417000e-02 |
| S2 | 0.2 | -17.407434 | 26.899344 | 26.899344 | 38.041417 | 37.147620 | 4.50353000e-02 |
| S2 | 0.1 | -22.467623 | 29.331231 | 29.331231 | 41.480624 | 37.147620 | 4.50353000e-02 |
| S3 | 0.2 | -17.315927 | 26.758216 | 26.758216 | 37.841832 | 75.375867 | 4.50357000e-02 |
| S3 | 0.1 | -22.157276 | 28.987764 | 28.987764 | 40.994888 | 75.375867 | 4.50357000e-02 |

S2-to-S3 change (`a = 0.2 mm`): `szz` `0.528%`, shear `0.527%`.
Symmetry (`txz` vs `tyz`): `0.0000%`. S3 die warpage vs Step 3B fine: `0.0100%`.

### 4. DOE Verification (`results/doe_checks.json`)

- Baseline `(0.50 mm, 30e-6)` vs Step 3C `S2`: `szz` `1.69e-06%`, shear
  `7.14e-07%`, die warpage `0.0%`.
- Force balance residual across all 12 cases: max `1.380e-06%`.
- Symmetry (`txz` vs `tyz`) across all 12 cases: max `1.88e-13%`.
- `S3L` mesh check vs `S2`:
  - `(0.20 mm, 40e-6)`: die warpage `0.001%`, `szz` `0.199%`, shear `0.371%`.
  - `(0.70 mm, 25e-6)`: die warpage `0.007%`, `szz` `0.773%`, shear `0.413%`.

## Key Results

### Warpage & Corner Stress Figures

![Constant-property uz contour](results/uz_contour.png)
![Temperature-dependent uz contour](results/uz_contour_tdep.png)
![Corner peel stress convergence](results/stress_convergence.png)

### 12-Case DOE (`S2` Mesh, `a = 0.2 mm`, `results/doe.csv`)

| Die thickness (mm) | UF CTE below Tg (1/K) | Package warpage (mm) | Die warpage (mm) | szz (MPa) | Shear (MPa) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.20 | 2.500000e-05 | 1.15355800e-01 | 5.23103900e-02 | -22.138799 | 34.430822 |
| 0.20 | 3.000000e-05 | 1.14782000e-01 | 5.21058300e-02 | -22.765448 | 35.253266 |
| 0.20 | 4.000000e-05 | 1.13634600e-01 | 5.16967200e-02 | -24.018746 | 36.898155 |
| 0.35 | 2.500000e-05 | 1.12188700e-01 | 5.04918600e-02 | -22.162147 | 36.433449 |
| 0.35 | 3.000000e-05 | 1.11992600e-01 | 5.04587100e-02 | -22.999655 | 37.320425 |
| 0.35 | 4.000000e-05 | 1.11600300e-01 | 5.03924100e-02 | -24.674669 | 39.094377 |
| 0.50 | 2.500000e-05 | 1.01334800e-01 | 4.49979600e-02 | -16.470043 | 37.133707 |
| 0.50 | 3.000000e-05 | 1.01291400e-01 | 4.50353000e-02 | -17.407434 | 38.041417 |
| 0.50 | 4.000000e-05 | 1.01204400e-01 | 4.51097900e-02 | -19.282216 | 39.856838 |
| 0.70 | 2.500000e-05 | 8.50437000e-02 | 3.66696900e-02 | -5.491331 | 38.033627 |
| 0.70 | 3.000000e-05 | 8.50774000e-02 | 3.67427200e-02 | -6.487510 | 38.951013 |
| 0.70 | 4.000000e-05 | 8.51449000e-02 | 3.68888800e-02 | -8.479866 | 40.785786 |

Two-way sum-of-squares share of variation (deterministic runs; no p-values):

| Response | Die thickness (%) | Underfill CTE below Tg (%) | Interaction (%) |
| --- | ---: | ---: | ---: |
| Die warpage | 99.946 | 0.004 | 0.050 |
| Corner shear | 60.851 | 39.080 | 0.068 |
| Peel stress `szz` | 97.465 | 2.468 | 0.068 |

Pareto non-dominated designs (minimizing die warpage and averaged corner shear):
- `(0.20 mm, 25 ppm/K)`: `52.310 um`, `34.4308 MPa`
- `(0.20 mm, 30 ppm/K)`: `52.106 um`, `35.2533 MPa`
- `(0.35 mm, 25 ppm/K)`: `50.492 um`, `36.4334 MPa`
- `(0.50 mm, 25 ppm/K)`: `44.998 um`, `37.1337 MPa`
- `(0.70 mm, 25 ppm/K)`: `36.670 um`, `38.0336 MPa`

![DOE main effects](results/main_effects.png)
![DOE interactions](results/interaction.png)
![DOE Pareto frontier](results/pareto.png)

## How to Run

Install dependencies listed in `requirements.txt`, set `CCX_PATH` to your
CalculiX executable, then run:

```powershell
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m pytest -v
python -m src.benchmark
python -m src.package_model
python -m src.tdep_model
python -m src.stress_extract
python -m src.doe
```

`src/doe.py` resumes from `results/doe.csv` (skipping completed cases) and
deletes large solver files after extracting metrics.

## Limitations

- Material properties are assumed values, not measured vendor data.
- No experimental validation (e.g., shadow moiré or DIC warpage data).
- No solder bumps, pads, copper traces, or underfill fillet are modeled.
- No underfill viscoelasticity, stress relaxation, or cure shrinkage.
- Constant, isotropic substrate properties (no temperature dependence or
  in-plane/through-thickness orthotropy).

## Sources

- S. Timoshenko, "Analysis of Bi-Metal Thermostats," *Journal of the Optical Society of America*, 11(3), 233–255, 1925.
- CalculiX CrunchiX User's Manual (`C3D20`/`C3D20R` node ordering, `*EXPANSION`, `*EL PRINT`), https://www.dhondt.de/
- Gmsh 5.0.0 Python API (`gmsh.model.mesh.getElementProperties(17)` for Hexahedron 20 local coordinates and `setTransfiniteCurve`).
