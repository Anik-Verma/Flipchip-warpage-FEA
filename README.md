# Flip-Chip Warpage FEA

Thermomechanical finite-element analysis of a silicon die / underfill / organic
substrate flip-chip package using Gmsh and CalculiX.

## Step 1: Analytical Benchmark

`src/timoshenko.py` implements Timoshenko's (1925) closed-form curvature for a
free bi-material strip under uniform temperature change.

## Step 2: 3D Bi-Material Strip Benchmark

```powershell
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m src.benchmark
```

| Level | Elements | Nodes | FEA curvature (1/mm) | Analytical curvature (1/mm) | Error (%) | Solve time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| coarse | 40 | 393 | -2.10031586e-03 | -2.09957120e-03 | -0.0355 | 0.128 |
| medium | 320 | 2117 | -2.10051559e-03 | -2.09957120e-03 | -0.0450 | 0.247 |
| fine | 2560 | 13401 | -2.10047294e-03 | -2.09957120e-03 | -0.0429 | 1.346 |

Medium-to-fine curvature change: 0.0020% (target < 0.5%).

## Step 3A: 3D Quarter-Symmetry Flip-Chip (Constant Properties)

```powershell
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m src.package_model
```

| Level | Elements | Nodes | Package warpage (mm) | Die warpage (mm) | Solve time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| coarse | 624 | 3349 | 1.12932000e-01 | 4.90012800e-02 | 0.783 |
| medium | 3584 | 17235 | 1.12694000e-01 | 4.89855800e-02 | 2.881 |
| fine | 11808 | 53595 | 1.12622000e-01 | 4.89846600e-02 | 14.256 |

Medium-to-fine change: package warpage 0.0639%, die warpage 0.0019% (target < 2%).
Contour plot: `results/uz_contour.png` (20x deformation scale).

## Step 3B: Temperature-Dependent Underfill (Incremental Superposition)

To capture the modulus and CTE shift across the underfill glass transition
(Tg = 120 °C) without applying the stiff below-Tg modulus to the whole
cool-down, the problem is solved in two linear static intervals with constant
properties per interval (each initialized to its start temperature with
`*EXPANSION, ZERO=T_start`), and nodal displacements and integration-point
stresses are summed.

Assumed underfill properties (not measured data):

| Interval (°C) | E (MPa) | nu | CTE (1/K) |
| --- | ---: | ---: | ---: |
| 165 to 120 | 300 | 0.33 | 100e-6 |
| 120 to 25 | 9000 | 0.33 | 30e-6 |

Run:

```powershell
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m src.tdep_model
```

Single-element checks (C3D20R cube):
- Free expansion summed strain: `-0.0073500` in x, y, z (expected `-0.00735`, 0.0000% error).
- Fully constrained summed stress: `+79.4118 MPa` in x, y, z (expected `+79.41 MPa`, 0.0022% error).

Package verification:
- Cold two-interval vs Step 3A fine: package 0.00036%, die 0.00001% (target < 0.01%).
- Split `120 -> 25` check: medium 0.00010%/0.00021%, fine 0.00000%/0.00023% (target < 0.01%).

Results (`results/warpage_tdep.csv`):

| Case | Mesh | Package warpage (mm) | Die warpage (mm) |
| --- | --- | ---: | ---: |
| constant | medium | 1.12694000e-01 | 4.89855800e-02 |
| constant | fine | 1.12622000e-01 | 4.89846600e-02 |
| temperature-dependent | medium | 1.01369000e-01 | 4.50437100e-02 |
| temperature-dependent | fine | 1.01314300e-01 | 4.50402100e-02 |

Medium-to-fine change (temperature-dependent): package 0.0540%, die 0.0078% (target < 2%).
Contour plot: `results/uz_contour_tdep.png` (20x deformation scale).

## Sources

- S. Timoshenko, "Analysis of Bi-Metal Thermostats," *Journal of the Optical Society of America*, 11(3), 233–255, 1925.
- CalculiX CrunchiX User's Manual (C3D20 / C3D20R element node ordering and `*EL PRINT` / `*EXPANSION`), https://www.dhondt.de/
- Gmsh 5.0.0 Python API (`gmsh.model.mesh.getElementProperties(17)` for Hexahedron 20 local coordinates).
