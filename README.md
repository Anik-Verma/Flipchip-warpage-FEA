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

Assumed underfill properties (not measured data):

| Interval (°C) | E (MPa) | nu | CTE (1/K) |
| --- | ---: | ---: | ---: |
| 165 to 120 | 300 | 0.33 | 100e-6 |
| 120 to 25 | 9000 | 0.33 | 30e-6 |

| Case | Mesh | Package warpage (mm) | Die warpage (mm) |
| --- | --- | ---: | ---: |
| constant | medium | 1.12694000e-01 | 4.89855800e-02 |
| constant | fine | 1.12622000e-01 | 4.89846600e-02 |
| temperature-dependent | medium | 1.01369000e-01 | 4.50437100e-02 |
| temperature-dependent | fine | 1.01314300e-01 | 4.50402100e-02 |

Medium-to-fine change (temperature-dependent): package 0.0540%, die 0.0078% (target < 2%).

## Step 3C: Corner Peel and Shear Stress Averaging

Integration-point stresses (`*EL PRINT`, `S`, component order read from the `.dat`
header as `sxx, syy, szz, sxy, sxz, syz`) are summed over both temperature
intervals and volume-averaged over whole C3D20R elements in the upper half of
the underfill corner: `x, y in [5 - a, 5]`, `z in [0.835, 0.87]` (8 equal-weight
integration points per box element).

Why peak stresses are not reported as results: the sharp elastic bimaterial
corner at the die-underfill free edge produces a theoretical stress singularity.
With mesh refinement, peak integration-point `szz` grows monotonically without
converging (`15.32 -> 37.15 -> 75.38 MPa`), whereas volume-averaged stresses over
the fixed `a = 0.2 mm` region stabilize (`0.528%` and `0.527%` change from S2 to
S3).

Run:

```powershell
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m src.stress_extract
python -m pytest -v
```

Results (`results/corner_stress.csv`):

| Mesh | a (mm) | szz (MPa) | txz (MPa) | tyz (MPa) | Shear resultant (MPa) | Peak szz (MPa) | Die warpage (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S1 | 0.2 | -18.188446 | 27.339568 | 27.339568 | 38.663988 | 15.323360 | 4.50417000e-02 |
| S1 | 0.1 | -27.379116 | 30.964611 | 30.964611 | 43.790574 | 15.323360 | 4.50417000e-02 |
| S2 | 0.2 | -17.407434 | 26.899344 | 26.899344 | 38.041417 | 37.147620 | 4.50353000e-02 |
| S2 | 0.1 | -22.467623 | 29.331231 | 29.331231 | 41.480624 | 37.147620 | 4.50353000e-02 |
| S3 | 0.2 | -17.315927 | 26.758216 | 26.758216 | 37.841832 | 75.375867 | 4.50357000e-02 |
| S3 | 0.1 | -22.157276 | 28.987764 | 28.987764 | 40.994888 | 75.375867 | 4.50357000e-02 |

S2-to-S3 change (`a = 0.2 mm`): `szz` 0.528%, shear resultant 0.527% (target < 5%).
Symmetry (`txz` vs `tyz`): 0.0000% (target < 0.5%).
S3 die warpage vs Step 3B fine: 0.0100% (target < 1%).
Plot: `results/stress_convergence.png`.

## Sources

- S. Timoshenko, "Analysis of Bi-Metal Thermostats," *Journal of the Optical Society of America*, 11(3), 233–255, 1925.
- CalculiX CrunchiX User's Manual (C3D20 / C3D20R element node ordering and `*EL PRINT` / `*EXPANSION`), https://www.dhondt.de/
- Gmsh 5.0.0 Python API (`gmsh.model.mesh.getElementProperties(17)` for Hexahedron 20 local coordinates).
