# Flip-Chip Warpage FEA

Thermomechanical finite-element analysis of a silicon die / underfill / organic
substrate flip-chip package using Gmsh and CalculiX.

## Step 1: Analytical Benchmark

`src/timoshenko.py` implements Timoshenko's (1925) closed-form curvature for a
free bi-material strip under uniform temperature change.

## Step 2: 3D Bi-Material Strip Benchmark

Run with `CCX_PATH` set to your CalculiX executable:

```powershell
$env:CCX_PATH = "path\to\ccx_dynamic.exe"
python -m src.benchmark
python -m pytest -v
```

Results (`results/benchmark.csv`):

| Level | Elements | Nodes | FEA curvature (1/mm) | Analytical curvature (1/mm) | Error (%) | Solve time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| coarse | 40 | 393 | -2.10031586e-03 | -2.09957120e-03 | -0.0355 | 0.128 |
| medium | 320 | 2117 | -2.10051559e-03 | -2.09957120e-03 | -0.0450 | 0.247 |
| fine | 2560 | 13401 | -2.10047294e-03 | -2.09957120e-03 | -0.0429 | 1.346 |

Medium-to-fine curvature change: 0.0020% (target < 0.5%).

## Sources

- S. Timoshenko, "Analysis of Bi-Metal Thermostats," *Journal of the Optical Society of America*, 11(3), 233–255, 1925.
- CalculiX CrunchiX User's Manual (C3D20 / C3D20R element node ordering), https://www.dhondt.de/
- Gmsh 5.0.0 Python API (`gmsh.model.mesh.getElementProperties(17)` for Hexahedron 20 local coordinates).
