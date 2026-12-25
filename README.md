# Flip-Chip Warpage FEA

Thermomechanical finite-element analysis of a silicon die / underfill / organic
substrate flip-chip package using Gmsh and CalculiX.

## Step 1: Analytical Benchmark

`src/timoshenko.py` implements Timoshenko's (1925) closed-form curvature for a
free bi-material strip under uniform temperature change.

Run tests:

```powershell
python -m pytest
```

## Sources

- S. Timoshenko, "Analysis of Bi-Metal Thermostats," *Journal of the Optical Society of America*, 11(3), 233–255, 1925.
